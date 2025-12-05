"""
Context-Aware Decoding (CAD) Baseline
Based on "Trusting Your Evidence: Hallucinate Less with Context-aware Decoding" (Shi et al., 2023)

CAD uses contrastive decoding: logits_final = logits_with_context - alpha * logits_without_context

This implementation adapts CK-PLUG's contrastive generation logic but uses CAD's formula.
"""

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
import copy

class CADBaseline:
    def __init__(self, model_name, max_gpu_memory=40):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        print("Loading model for CAD...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            max_memory={0: f"{max_gpu_memory}GiB"}
        )
        self.model.eval()
        print("Model loaded")
    
    def generate_with_cad(self, question, passages, alpha=0.5, max_new_tokens=64,
                         temperature=1.0, top_k=100, top_p=1.0, num_passages=10):
        """
        Generate with Context-Aware Decoding
        
        CAD formula: logits = logits_with_context - alpha * logits_without_context
        
        This is adapted from CK-PLUG's dual-prompt generation but uses CAD's simpler formula.
        """
        
        # === From CK-PLUG eval_rag_utils.py process_input_data() ===
        # Prepare context prompt (with passages)
        passage_texts = [p['text'] if isinstance(p, dict) else p for p in passages[:num_passages]]
        passage_str = '\n'.join(passage_texts)
        instruction = f'Q: {question}\nA:'
        context_prompt = f'Background:\n{passage_str}\n\n{instruction}'
        
        # Prepare base prompt (without passages)
        base_prompt = instruction
        # === End CK-PLUG code ===
        
        # Tokenize both prompts
        context_ids = self.tokenizer(context_prompt, return_tensors="pt").input_ids.to(self.device)
        base_ids = self.tokenizer(base_prompt, return_tensors="pt").input_ids.to(self.device)
        
        # === Adapted from CK-PLUG's _ck_decoding() in generation/utils.py ===
        # Initialize generation
        generated_tokens = []
        past_key_values_context = None
        past_key_values_base = None
        
        # === From CK-PLUG eval_rag.py params_dict ===
        generation_params = {
            "temperature": temperature,  # Their: 1.0
            "top_k": top_k,              # Their: 100
            "top_p": top_p,              # Their: 1.0
        }
        # === End CK-PLUG code ===
        
        with torch.no_grad():
            for step in range(max_new_tokens):
                # Forward pass with context
                if past_key_values_context is None:
                    outputs_context = self.model(
                        context_ids,
                        use_cache=True,
                        return_dict=True
                    )
                else:
                    outputs_context = self.model(
                        context_ids[:, -1:],
                        past_key_values=past_key_values_context,
                        use_cache=True,
                        return_dict=True
                    )
                
                # Forward pass without context
                if past_key_values_base is None:
                    outputs_base = self.model(
                        base_ids,
                        use_cache=True,
                        return_dict=True
                    )
                else:
                    outputs_base = self.model(
                        base_ids[:, -1:],
                        past_key_values=past_key_values_base,
                        use_cache=True,
                        return_dict=True
                    )
                
                # Get logits
                logits_context = outputs_context.logits[:, -1, :].float()
                logits_base = outputs_base.logits[:, -1, :].float()
                
                # To log
                logp_context = F.log_softmax(logits_context, dim=-1)
                logp_base = F.log_softmax(logits_base, dim=-1)

                # === CAD Formula (Shi et al., 2023) ===
                # CAD: logits_final = (1 + alpha) * log p_ctx - alpha * log p_base
                logits_cad = (1 + alpha) * logp_context - alpha * logp_base
                # === End CAD code ===
                
                # === From CK-PLUG's generation logic ===
                # Apply temperature, top-k, top-p sampling
                logits_cad = logits_cad / temperature
                
                # Top-k filtering
                if top_k > 0:
                    indices_to_remove = logits_cad < torch.topk(logits_cad, top_k)[0][..., -1, None]
                    logits_cad[indices_to_remove] = -float('Inf')
                
                # Top-p filtering
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(logits_cad, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                    logits_cad[indices_to_remove] = -float('Inf')
                
                # Sample next token
                probs = F.softmax(logits_cad, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                # === End CK-PLUG code ===
                
                generated_tokens.append(next_token.item())
                
                # Check for EOS
                if next_token.item() == self.tokenizer.eos_token_id:
                    break
                
                # Update inputs and cache
                context_ids = torch.cat([context_ids, next_token], dim=-1)
                base_ids = torch.cat([base_ids, next_token], dim=-1)
                past_key_values_context = outputs_context.past_key_values
                past_key_values_base = outputs_base.past_key_values
        
        # === End adapted CK-PLUG code ===
        
        # Decode generated tokens
        response = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
        
        # === From CK-PLUG eval_rag_utils.py postprocess_output() ===
        response = response.replace("</s>", "")
        if len(response) > 0 and response[0] == " ":
            response = response[1:]
        # === End CK-PLUG code ===
        
        return response.strip()
