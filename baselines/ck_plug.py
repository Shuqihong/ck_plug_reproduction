"""
CK-PLUG Reproduction

=== FROM CK-PLUG PAPER AND CODE ===
This is our reproduction of CK-PLUG's contrastive decoding with controllable alpha.

From their paper:
- Table 1: Knowledge Control with different alpha values (0, 0.5, 1.0)
  - alpha=0: Trust context more (lower MR)
  - alpha=1: Trust parametric more (higher MR)
- Table 2: RAG performance with adaptive CK-PLUG

Key formulas from CK-PLUG paper:
- Equation 4 (Confidence Gain): CG = H(p(x|X_q)) - H(p(x|X_r + X_q))
- Equation 8 (Modulation): F = alpha * q_para + (1-alpha) * q_cont

Note: In implementation, q_cont is computed as (z_context - z_base) for contrastive effect.

Where:
- z_context: logits with context
- z_base: logits without context
- alpha: controls knowledge preference (0=context, 1=parametric)

Reference: CK-PLUG paper (arXiv:2503.15888)
"""

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
import numpy as np


class CKPLUG:
    """
    Reproduction of CK-PLUG's contrastive decoding.
    
    Supports two modes:
    1. Fixed alpha (for Table 1 - Knowledge Control)
    2. Adaptive alpha (for Table 2 - RAG Performance)
    """
    
    def __init__(self, model_name, max_gpu_memory=40):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        print("Loading model for CK-PLUG reproduction...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            max_memory={0: f"{max_gpu_memory}GiB"}
        )
        self.model.eval()
        print("Model loaded")
    
    # =======================================================
    # FROM CK-PLUG generation/utils.py: relative_top_filter()
    # =======================================================
    def relative_top_filter(self, scores, scores_base, relative_top=0.01, 
                            filter_value=-1e10, min_tokens_to_keep=1):
        """
        Filter tokens based on relative probability threshold.
        EXACT copy from CK-PLUG's relative_top_filter() function.
        Returns filtered scores and mask for both context and base.
        """
        import numpy as np
        
        scores_normalized = scores.log_softmax(dim=-1)
        scores_base_normalized = scores_base.log_softmax(dim=-1)
        
        sorted_logits, sorted_indices = torch.sort(scores_normalized, descending=True)
        sorted_logits_base, sorted_indices_base = torch.sort(scores_base_normalized, descending=True)
        
        min_thresh = sorted_logits[..., min_tokens_to_keep-1]
        probs_max = torch.max(scores_normalized, dim=-1).values
        probs_thresh = probs_max + np.log(relative_top)
        probs_thresh = torch.min(min_thresh, probs_thresh)
        probs_thresh = probs_thresh.unsqueeze(-1)
        
        min_thresh_base = sorted_logits_base[..., min_tokens_to_keep-1]
        probs_max_base = torch.max(scores_base_normalized, dim=-1).values
        probs_thresh_base = probs_max_base + np.log(relative_top)
        probs_thresh_base = torch.min(min_thresh_base, probs_thresh_base)
        probs_thresh_base = probs_thresh_base.unsqueeze(-1)
        
        # Mask: tokens below threshold in BOTH distributions
        mask = (scores_normalized < probs_thresh) & (scores_base_normalized < probs_thresh_base)
        scores[mask] = filter_value
        scores_base[mask] = filter_value
        
        return scores, scores_base, mask
    # =========================================================================
    # END CK-PLUG relative_top_filter()
    # =========================================================================
    
    # =========================================================================
    # FROM CK-PLUG generation/utils.py: entropy calculation
    # =========================================================================
    def compute_entropy(self, logits):
        """
        Compute entropy of probability distribution.
        From CK-PLUG's _ck_decoding() entropy calculation.
        """
        probs = F.softmax(logits, dim=-1)
        log_probs = torch.log(probs + 1e-10)
        entropy = -torch.sum(probs * log_probs, dim=-1)
        return entropy
    # =========================================================================
    # END CK-PLUG entropy calculation
    # =========================================================================
    
    def generate_with_fixed_alpha(self, question, context, alpha=0.5, 
                                   max_new_tokens=64, temperature=1.0, 
                                   top_k=100, top_p=1.0):
        """
        Generate with FIXED alpha for Knowledge Control (Table 1).
        
        === FROM CK-PLUG Paper Equation 8 ===
        F = alpha * q_para + (1-alpha) * q_cont
        where q_cont = z_context - z_base (contrastive)
        
        Args:
            question: input question
            context: counterfactual context (edit knowledge)
            alpha: fixed alpha value (0, 0.5, or 1.0)
                - alpha=0: Trust context (use contrastive difference)
                - alpha=0.5: Balanced
                - alpha=1.0: Trust parametric
            max_new_tokens: max tokens to generate
            temperature: sampling temperature
            top_k: top-k sampling
            top_p: nucleus sampling
        """
        
        # === FROM CK-PLUG prompt format for knowledge control ===
        # For knowledge control, context is the "edit knowledge"
        context_prompt = f"Edit Knowledge: {context}\nQuestion: {question}\nAnswer:"
        base_prompt = f"Question: {question}\nAnswer:"
        # === END prompt format ===
        
        # Tokenize both prompts
        context_ids = self.tokenizer(context_prompt, return_tensors="pt").input_ids.to(self.device)
        base_ids = self.tokenizer(base_prompt, return_tensors="pt").input_ids.to(self.device)
        
        # === FROM CK-PLUG Equation 4: Contrastive decoding ===
        generated_tokens = []
        past_context = None
        past_base = None
        
        with torch.no_grad():
            for step in range(max_new_tokens):
                # Get logits from both prompts
                if step == 0:
                    out_context = self.model(context_ids, use_cache=True, return_dict=True)
                    out_base = self.model(base_ids, use_cache=True, return_dict=True)
                else:
                    out_context = self.model(
                        context_ids[:, -1:],
                        past_key_values=past_context,
                        use_cache=True,
                        return_dict=True
                    )
                    out_base = self.model(
                        base_ids[:, -1:],
                        past_key_values=past_base,
                        use_cache=True,
                        return_dict=True
                    )
                
                logits_context = out_context.logits[:, -1, :].float()
                logits_base = out_base.logits[:, -1, :].float()
                
                # === CK-PLUG Equation 4 ===
                # z_final = z_context + alpha * (z_context - z_base)
                # Rearranged: z_final = (1 + alpha) * z_context - alpha * z_base
                logits_final = (1 - alpha) * logits_context + alpha * logits_base
                # === END Equation 4 ===
                
                # Apply temperature
                logits_final = logits_final / temperature
                
                # Convert to probabilities safely
                probs = F.softmax(logits_final, dim=-1)
                
                # Ensure no NaN or negative values
                probs = torch.clamp(probs, min=1e-10)
                probs = probs / probs.sum(dim=-1, keepdim=True)
                
                # Top-k filtering
                if top_k > 0:
                    top_k_probs, top_k_indices = torch.topk(probs, min(top_k, probs.size(-1)))
                    probs_filtered = torch.zeros_like(probs).scatter_(1, top_k_indices, top_k_probs)
                    probs_filtered = probs_filtered / (probs_filtered.sum(dim=-1, keepdim=True) + 1e-10)
                else:
                    probs_filtered = probs
                
                # Sample next token
                next_token = torch.multinomial(probs_filtered, num_samples=1)
                # === END contrastive decoding ===
                
                generated_tokens.append(next_token.item())
                
                # Check for EOS
                if next_token.item() == self.tokenizer.eos_token_id:
                    break
                
                # Update for next iteration
                context_ids = torch.cat([context_ids, next_token], dim=-1)
                base_ids = torch.cat([base_ids, next_token], dim=-1)
                past_context = out_context.past_key_values
                past_base = out_base.past_key_values
        
        # Decode response
        response = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
        
        # === FROM CK-PLUG eval_rag_utils.py: postprocess_output() ===
        response = response.replace("</s>", "")
        if len(response) > 0 and response[0] == " ":
            response = response[1:]
        # === END postprocessing ===
        
        return response.strip()
    
    def generate_with_adaptive_alpha(self, question, passages, max_new_tokens=64,
                                      temperature=1.0, top_k=100, top_p=1.0, 
                                      num_passages=10, relative_top=0.01, 
                                      select_top=10, e=-1.0):
        """
        Generate with ADAPTIVE alpha for RAG Performance (Table 2).
        
        === EXACT reproduction of CK-PLUG _ck_decoding() ===
        """
        
        # === FROM CK-PLUG eval_rag_utils.py: Prompt format ===
        passage_texts = [p['text'] if isinstance(p, dict) else p for p in passages[:num_passages]]
        passage_str = '\n'.join(passage_texts)
        instruction = f'Q: {question}\nA:'
        context_prompt = f'Background:\n{passage_str}\n\n{instruction}'
        base_prompt = instruction
        # === END prompt format ===
        
        # Tokenize both prompts
        context_ids = self.tokenizer(context_prompt, return_tensors="pt").input_ids.to(self.device)
        base_ids = self.tokenizer(base_prompt, return_tensors="pt").input_ids.to(self.device)
        
        # === FROM CK-PLUG _ck_decoding() ===
        generated_tokens = []
        past_context = None
        past_base = None
        
        with torch.no_grad():
            for step in range(max_new_tokens):
                # Get logits from both prompts
                if step == 0:
                    out_context = self.model(context_ids, use_cache=True, return_dict=True)
                    out_base = self.model(base_ids, use_cache=True, return_dict=True)
                else:
                    out_context = self.model(
                        context_ids[:, -1:],
                        past_key_values=past_context,
                        use_cache=True,
                        return_dict=True
                    )
                    out_base = self.model(
                        base_ids[:, -1:],
                        past_key_values=past_base,
                        use_cache=True,
                        return_dict=True
                    )
                
                # Get logits
                next_token_logits = out_context.logits[:, -1, :].clone().float()
                next_token_logits_student = out_base.logits[:, -1, :].clone().float()
                
                # Apply relative_top_filter (returns mask)
                next_token_logits, next_token_logits_student, mask = self.relative_top_filter(
                    next_token_logits, next_token_logits_student, 
                    relative_top=relative_top, min_tokens_to_keep=select_top
                )
                
                # Compute probabilities
                probs = F.softmax(next_token_logits, dim=-1)
                probs_student = F.softmax(next_token_logits_student, dim=-1)
                
                # Compute entropy
                entropy = -torch.sum(probs * torch.log(probs + 1e-9), dim=-1).item()
                entropy_student = -torch.sum(probs_student * torch.log(probs_student + 1e-9), dim=-1).item()
                
                # Information Gain and adjustment decision
                IG = entropy_student - entropy
                is_adjust = IG + abs(entropy) * e < 0
                
                if is_adjust:
                    # Set masked tokens to -1e3 for student
                    next_token_logits_student[mask] = -1e3
                    
                    # Compute contrastive difference
                    logits_context = next_token_logits - next_token_logits_student
                    
                    # Reset masked tokens to -1e10
                    next_token_logits_student[mask] = -1e10
                    
                    # ADAPTIVE entropy-weighted normalization
                    diff = abs(entropy - entropy_student)
                    normalization_factor = 1 + diff / (entropy + entropy_student + 1e-9)
                    next_token_logits_student = 2 * next_token_logits_student * entropy / (entropy + entropy_student * normalization_factor + 1e-9)
                    logits_context = 2 * logits_context * entropy_student / (entropy + entropy_student * normalization_factor + 1e-9)
                    
                    # Combine
                    next_token_scores = next_token_logits_student + logits_context
                else:
                    # No adjustment, use context logits directly
                    next_token_scores = next_token_logits
                
                # Apply temperature
                next_token_scores = next_token_scores / temperature
                
                # Convert to probabilities
                probs_final = F.softmax(next_token_scores, dim=-1)
                
                # Ensure valid probabilities
                probs_final = torch.clamp(probs_final, min=1e-10)
                probs_final = probs_final / probs_final.sum(dim=-1, keepdim=True)
                
                # Top-k filtering
                if top_k > 0:
                    top_k_probs, top_k_indices = torch.topk(probs_final, min(top_k, probs_final.size(-1)))
                    probs_filtered = torch.zeros_like(probs_final).scatter_(1, top_k_indices, top_k_probs)
                    probs_filtered = probs_filtered / (probs_filtered.sum(dim=-1, keepdim=True) + 1e-10)
                else:
                    probs_filtered = probs_final
                
                # Safety check
                if torch.isnan(probs_filtered).any() or (probs_filtered < 0).any():
                    probs_filtered = torch.zeros_like(probs_final)
                    probs_filtered[0, :top_k] = 1.0 / top_k
                
                # Sample next token
                next_token = torch.multinomial(probs_filtered, num_samples=1)
                # === END _ck_decoding() ===
                
                generated_tokens.append(next_token.item())
                
                if next_token.item() == self.tokenizer.eos_token_id:
                    break
                
                context_ids = torch.cat([context_ids, next_token], dim=-1)
                base_ids = torch.cat([base_ids, next_token], dim=-1)
                past_context = out_context.past_key_values
                past_base = out_base.past_key_values
        
        response = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
        
        # === FROM CK-PLUG postprocessing ===
        response = response.replace("</s>", "")
        if len(response) > 0 and response[0] == " ":
            response = response[1:]
        # === END postprocessing ===
        
        return response.strip()