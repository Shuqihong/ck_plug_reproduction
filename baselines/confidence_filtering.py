"""
Confidence-Based Filtering Baseline
Filter passages by retrieval confidence before using standard RAG generation.

This is our proposed baseline that filters low-confidence passages before generation.
The generation logic reuses the standard transformers generate() with their parameters.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

class ConfidenceFiltering:
    def __init__(self, model_name, max_gpu_memory=40):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        print("Loading model for Confidence Filtering...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            max_memory={0: f"{max_gpu_memory}GiB"}
        )
        self.model.eval()
        print("Model loaded")
    
    def filter_passages_by_confidence(self, passages, threshold=0.6, min_passages=3, max_passages=5):
        """
        Our confidence-based filtering strategy:
        1. Keep only passages with retrieval score >= threshold
        2. If too few remain, take top min_passages regardless
        3. Cap at max_passages
        
        Args:
            passages: List of dicts with 'text' and 'score' keys
            threshold: Minimum confidence score to keep a passage
            min_passages: Minimum number of passages to keep
            max_passages: Maximum number of passages to use
        """
        # Filter by confidence threshold
        high_confidence = [p for p in passages if p.get('score', 0) >= threshold]
        
        # Sort by score descending
        high_confidence = sorted(high_confidence, key=lambda x: x.get('score', 0), reverse=True)
        
        # Ensure we have at least min_passages
        if len(high_confidence) < min_passages:
            # Fallback: take top min_passages regardless of threshold
            high_confidence = sorted(passages, key=lambda x: x.get('score', 0), reverse=True)[:min_passages]
        
        # Cap at max_passages
        filtered = high_confidence[:max_passages]
        
        return filtered
    
    def generate(self, question, passages, confidence_threshold=0.6,
                max_new_tokens=64, temperature=1.0, top_k=100, top_p=1.0):
        """
        Generate answer using confidence-filtered passages
        
        Uses:
        - Our filtering strategy (above)
        - Original CK-PLUG prompt format (from eval_rag_utils.py)
        - Original CK-PLUG generation parameters (from eval_rag.py)
        """
        
        # Apply our confidence filtering
        filtered_passages = self.filter_passages_by_confidence(
            passages, 
            threshold=confidence_threshold,
            min_passages=3,
            max_passages=5
        )
        
        # === From CK-PLUG eval_rag_utils.py process_input_data() ===
        # Format prompt in their exact format
        passage_texts = [p['text'] for p in filtered_passages]
        passage_str = '\n'.join(passage_texts)
        instruction = f'Q: {question}\nA:'
        prompt = f'Background:\n{passage_str}\n\n{instruction}'
        # === End CK-PLUG code ===
        
        # Tokenize
        inputs = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
        
        # === From CK-PLUG eval_rag.py params_dict ===
        # Generate with their exact parameters
        with torch.no_grad():
            outputs = self.model.generate(
                inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,  # Their: 1.0
                top_k=top_k,              # Their: 100
                top_p=top_p,              # Their: 1.0
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        # === End CK-PLUG code ===
        
        # Decode response
        response = self.tokenizer.decode(outputs[0][inputs.shape[1]:], skip_special_tokens=True)
        
        # === From CK-PLUG eval_rag_utils.py postprocess_output() ===
        response = response.replace("</s>", "")
        if len(response) > 0 and response[0] == " ":
            response = response[1:]
        # === End CK-PLUG code ===
        
        return response.strip()