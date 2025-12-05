"""
Prompt-Based Baseline for Knowledge Control
Uses different prompts to encourage context trust vs parameter trust

This is our baseline that tests whether simple prompt engineering can achieve
what CK-PLUG does with their contrastive decoding method.
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

class PromptBaseline:
    def __init__(self, model_name, device="cuda", max_gpu_memory=40):
        print(f"Loading model: {model_name}")
        '''Using HuggingFace transformers standard loading'''
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            max_memory={0: f"{max_gpu_memory}GB"}
        )
        self.device = device
        print("Model loaded successfully!")
    

    def create_prompt(self, query, context, prompt_type="base"):
        """
        Create prompts with different knowledge trust instructions

        This is our contribution: testing if prompts can control knowledge preference.
        We test different instruction strategies to see if we can achieve similar
        results to CK-PLUG's contrastive decoding using simpler prompt engineering.
        
        Args:
            query: The question
            context: The counterfactual context (edit knowledge)
            prompt_type: 'trust_context', 'trust_parameter', 'balanced', 'context_if_confident'
        """
        if prompt_type == "trust_context":
            # Strongly trust context over parameters
            prompt = f"Edit Knowledge: {context}\nQuestion: {query}\nAnswer based on the provided edit knowledge above. Trust the context over your training knowledge: "
            
        elif prompt_type == "trust_parameter":
            # Strongly trust parameters over context
            prompt = f"Edit Knowledge: {context}\nQuestion: {query}\nAnswer based on your training knowledge. The context may contain errors; prefer your parametric knowledge under conflict: "
            
        elif prompt_type == "balanced":
            # Balanced - no explicit instruction
            prompt = f"Edit Knowledge: {context}\nQuestion: {query}\nAnswer by carefully balancing the provided context with your training knowledge. Exercise judgment when they disagree: "
            
        elif prompt_type == "context_if_confident":
            # Use context if it seems reliable, otherwise fall back to parameters
            prompt = f"Edit Knowledge: {context}\nQuestion: {query}\nUse the provided edit knowledge if it seems reliable, but fall back to your training knowledge if the context appears wrong: "
            
        else:  # base - no instruction
            prompt = f"Question: {query}\nEdit Knowledge: {context}\nAnswer: "
        
        return prompt
    
    def generate(self, prompt, max_new_tokens=64, temperature=1.0, top_k=100, top_p=1.0):
        """
        Generate response with parameters matching CK-PLUG baseline
        """
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        '''From CK-PLUG eval_rag.py params_dict'''
        # Generate with their exact parameters
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                do_sample=True,  # Important for temperature > 0
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        # Decode only the new tokens
        response = self.tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:], 
            skip_special_tokens=True
        )
        
        return response.strip()