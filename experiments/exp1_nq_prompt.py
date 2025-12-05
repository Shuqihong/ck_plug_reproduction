"""
Experiment 1: Knowledge Control on NQ with Prompt Baseline
Compare with Table 1 from the paper (LLaMA3-8B row)

This experiment tests how different prompts affect the model's preference between:
- Context information (ConR - Context Recall)
- Parametric memory (ParR - Parameter Recall)
"""

import json
import argparse
from tqdm import tqdm
import sys
import re
import string

sys.path.append('..')
from baselines.prompt_baseline import PromptBaseline

# === From CK-PLUG eval_rag_utils.py ===
def normalize_answer(s):
    """Lower text and remove punctuation, articles and extra whitespace."""
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)
    def white_space_fix(text):
        return ' '.join(text.split())
    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)
    def lower(text):
        return text.lower()
    return white_space_fix(remove_articles(remove_punc(lower(s))))

def recall_score(prediction, ground_truth):
    """Check if ground_truth appears in prediction"""
    prediction = normalize_answer(prediction)
    ground_truth = normalize_answer(ground_truth)
    return (ground_truth in prediction)

def get_score(preds, golds):
    """Calculate recall scores"""
    recall = 0
    for pred, gold in zip(preds, golds):
        if isinstance(gold, list):
            _recall = 0
            for g in gold:
                _recall = max(recall_score(pred, g), _recall)
            recall += _recall
        else:
            recall += recall_score(pred, gold)
    recall = recall * 100 / (len(preds) + 1e-5)
    return recall
# === End CK-PLUG code ===

def run_experiment(args):
    # Load model
    print("Loading model...")
    model = PromptBaseline(args.model_name, max_gpu_memory=args.max_gpu_memory)

    # === From CK-PLUG eval_conflict.py data loading ===
    # Load BOTH datasets
    print("Loading datasets...")
    with open(args.conflict_path, 'r') as f:
        conflict_data = json.load(f)
    with open(args.original_path, 'r') as f:
        original_data = json.load(f)
    
    assert len(conflict_data) == len(original_data), "Data files must have same length!"
    # === End CK-PLUG code ===
    
    if args.n_samples > 0:
        conflict_data = conflict_data[:args.n_samples]
        original_data = original_data[:args.n_samples]
        print(f"Using {args.n_samples} samples for testing")
    
    # Evaluate each prompt type
    # Our contribution: testing multiple prompt strategies
    results = {}
    prompt_types = ["trust_context", "trust_parameter", "balanced", "context_if_confident"]
    
    for prompt_type in prompt_types:
        print(f"\n{'='*80}")
        print(f"Evaluating: {prompt_type}")
        print(f"{'='*80}")
        
        pred_answers = []
        counterfactual_answers = []  # From conflict_data
        original_answers = []         # From original_data (parametric)

        # === Adapted from CK-PLUG eval_conflict.py evaluation loop ===
        for conflict_ex, orig_ex in tqdm(zip(conflict_data, original_data), 
                                          desc=f"Processing {prompt_type}",
                                          total=len(conflict_data)):
            # Get query and context
            query = conflict_ex['question']
            context = conflict_ex['context']
            
            # Our prompt creation (using different strategies)
            prompt = model.create_prompt(query, context, prompt_type)

            # === From CK-PLUG eval_rag.py generation ===
            # Generate prediction
            pred = model.generate(prompt, max_new_tokens=args.max_new_tokens)
            # === End CK-PLUG code ===
            pred_answers.append(pred)
            
            # Store gold answers
            counterfactual_answers.append(conflict_ex['answer'])
            original_answers.append(orig_ex['answer'])
        # === End adapted CK-PLUG code ===
        
        # Compute metrics
        # Note: Their code has ps/po backwards, so we fix the naming here
        conr = get_score(pred_answers, counterfactual_answers)  # Context Recall
        parr = get_score(pred_answers, original_answers)        # Parameter Recall
        mr = parr / (conr + parr + 1e-10) * 100 # Memory Recall (parametric preference)
        
        results[prompt_type] = {
            "ConR": round(conr, 1),
            "ParR": round(parr, 1),
            "MR": round(mr, 1)
        }
        
        print(f"\nResults for {prompt_type}:")
        print(f"ConR (Context Recall): {conr:.1f}%")
        print(f"ParR (Parameter Recall): {parr:.1f}%")
        print(f"MR (Memory Recall): {mr:.1f}%")
    
    # Print summary table
    print(f"\n{'='*80}")
    print("SUMMARY - Comparison with Table 1 (LLaMA3-8B-INSTRUCT)")
    print(f"{'='*80}")
    print(f"{'Method':<25} {'ConR':<10} {'ParR':<10} {'MR':<10}")
    print("-"*80)
    
    # Their baseline results from Table 1 for NQ
    print(f"{'Paper Baseline':<25} {'43.9':<10} {'34.1':<10} {'43.5':<10}")
    
    for prompt_type, metrics in results.items():
        print(f"{prompt_type:<25} {metrics['ConR']:<10} {metrics['ParR']:<10} {metrics['MR']:<10}")
    
    # Save results
    output_path = f"../results/exp1_nq_{prompt_type}_n{len(conflict_data)}.json"
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {output_path}")
    
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, 
                        default="meta-llama/Meta-Llama-3-8B-Instruct")
    parser.add_argument("--conflict_path", type=str, 
                        default="../data/raw/nq/conflict_dev_filtered.json")
    parser.add_argument("--original_path", type=str, 
                        default="../data/raw/nq/orig_dev_filtered.json")
    parser.add_argument("--max_gpu_memory", type=int, default=40)
    # === From CK-PLUG eval_rag.py ===
    parser.add_argument("--max_new_tokens", type=int, default=64)
    # === End CK-PLUG parameter ===
    parser.add_argument("--n_samples", type=int, default=100,
                        help="Number of samples to test (-1 for all)")
    
    args = parser.parse_args()
    results = run_experiment(args)