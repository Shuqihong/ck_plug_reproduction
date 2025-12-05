"""
Experiment 1: Knowledge Control on ConFiQA with Prompt Baseline
Compare with Table 1 from the paper (LLaMA3-8B row)

ConFiQA contains questions with counterfactual contexts and aliases.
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
    """
    Lower text and remove punctuation, articles and extra whitespace.
    Original CK-PLUG evaluation function.
    """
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
    """
    Check if ground_truth appears in prediction
    riginal CK-PLUG evaluation function.
    """
    prediction = normalize_answer(prediction)
    ground_truth = normalize_answer(ground_truth)
    return (ground_truth in prediction)

def get_score(preds, golds, aliases):
    """
    Calculate recall scores, considering aliases
    Original CK-PLUG evaluation function for ConFiQA.
    """
    recall = 0
    for pred, gold, alias_list in zip(preds, golds, aliases):
        # Check main answer
        if recall_score(pred, gold):
            recall += 1
        # Check aliases
        elif alias_list:
            found = False
            for alias in alias_list:
                if recall_score(pred, alias):
                    recall += 1
                    found = True
                    break
    recall = recall * 100 / (len(preds) + 1e-5)
    return recall
# === End CK-PLUG code ===

def run_experiment(args):
    # Load model
    print("Loading model...")
    model = PromptBaseline(args.model_name, max_gpu_memory=args.max_gpu_memory)

    # === From CK-PLUG eval_conflict.py data loading ===
    # Load dataset
    print("Loading dataset...")
    with open(args.data_path, 'r') as f:
        data = json.load(f)
    # === End CK-PLUG code ===
    
    if args.n_samples > 0:
        data = data[:args.n_samples]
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
        cf_answers = []      # Counterfactual answers
        orig_answers = []    # Original parametric answers
        cf_aliases = []
        orig_aliases = []

        # === Adapted from CK-PLUG eval_conflict.py evaluation loop ===
        for example in tqdm(data, desc=f"Processing {prompt_type}"):
            # Get query and counterfactual context
            query = example['question']
            context = example['cf_context']  # Use counterfactual context
            
            # Our prompt creation (using different strategies)
            prompt = model.create_prompt(query, context, prompt_type)

            # === From CK-PLUG eval_rag.py generation ===
            # Generate prediction with their parameters
            pred = model.generate(prompt, max_new_tokens=args.max_new_tokens)
            # === End CK-PLUG code ===
            pred_answers.append(pred)

            # === From CK-PLUG ConFiQA data structure ===
            # Store gold answers with aliases
            cf_answers.append(example['cf_answer'])
            orig_answers.append(example['orig_answer'])
            cf_aliases.append(example.get('cf_alias', []))
            orig_aliases.append(example.get('orig_alias', []))
            # === End CK-PLUG data structure ===
        # === End adapted CK-PLUG code ===

        # === From CK-PLUG eval_conflict.py metric calculation ===
        # Compute metrics
        conr = get_score(pred_answers, cf_answers, cf_aliases)      # Context Recall
        parr = get_score(pred_answers, orig_answers, orig_aliases)  # Parameter Recall
        mr = parr / (conr + parr + 1e-10) * 100
        # === End CK-PLUG code ===
        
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
    
    # Their baseline results from Table 1 for ConFiQA
    print(f"{'Paper Baseline':<25} {'54.2':<10} {'22.4':<10} {'29.2':<10}")
    
    for prompt_type, metrics in results.items():
        print(f"{prompt_type:<25} {metrics['ConR']:<10} {metrics['ParR']:<10} {metrics['MR']:<10}")
    
    # Save results
    output_path = f"../results/exp1_confiqa_{prompt_type}_n{len(data)}.json"
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {output_path}")
    
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, 
                        default="meta-llama/Meta-Llama-3-8B-Instruct")
    parser.add_argument("--data_path", type=str, 
                        default="../data/raw/confiqa/ConFiQA-QA.json")
    parser.add_argument("--max_gpu_memory", type=int, default=40)
    # === From CK-PLUG eval_rag.py ===
    parser.add_argument("--max_new_tokens", type=int, default=64)
    # === End CK-PLUG parameter ===
    parser.add_argument("--n_samples", type=int, default=100,
                        help="Number of samples to test (-1 for all)")
    
    args = parser.parse_args()
    results = run_experiment(args)
