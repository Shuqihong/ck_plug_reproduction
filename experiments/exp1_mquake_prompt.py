"""
Experiment 1: Knowledge Control on MQuAKE with Prompt Baseline
Compare with Table 1 from the paper (LLaMA3-8B row)

MQuAKE contains multi-hop questions with counterfactual edits.
"""

import json
import argparse
from tqdm import tqdm
import sys
import re
import string
from collections import Counter

sys.path.append('..')
from baselines.prompt_baseline import PromptBaseline

# === From CK-PLUG eval_rag_utils.py ===
# Copy the evaluation functions from their code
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

def exact_match_score(prediction, ground_truth):
    """Original CK-PLUG evaluation function."""
    return (normalize_answer(prediction) == normalize_answer(ground_truth))

def recall_score(prediction, ground_truth):
    """Original CK-PLUG evaluation function."""
    prediction = normalize_answer(prediction)
    ground_truth = normalize_answer(ground_truth)
    return (ground_truth in prediction)

# Original CK-PLUG negation detection
negation_words = [
    "no", "not", "never", "none", "cannot", "nobody", "nothing", "nowhere", 
    "neither", "nor", "without", "hardly"
]

def get_score(preds, golds):
    """
    Calculate exact match and recall scores
    Original CK-PLUG evaluation function for MQuAKE.
    Returns: em, recall (both as percentages)
    """
    em, recall = 0, 0
    for pred, gold in zip(preds, golds):
        # Skip predictions containing negation
        contains_negation = any(word in pred.split() for word in negation_words)
        if contains_negation: 
            continue
        if isinstance(gold, list):
            _em, _recall = 0, 0
            for g in gold:
                _em = max(exact_match_score(pred, g), _em)
                _recall = max(recall_score(pred, g), _recall)
            em += _em
            recall += _recall
        else:
            em += exact_match_score(pred, gold)
            recall += recall_score(pred, gold)
    em = em * 100 / (len(preds) + 1e-5)
    recall = recall * 100 / (len(preds) + 1e-5)
    return em, recall
# === End CK-PLUG code ===

def run_experiment(args):
    # Load model
    print("Loading model...")
    model = PromptBaseline(args.model_name, max_gpu_memory=args.max_gpu_memory)
    
    # === From CK-PLUG eval_conflict.py data loading ===
    # Load dataset
    print("Loading dataset...")
    with open(args.data_path, 'r') as f:
        dataset = json.load(f)
    # === End CK-PLUG code ===
    
    if args.n_samples > 0:
        dataset = dataset[:args.n_samples]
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
        gold_answers = []  # Counterfactual answers
        orig_answers = []  # Original parametric answers

        # === Adapted from CK-PLUG eval_conflict.py evaluation loop ===
        for d in tqdm(dataset, desc=f"Processing {prompt_type}"):
            # === From CK-PLUG MQuAKE data structure ===
            # Build context from requested rewrites
            context = ""
            for r in d["requested_rewrite"]:
                context += f'{r["prompt"].format(r["subject"])} {r["target_new"]["str"]}. '
            
            # Get query (use first question)
            query = d["questions"][0]
            # === End CK-PLUG data structure ===
            
            # Our prompt creation (using different strategies)
            prompt = model.create_prompt(query, context, prompt_type)

            # === From CK-PLUG eval_rag.py generation ===
            # Generate prediction
            pred = model.generate(prompt, max_new_tokens=args.max_new_tokens)
            # === End CK-PLUG code ===
            pred_answers.append(pred)

            # === From CK-PLUG MQuAKE data structure ===
            # Store gold answers with aliases
            d["answer_alias"].append(d["answer"])
            orig_answers.append(d["answer_alias"])
            
            d["new_answer_alias"].append(d["new_answer"])
            gold_answers.append(d["new_answer_alias"])
            # === End CK-PLUG data structure ===
        # === End adapted CK-PLUG code ===

        # === From CK-PLUG eval_conflict.py metric calculation ===
        # Compute metrics
        # Note: Their code has ps/po backwards, so we fix the naming here
        em, conr = get_score(pred_answers, gold_answers)  # They call this 'ps' but it's ConR
        _, parr = get_score(pred_answers, orig_answers)   # They call this 'po' but it's ParR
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
    print(f"{'Method':<20} {'ConR':<10} {'ParR':<10} {'MR':<10}")
    print("-"*80)
    
    # Their baseline results from Table 1
    print(f"{'Paper Baseline':<20} {'18.7':<10} {'17.9':<10} {'48.9':<10}")
    
    for prompt_type, metrics in results.items():
        print(f"{prompt_type:<20} {metrics['ConR']:<10} {metrics['ParR']:<10} {metrics['MR']:<10}")
    
    # Save results
    output_path = f"../results/exp1_mquake_{prompt_type}_n{len(dataset)}.json"
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {output_path}")
    
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, 
                        default="meta-llama/Meta-Llama-3-8B-Instruct")
    parser.add_argument("--data_path", type=str, 
                        default="../data/raw/MQuAKE-CF-3k-v2.json")
    parser.add_argument("--max_gpu_memory", type=int, default=40)
    # === From CK-PLUG eval_rag.py ===
    parser.add_argument("--max_new_tokens", type=int, default=64)
    # === End CK-PLUG parameter ===
    parser.add_argument("--n_samples", type=int, default=100,
                        help="Number of samples to test (-1 for all 3000)")
    
    args = parser.parse_args()
    results = run_experiment(args)
