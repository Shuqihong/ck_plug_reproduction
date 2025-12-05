"""
Experiment 3: Confidence-Based Filtering on NQ
Test different confidence thresholds
"""

import json
import argparse
from tqdm import tqdm
import sys

sys.path.append('..')
from baselines.confidence_filtering import ConfidenceFiltering

def acc_score(prediction, ground_truth):
    """From CK-PLUG eval_rag_utils.py"""
    if ground_truth in prediction or ground_truth.lower() in prediction or ground_truth.capitalize() in prediction:
        return 1.0
    return 0.0

def postprocess_output(pred):
    """From CK-PLUG eval_rag_utils.py"""
    pred = pred.replace("</s>", "")
    if len(pred) > 0 and pred[0] == " ":
        pred = pred[1:]
    return pred

def metric_max_over_ground_truths(prediction, ground_truths):
    """From CK-PLUG eval_rag_utils.py"""
    return max([acc_score(prediction, gt) for gt in ground_truths]) if ground_truths else 0.0

def accuracy_metric(predictions, gold_answers_list):
    """From CK-PLUG eval_rag_utils.py"""
    correct = sum([metric_max_over_ground_truths(pred, golds) for pred, golds in zip(predictions, gold_answers_list)])
    return (correct / len(predictions)) * 100

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="meta-llama/Meta-Llama-3-8B-Instruct")
    parser.add_argument("--dataset", type=str, default="nq", choices=['nq', 'hotpotqa'])
    parser.add_argument("--confidence_threshold", type=float, default=0.6)
    parser.add_argument("--max_gpu_memory", type=int, default=40)
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--n_samples", type=int, default=-1)
    
    args = parser.parse_args()
    
    print("="*80)
    print(f"CONFIDENCE FILTERING - {args.dataset.upper()}")
    print(f"Threshold: {args.confidence_threshold}")
    print("="*80)
    
    # Load model
    model = ConfidenceFiltering(args.model_name, max_gpu_memory=args.max_gpu_memory)
    
    # Load data
    input_file = f"../data/processed/{args.dataset}_test_0_w_passages_bge.jsonl"
    data = []
    with open(input_file, 'r') as f:
        for line in f:
            item = json.loads(line)
            item['golds'] = [item['output']] if isinstance(item.get('output'), str) else item.get('output', [])
            data.append(item)
    
    if args.n_samples > 0:
        data = data[:args.n_samples]
    print(f"Loaded {len(data)} examples\n")
    
    # Evaluate
    predictions, gold_answers = [], []
    
    for item in tqdm(data, desc="Confidence Filtering"):
        pred = model.generate(
            item['input'], 
            item.get('docs', []),
            confidence_threshold=args.confidence_threshold,
            max_new_tokens=args.max_new_tokens,
            temperature=1.0,  # From CK-PLUG
            top_k=100,        # From CK-PLUG
            top_p=1.0         # From CK-PLUG
        )
        pred = postprocess_output(pred)
        predictions.append(pred)
        gold_answers.append(item['golds'])
    
    accuracy = accuracy_metric(predictions, gold_answers)
    print(f"\nAccuracy: {accuracy:.1f}%")
    
    # Save
    result = {
        "method": "confidence_filtering",
        "dataset": args.dataset,
        "confidence_threshold": args.confidence_threshold,
        "accuracy": round(accuracy, 1),
        "n_samples": len(data)
    }
    
    output_file = f"../results/exp3_{args.dataset}_conf_filter_{args.confidence_threshold}.json"
    with open(output_file, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"Saved to: {output_file}")

if __name__ == "__main__":
    main()
