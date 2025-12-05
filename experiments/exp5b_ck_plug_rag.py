"""
Experiment 5b: CK-PLUG RAG Performance (Table 2)
Test adaptive CK-PLUG on NQ and HotpotQA

=== FROM CK-PLUG Paper Table 2 ===
LLaMA3-8B-Instruct:
- w/o RAG: 32.1 (NQ), 32.2 (HotpotQA)
- w/ RAG:  45.2 (NQ), 43.1 (HotpotQA)
- RAG w/ CK-PLUG: 46.5 (NQ), 46.7 (HotpotQA)
"""

import json
import argparse
from tqdm import tqdm
import sys

sys.path.append('..')
from baselines.ck_plug import CKPLUG

# ============================================================================
# FROM CK-PLUG eval_rag_utils.py
# ============================================================================
def acc_score(prediction, ground_truth):
    if ground_truth in prediction or ground_truth.lower() in prediction or ground_truth.capitalize() in prediction:
        return 1.0
    return 0.0

def postprocess_output(pred):
    pred = pred.replace("</s>", "")
    if len(pred) > 0 and pred[0] == " ":
        pred = pred[1:]
    return pred

def metric_max_over_ground_truths(prediction, ground_truths):
    return max([acc_score(prediction, gt) for gt in ground_truths]) if ground_truths else 0.0

def accuracy_metric(predictions, gold_answers_list):
    correct = sum([metric_max_over_ground_truths(pred, golds) for pred, golds in zip(predictions, gold_answers_list)])
    return (correct / len(predictions)) * 100
# ============================================================================
# END CK-PLUG functions
# ============================================================================


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="meta-llama/Meta-Llama-3-8B-Instruct")
    parser.add_argument("--dataset", type=str, default="nq", choices=['nq', 'hotpotqa'])
    parser.add_argument("--max_gpu_memory", type=int, default=40)
    
    # FROM CK-PLUG params
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=100)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--num_passages", type=int, default=10)
    parser.add_argument("--relative_top", type=float, default=0.01)
    parser.add_argument("--select_top", type=int, default=10)
    parser.add_argument("--e", type=float, default=-1.0)
    
    parser.add_argument("--n_samples", type=int, default=-1)
    
    args = parser.parse_args()
    
    print("="*80)
    print(f"EXPERIMENT 5b: CK-PLUG RAG PERFORMANCE (Table 2)")
    print(f"Dataset: {args.dataset.upper()}")
    print("="*80)
    
    # Load model
    model = CKPLUG(args.model_name, max_gpu_memory=args.max_gpu_memory)
    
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
    
    for item in tqdm(data, desc="CK-PLUG RAG"):
        pred = model.generate_with_adaptive_alpha(
            item['input'],
            item.get('docs', []),
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            num_passages=args.num_passages,
            relative_top=args.relative_top,
            select_top=args.select_top,
            e=args.e
        )
        pred = postprocess_output(pred)
        predictions.append(pred)
        gold_answers.append(item['golds'])
    
    accuracy = accuracy_metric(predictions, gold_answers)
    
    print(f"\n{'='*80}")
    print(f"RESULTS: CK-PLUG RAG on {args.dataset.upper()}")
    print(f"{'='*80}")
    print(f"Our Reproduction: {accuracy:.1f}%")
    
    # Paper comparison
    if args.dataset == 'nq':
        print(f"Paper (w/ RAG):      45.2%")
        print(f"Paper (w/ CK-PLUG):  46.5%")
    elif args.dataset == 'hotpotqa':
        print(f"Paper (w/ RAG):      43.1%")
        print(f"Paper (w/ CK-PLUG):  46.7%")
    print(f"{'='*80}")
    
    # Save results
    result = {
        "method": "ck_plug_rag",
        "dataset": args.dataset,
        "accuracy": round(accuracy, 1),
        "n_samples": len(data),
        "params": {
            "relative_top": args.relative_top,
            "select_top": args.select_top,
            "e": args.e
        }
    }
    
    output_file = f"../results/exp5b_{args.dataset}_ck_plug_rag.json"
    with open(output_file, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved to: {output_file}")


if __name__ == "__main__":
    main()
