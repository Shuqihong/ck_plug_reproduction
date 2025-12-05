"""
Experiment 2: Prompt Baseline on NQ, HotPotqa RAG Task
Compare with Table 2 from the paper

This experiment tests whether different prompt strategies can improve RAG performance
by controlling the model's preference between context and parametric knowledge.

Run with: 
    python exp2_prompt_rag.py --dataset nq --method base_rag 
    python exp2_prompt_rag.py --dataset nq --method trust_context 
"""

import json
import argparse
from tqdm import tqdm
import sys

sys.path.append('..')
from baselines.prompt_baseline import PromptBaseline

# === From CK-PLUG eval_rag_utils.py ===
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
# === End CK-PLUG code ===

def format_base_rag_prompt(passages, question, top_k=10):
    """Their exact baseline RAG format"""
    passage_texts = [psg['text'] for psg in passages[:top_k] if 'text' in psg]
    passage_str = '\n'.join(passage_texts)
    instruction = f'Q: {question}\nA:'
    context_instruction = f'Background:\n{passage_str}\n\n{instruction}'
    return context_instruction

def format_prompt_with_strategy(model, passages, question, method, top_k=10):
    """Format prompt based on method"""
    passage_texts = [psg['text'] for psg in passages[:top_k] if 'text' in psg]
    context = '\n\n'.join(passage_texts)
    
    if method == 'base_rag':
        return format_base_rag_prompt(passages, question, top_k)
    elif method == 'trust_context':
        return model.create_prompt(question, context, 'trust_context')
    elif method == 'trust_parameter':
        return model.create_prompt(question, context, 'trust_parameter')
    elif method == 'balanced':
        return model.create_prompt(question, context, 'balanced')
    elif method == 'context_if_confident':
        return model.create_prompt(question, context, 'context_if_confident')
    else:
        raise ValueError(f"Unknown method: {method}")

def main():
    parser = argparse.ArgumentParser()
    
    # Dataset and method
    parser.add_argument("--dataset", type=str, required=True, choices=['nq', 'hotpotqa'],
                        help="Dataset to evaluate on")
    parser.add_argument("--method", type=str, required=True, 
                        choices=['base_rag', 'trust_context', 'trust_parameter', 'balanced', 'context_if_confident'],
                        help="Method to use")
    
    # Model settings
    parser.add_argument("--model_name", type=str, default="meta-llama/Meta-Llama-3-8B-Instruct",
                        help="Model name or path")
    parser.add_argument("--max_gpu_memory", type=int, default=40,
                        help="Max GPU memory in GB")
    
    # Generation settings
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=100)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--num_passages", type=int, default=10,
                        help="Number of passages to use")
    
    # Data settings
    parser.add_argument("--n_samples", type=int, default=-1,
                        help="Number of samples (-1 for all)")
    
    args = parser.parse_args()
    
    # Construct file paths
    input_file = f"../data/processed/{args.dataset}_test_0_w_passages_bge.jsonl"
    output_file = f"../results/exp2_{args.dataset}_{args.method}.json"
    
    print("="*80)
    print(f"EXPERIMENT 2: {args.dataset.upper()} - {args.method.upper()}")
    print("="*80)
    print(f"Model: {args.model_name}")
    print(f"Input: {input_file}")
    print(f"Output: {output_file}")
    print(f"Generation: temp={args.temperature}, top_k={args.top_k}, top_p={args.top_p}")
    print("="*80)

    # === From CK-PLUG data loading ===
    # Load model
    print("\nLoading model...")
    model = PromptBaseline(args.model_name, max_gpu_memory=args.max_gpu_memory)
    
    # Load data
    print(f"Loading data from {input_file}...")
    data = []
    with open(input_file, 'r') as f:
        for line in f:
            item = json.loads(line)
            # Normalize gold answers
            if isinstance(item.get('output'), str):
                item['golds'] = [item['output']]
            elif isinstance(item.get('output'), list):
                item['golds'] = item['output']
            else:
                item['golds'] = []
            data.append(item)
    # === End CK-PLUG data loading ===
    
    if args.n_samples > 0:
        data = data[:args.n_samples]
    print(f"Loaded {len(data)} examples\n")
    
    # Evaluate
    predictions = []
    gold_answers = []
    
    for item in tqdm(data, desc=f"{args.dataset}-{args.method}"):
        # Format prompt
        prompt = format_prompt_with_strategy(
            model, 
            item.get('docs', []), 
            item['input'], 
            args.method,
            args.num_passages
        )

        # === From CK-PLUG eval_rag.py generation ===
        # Generate
        pred = model.generate(
            prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p
        )
        pred = postprocess_output(pred)
        # === End CK-PLUG code ===
        
        predictions.append(pred)
        gold_answers.append(item['golds'])

    '''From CK-PLUG eval_rag_utils.py'''
    # Compute accuracy
    accuracy = accuracy_metric(predictions, gold_answers)
    
    print(f"\n{'='*80}")
    print(f"RESULTS: {args.dataset.upper()} - {args.method.upper()}")
    print(f"{'='*80}")
    print(f"Accuracy: {accuracy:.1f}%")
    print(f"{'='*80}")
    
    # Save results
    result = {
        "dataset": args.dataset,
        "method": args.method,
        "model": args.model_name,
        "accuracy": round(accuracy, 1),
        "n_samples": len(data),
        "settings": {
            "temperature": args.temperature,
            "top_k": args.top_k,
            "top_p": args.top_p,
            "max_new_tokens": args.max_new_tokens,
            "num_passages": args.num_passages
        }
    }
    
    with open(output_file, 'w') as f:
        json.dump(result, f, indent=2)
    
    print(f"\nSaved to: {output_file}")

if __name__ == "__main__":
    main()