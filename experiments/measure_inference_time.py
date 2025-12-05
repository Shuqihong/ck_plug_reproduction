"""
Inference Time Comparison Script
Compare inference time for top-performing methods:
1. Standard RAG (using PromptBaseline with base prompt)
2. CK-PLUG (adaptive)
3. Trust Context (prompt baseline)
4. Confidence-Based Filtering (threshold=0.6)
5. CAD (Context-Aware Decoding)

Usage:
    python measure_inference_time.py --dataset nq --n_samples 50
"""

import json
import argparse
import time
import torch
from tqdm import tqdm
import sys

sys.path.append('..')
from baselines.ck_plug import CKPLUG
from baselines.prompt_baseline import PromptBaseline
from baselines.confidence_filtering import ConfidenceFiltering
from baselines.cad_baseline import CADBaseline


def measure_time(func, *args, **kwargs):
    """Measure execution time of a function"""
    torch.cuda.synchronize()
    start = time.time()
    result = func(*args, **kwargs)
    torch.cuda.synchronize()
    end = time.time()
    return result, end - start


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="meta-llama/Meta-Llama-3-8B-Instruct")
    parser.add_argument("--dataset", type=str, default="nq", choices=['nq', 'hotpotqa'])
    parser.add_argument("--max_gpu_memory", type=int, default=40)
    parser.add_argument("--n_samples", type=int, default=50)
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--num_passages", type=int, default=10)
    args = parser.parse_args()

    print("=" * 80)
    print(f"INFERENCE TIME COMPARISON")
    print(f"Dataset: {args.dataset.upper()}, Samples: {args.n_samples}")
    print("=" * 80)

    # Load data
    input_file = f"../data/processed/{args.dataset}_test_0_w_passages_bge.jsonl"
    data = []
    with open(input_file, 'r') as f:
        for line in f:
            data.append(json.loads(line))
    data = data[:args.n_samples]
    print(f"Loaded {len(data)} examples\n")

    results = {}

    # =========================================================================
    # 1. Standard RAG (using PromptBaseline with base prompt type)
    # =========================================================================
    print("\n[1/5] Measuring Standard RAG...")
    model_rag = PromptBaseline(args.model_name, max_gpu_memory=args.max_gpu_memory)
    
    times_rag = []
    for item in tqdm(data, desc="Standard RAG"):
        # Format passages as context string
        passages = item.get('docs', [])[:args.num_passages]
        passage_texts = [p['text'] if isinstance(p, dict) else p for p in passages]
        context = '\n'.join(passage_texts)
        
        prompt = model_rag.create_prompt(item['input'], context, prompt_type="base")
        _, elapsed = measure_time(
            model_rag.generate,
            prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=1.0,
            top_k=100,
            top_p=1.0
        )
        times_rag.append(elapsed)
    
    results['Standard RAG'] = {
        'total_time': sum(times_rag),
        'avg_time': sum(times_rag) / len(times_rag),
        'samples': len(times_rag)
    }
    del model_rag
    torch.cuda.empty_cache()

    # =========================================================================
    # 2. CK-PLUG (adaptive)
    # =========================================================================
    print("\n[2/5] Measuring CK-PLUG (adaptive)...")
    model_ck = CKPLUG(args.model_name, max_gpu_memory=args.max_gpu_memory)
    
    times_ck = []
    for item in tqdm(data, desc="CK-PLUG"):
        _, elapsed = measure_time(
            model_ck.generate_with_adaptive_alpha,
            item['input'],
            item.get('docs', []),
            max_new_tokens=args.max_new_tokens,
            temperature=1.0,
            top_k=100,
            top_p=1.0,
            num_passages=args.num_passages
        )
        times_ck.append(elapsed)
    
    results['CK-PLUG (adaptive)'] = {
        'total_time': sum(times_ck),
        'avg_time': sum(times_ck) / len(times_ck),
        'samples': len(times_ck)
    }
    del model_ck
    torch.cuda.empty_cache()

    # =========================================================================
    # 3. Trust Context (prompt baseline)
    # =========================================================================
    print("\n[3/5] Measuring Trust Context...")
    model_prompt = PromptBaseline(args.model_name, max_gpu_memory=args.max_gpu_memory)
    
    times_trust = []
    for item in tqdm(data, desc="Trust Context"):
        passages = item.get('docs', [])[:args.num_passages]
        passage_texts = [p['text'] if isinstance(p, dict) else p for p in passages]
        context = '\n'.join(passage_texts)
        
        prompt = model_prompt.create_prompt(item['input'], context, prompt_type="trust_context")
        _, elapsed = measure_time(
            model_prompt.generate,
            prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=1.0,
            top_k=100,
            top_p=1.0
        )
        times_trust.append(elapsed)
    
    results['Trust Context'] = {
        'total_time': sum(times_trust),
        'avg_time': sum(times_trust) / len(times_trust),
        'samples': len(times_trust)
    }
    del model_prompt
    torch.cuda.empty_cache()

    # =========================================================================
    # 4. Confidence-Based Filtering (threshold=0.6)
    # =========================================================================
    print("\n[4/5] Measuring Confidence Filtering (τ=0.6)...")
    model_conf = ConfidenceFiltering(args.model_name, max_gpu_memory=args.max_gpu_memory)
    
    times_conf = []
    for item in tqdm(data, desc="Confidence Filtering"):
        _, elapsed = measure_time(
            model_conf.generate,
            item['input'],
            item.get('docs', [])[:args.num_passages],
            confidence_threshold=0.6,
            max_new_tokens=args.max_new_tokens,
            temperature=1.0,
            top_k=100,
            top_p=1.0
        )
        times_conf.append(elapsed)
    
    results['Confidence Filtering (τ=0.6)'] = {
        'total_time': sum(times_conf),
        'avg_time': sum(times_conf) / len(times_conf),
        'samples': len(times_conf)
    }
    del model_conf
    torch.cuda.empty_cache()

    # =========================================================================
    # 5. CAD (Context-Aware Decoding)
    # =========================================================================
    print("\n[5/5] Measuring CAD (α=1.0)...")
    model_cad = CADBaseline(args.model_name, max_gpu_memory=args.max_gpu_memory)
    
    times_cad = []
    for item in tqdm(data, desc="CAD"):
        _, elapsed = measure_time(
            model_cad.generate_with_cad,
            item['input'],
            item.get('docs', []),
            alpha=1.0,
            max_new_tokens=args.max_new_tokens,
            temperature=1.0,
            top_k=100,
            top_p=1.0,
            num_passages=args.num_passages
        )
        times_cad.append(elapsed)
    
    results['CAD (α=1.0)'] = {
        'total_time': sum(times_cad),
        'avg_time': sum(times_cad) / len(times_cad),
        'samples': len(times_cad)
    }
    del model_cad
    torch.cuda.empty_cache()

    # =========================================================================
    # Print Results
    # =========================================================================
    print("\n" + "=" * 80)
    print("INFERENCE TIME RESULTS")
    print("=" * 80)
    print(f"{'Method':<30} {'Avg Time (s)':<15} {'Throughput (ex/s)':<18} {'Relative':<10}")
    print("-" * 80)
    
    # Use Standard RAG as baseline for relative comparison
    baseline_time = results['Standard RAG']['avg_time']
    
    for method, res in results.items():
        avg_time = res['avg_time']
        throughput = 1.0 / avg_time
        relative = avg_time / baseline_time
        print(f"{method:<30} {avg_time:<15.3f} {throughput:<18.2f} {relative:<10.2f}x")
    
    print("=" * 80)

    # Save results
    output_file = f"../results/inference_time_{args.dataset}.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to: {output_file}")


if __name__ == "__main__":
    main()