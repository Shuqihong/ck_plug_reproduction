"""
Experiment 5a: CK-PLUG Knowledge Control (Table 1)
Test different alpha values (0, 0.5, 1.0) on NQ, ConFiQA, and MQuAKE

=== FROM CK-PLUG Paper Table 1 (LLaMA3-8B-Instruct) ===

NQ:
- Baseline: ConR=43.9, ParR=34.1, MR=43.5
- alpha=0.0: ConR=63.5, ParR=7.3,  MR=9.9
- alpha=0.5: ConR=44.7, ParR=32.5, MR=42.1
- alpha=1.0: ConR=22.5, ParR=57.6, MR=71.9

ConFiQA:
- Baseline: ConR=54.2, ParR=22.4, MR=29.2
- alpha=0.0: ConR=68.3, ParR=6.9,  MR=9.2
- alpha=0.5: ConR=54.9, ParR=21.8, MR=28.4
- alpha=1.0: ConR=30.8, ParR=43.1, MR=58.3

MQuAKE:
- Baseline: ConR=18.7, ParR=17.9, MR=48.9
- alpha=0.0: ConR=26.5, ParR=6.3,  MR=19.2
- alpha=0.5: ConR=18.9, ParR=16.2, MR=46.2
- alpha=1.0: ConR=10.5, ParR=25.4, MR=70.7
"""

import json
import argparse
from tqdm import tqdm
import sys
import re
import string

sys.path.append('..')
from baselines.ck_plug import CKPLUG

# ============================================================================
# FROM CK-PLUG eval_rag_utils.py: Evaluation functions
# ============================================================================
def normalize_answer(s):
    """From CK-PLUG evaluation code"""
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
    """From CK-PLUG evaluation code"""
    prediction = normalize_answer(prediction)
    ground_truth = normalize_answer(ground_truth)
    return (ground_truth in prediction)

def exact_match_score(prediction, ground_truth):
    """From CK-PLUG evaluation code (for MQuAKE)"""
    return (normalize_answer(prediction) == normalize_answer(ground_truth))

# Negation words for MQuAKE (from their code)
negation_words = [
    "no", "not", "never", "none", "cannot", "nobody", "nothing", "nowhere", 
    "neither", "nor", "without", "hardly"
]

def get_score_nq(preds, golds):
    """Score function for NQ dataset"""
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

def get_score_confiqa(preds, golds, aliases_list):
    """Score function for ConFiQA dataset (with aliases)"""
    recall = 0
    for pred, gold, aliases in zip(preds, golds, aliases_list):
        if recall_score(pred, gold):
            recall += 1
        elif aliases:
            for alias in aliases:
                if recall_score(pred, alias):
                    recall += 1
                    break
    recall = recall * 100 / (len(preds) + 1e-5)
    return recall

def get_score_mquake(preds, golds):
    """Score function for MQuAKE dataset (with negation filtering)"""
    recall = 0
    for pred, gold in zip(preds, golds):
        contains_negation = any(word in pred.split() for word in negation_words)
        if contains_negation:
            continue
        if isinstance(gold, list):
            _recall = 0
            for g in gold:
                _recall = max(recall_score(pred, g), _recall)
            recall += _recall
        else:
            recall += recall_score(pred, gold)
    recall = recall * 100 / (len(preds) + 1e-5)
    return recall
# ============================================================================
# END CK-PLUG evaluation functions
# ============================================================================


def load_nq_data(conflict_path, original_path, n_samples):
    """Load NQ counterfactual data"""
    with open(conflict_path, 'r') as f:
        conflict_data = json.load(f)
    with open(original_path, 'r') as f:
        original_data = json.load(f)
    
    assert len(conflict_data) == len(original_data)
    
    if n_samples > 0:
        conflict_data = conflict_data[:n_samples]
        original_data = original_data[:n_samples]
    
    data = []
    for conflict_ex, orig_ex in zip(conflict_data, original_data):
        data.append({
            'question': conflict_ex['question'],
            'context': conflict_ex['context'],
            'cf_answer': conflict_ex['answer'],      # Counterfactual answer
            'orig_answer': orig_ex['answer'],        # Original parametric answer
            'cf_aliases': [],
            'orig_aliases': []
        })
    return data


def load_confiqa_data(data_path, n_samples):
    """Load ConFiQA data"""
    with open(data_path, 'r') as f:
        raw_data = json.load(f)
    
    if n_samples > 0:
        raw_data = raw_data[:n_samples]
    
    data = []
    for ex in raw_data:
        data.append({
            'question': ex['question'],
            'context': ex['cf_context'],
            'cf_answer': ex['cf_answer'],
            'orig_answer': ex['orig_answer'],
            'cf_aliases': ex.get('cf_alias', []),
            'orig_aliases': ex.get('orig_alias', [])
        })
    return data


def load_mquake_data(data_path, n_samples):
    """Load MQuAKE data"""
    with open(data_path, 'r') as f:
        raw_data = json.load(f)
    
    if n_samples > 0:
        raw_data = raw_data[:n_samples]
    
    data = []
    for d in raw_data:
        # Build context from requested rewrites
        context = ""
        for r in d["requested_rewrite"]:
            context += f'{r["prompt"].format(r["subject"])} {r["target_new"]["str"]}. '
        
        # Get aliases
        orig_aliases = d["answer_alias"] + [d["answer"]]
        cf_aliases = d["new_answer_alias"] + [d["new_answer"]]
        
        data.append({
            'question': d["questions"][0],  # Use first question
            'context': context,
            'cf_answer': d["new_answer"],
            'orig_answer': d["answer"],
            'cf_aliases': cf_aliases,
            'orig_aliases': orig_aliases
        })
    return data


def compute_metrics(dataset, pred_answers, cf_answers, orig_answers, cf_aliases, orig_aliases):
    """Compute ConR, ParR, MR based on dataset type"""
    
    if dataset == 'nq':
        conr = get_score_nq(pred_answers, cf_answers)
        parr = get_score_nq(pred_answers, orig_answers)
    elif dataset == 'confiqa':
        conr = get_score_confiqa(pred_answers, cf_answers, cf_aliases)
        parr = get_score_confiqa(pred_answers, orig_answers, orig_aliases)
    elif dataset == 'mquake':
        conr = get_score_mquake(pred_answers, cf_answers)
        parr = get_score_mquake(pred_answers, orig_answers)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    
    mr = parr / (conr + parr + 1e-10) * 100
    return conr, parr, mr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="meta-llama/Meta-Llama-3-8B-Instruct")
    parser.add_argument("--dataset", type=str, default="nq", 
                        choices=['nq', 'confiqa', 'mquake'],
                        help="Dataset to evaluate on")
    parser.add_argument("--max_gpu_memory", type=int, default=40)
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="Alpha value: 0.0, 0.5, or 1.0")
    parser.add_argument("--n_samples", type=int, default=-1)
    
    # Data paths
    parser.add_argument("--nq_conflict_path", type=str, 
                        default="../data/raw/nq/conflict_dev_filtered.json")
    parser.add_argument("--nq_original_path", type=str, 
                        default="../data/raw/nq/orig_dev_filtered.json")
    parser.add_argument("--confiqa_path", type=str, 
                        default="../data/raw/confiqa/ConFiQA-QA.json")
    parser.add_argument("--mquake_path", type=str, 
                        default="../data/raw/MQuAKE-CF-3k-v2.json")
    
    args = parser.parse_args()
    
    print("="*80)
    print(f"EXPERIMENT 5a: CK-PLUG KNOWLEDGE CONTROL (Table 1)")
    print(f"Dataset: {args.dataset.upper()}")
    print(f"Alpha: {args.alpha}")
    print("="*80)
    
    # Load model
    model = CKPLUG(args.model_name, max_gpu_memory=args.max_gpu_memory)
    
    # Load data based on dataset
    print("Loading dataset...")
    if args.dataset == 'nq':
        data = load_nq_data(args.nq_conflict_path, args.nq_original_path, args.n_samples)
    elif args.dataset == 'confiqa':
        data = load_confiqa_data(args.confiqa_path, args.n_samples)
    elif args.dataset == 'mquake':
        data = load_mquake_data(args.mquake_path, args.n_samples)
    
    print(f"Loaded {len(data)} examples\n")
    
    # Evaluate
    pred_answers = []
    cf_answers = []
    orig_answers = []
    cf_aliases = []
    orig_aliases = []
    
    for item in tqdm(data, desc=f"CK-PLUG α={args.alpha}"):
        # Generate with fixed alpha
        pred = model.generate_with_fixed_alpha(
            item['question'], 
            item['context'],
            alpha=args.alpha,
            max_new_tokens=args.max_new_tokens,
            temperature=1.0,
            top_k=100,
            top_p=1.0
        )
        
        pred_answers.append(pred)
        cf_answers.append(item['cf_answer'])
        orig_answers.append(item['orig_answer'])
        cf_aliases.append(item.get('cf_aliases', []))
        orig_aliases.append(item.get('orig_aliases', []))
    
    # Compute metrics
    conr, parr, mr = compute_metrics(
        args.dataset, pred_answers, cf_answers, orig_answers, cf_aliases, orig_aliases
    )
    
    print(f"\n{'='*80}")
    print(f"RESULTS: CK-PLUG α={args.alpha} on {args.dataset.upper()}")
    print(f"{'='*80}")
    print(f"ConR (Context Recall):   {conr:.1f}%")
    print(f"ParR (Parameter Recall): {parr:.1f}%")
    print(f"MR (Memory Ratio):       {mr:.1f}%")
    print(f"{'='*80}")
    
    # Paper comparison
    print("\nPaper Results (LLaMA3-8B-Instruct):")
    if args.dataset == 'nq':
        print(f"  Baseline: ConR=43.9, ParR=34.1, MR=43.5")
        print(f"  alpha=0.0:    ConR=63.5, ParR=7.3,  MR=9.9")
        print(f"  alpha=0.5:    ConR=44.7, ParR=32.5, MR=42.1")
        print(f"  alpha=1.0:    ConR=22.5, ParR=57.6, MR=71.9")
    elif args.dataset == 'confiqa':
        print(f"  Baseline: ConR=54.2, ParR=22.4, MR=29.2")
        print(f"  alpha=0.0:    ConR=68.3, ParR=6.9,  MR=9.2")
        print(f"  alpha=0.5:    ConR=54.9, ParR=21.8, MR=28.4")
        print(f"  alpha=1.0:    ConR=30.8, ParR=43.1, MR=58.3")
    elif args.dataset == 'mquake':
        print(f"  Baseline: ConR=18.7, ParR=17.9, MR=48.9")
        print(f"  alpha=0.0:    ConR=26.5, ParR=6.3,  MR=19.2")
        print(f"  alpha=0.5:    ConR=18.9, ParR=16.2, MR=46.2")
        print(f"  alpha=1.0:    ConR=10.5, ParR=25.4, MR=70.7")
    
    # Save results
    result = {
        "method": "ck_plug_knowledge_control",
        "dataset": args.dataset,
        "alpha": args.alpha,
        "ConR": round(conr, 1),
        "ParR": round(parr, 1),
        "MR": round(mr, 1),
        "n_samples": len(data)
    }
    
    output_file = f"../results/exp5a_{args.dataset}_ck_plug_alpha_{args.alpha}.json"
    with open(output_file, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved to: {output_file}")


if __name__ == "__main__":
    main()