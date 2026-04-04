"""Post-process existing beam=50 results with diversity rerank.

This lets us see the effect of diversity reranking WITHOUT re-running eval.
Since beam=50 already has 0 duplicates, reranking can only reorder candidates
to spread across more prefix clusters.

Usage:
    python rerank_existing.py --input results/E3_rl/final_result_*.json \
        --output results/E3_rl_reranked/final_result_*.json
"""
import json
import argparse
import os


def get_prefix(sid):
    """Extract first-level SID prefix <a_X>."""
    if '<a_' in sid:
        return sid.split('>')[0] + '>'
    return sid


def diversity_rerank(candidates, topk=50):
    """Rerank candidates to maximize prefix diversity while preserving ranking quality."""
    if len(candidates) <= topk:
        return candidates

    selected = []
    used_prefixes = {}
    remaining = list(enumerate(candidates))

    while len(selected) < topk and remaining:
        best_idx = None
        best_score = float('-inf')

        for i, (rank, sid) in enumerate(remaining):
            prefix = get_prefix(sid)
            prefix_count = used_prefixes.get(prefix, 0)
            score = -rank + (10.0 / (1 + prefix_count))
            if score > best_score:
                best_score = score
                best_idx = i

        rank, sid = remaining.pop(best_idx)
        selected.append(sid)
        prefix = get_prefix(sid)
        used_prefixes[prefix] = used_prefixes.get(prefix, 0) + 1

    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, required=True)
    parser.add_argument('--output', type=str, required=True)
    parser.add_argument('--topk', type=int, default=50)
    args = parser.parse_args()

    with open(args.input) as f:
        data = json.load(f)

    import numpy as np

    # Stats before rerank
    prefix_before = []
    for s in data:
        preds = [p.strip('"\n').strip() for p in s['predict']]
        prefixes = set(get_prefix(p) for p in preds)
        prefix_before.append(len(prefixes))

    # Rerank
    for s in data:
        preds = [p.strip('"\n').strip() for p in s['predict']]
        s['predict'] = diversity_rerank(preds, topk=args.topk)

    # Stats after rerank
    prefix_after = []
    for s in data:
        prefixes = set(get_prefix(p) for p in s['predict'])
        prefix_after.append(len(prefixes))

    print(f"Prefix clusters per sample (top-{args.topk}):")
    print(f"  Before rerank: mean={np.mean(prefix_before):.1f}")
    print(f"  After  rerank: mean={np.mean(prefix_after):.1f}")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(data, f, indent=4)
    print(f"Saved to {args.output}")


if __name__ == '__main__':
    main()
