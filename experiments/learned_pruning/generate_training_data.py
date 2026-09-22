"""
generate_training_data.py
=========================
Mine (question, path, label) training pairs for the learned path reranker.

Data source: the RoG-webqsp TRAIN split (default 3,000 questions). This is
disjoint from the 300-question test beam used by R1
(workflow/e5_rerank_sanity.py), so training cannot leak into the sanity check.

Pair construction per question:
  - Enumerate candidate paths via DFS from the question entities, L=2 hops
    (matching the deployed GCR trie construction).
  - Label a path POSITIVE if its terminal entity matches a gold answer
    (same match rule as eval_hit: exact or containment, case-insensitive).
  - Sample at most --max-neg-per-q negatives per positive (balanced-ish
    sampling), keeping at least one positive per question.

Output: JSONL {"question", "path", "label"} — one row per pair.
Consumed by experiments/learned_pruning/train_reranker.py.

Run (CPU only, ~minutes):
  .venv/bin/python experiments/learned_pruning/generate_training_data.py \
    --train-samples 3000 --max-neg-per-q 20 \
    --output results/reranker_data/train_pairs.jsonl
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import src.utils as graph_utils  # noqa: E402


def extract_terminal(path_str: str) -> str:
    segments = [s.strip() for s in path_str.split("->")]
    return segments[-1].strip() if segments else ""


def is_gold_terminal(path_str: str, answers: set) -> bool:
    """Same match rule as eval_hit: exact or containment, case-insensitive."""
    terminal = extract_terminal(path_str).lower()
    if not terminal:
        return False
    return any(
        a.lower() == terminal or a.lower() in terminal or terminal in a.lower()
        for a in answers
    )


def mine_question(d, index_len: int, max_neg_per_q: int, rng: random.Random):
    """Return (question, positives, negatives) for one dataset row."""
    q_text = (d.get("question") or "").strip()
    answers = set(d.get("a_entity") or d.get("answer") or [])
    entities = d.get("q_entity") or []
    if not q_text or not answers or not entities:
        return None

    try:
        g = graph_utils.build_graph(d["graph"], undirected=False)
        paths = graph_utils.dfs(g, entities, index_len)
        path_strs = [graph_utils.path_to_string(p) for p in paths]
    except Exception:
        return None

    pos, neg = [], []
    for p in path_strs:
        if not p or "->" not in p:
            continue
        (pos if is_gold_terminal(p, answers) else neg).append(p)

    if not pos:
        return None  # unreachable gold within L hops: skip question

    # Sample negatives; keep at most max_neg_per_q per positive, min 5 total.
    n_neg = min(len(neg), max(max_neg_per_q * len(pos), 5))
    if n_neg < len(neg):
        neg = rng.sample(neg, n_neg)
    return q_text, pos, neg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-samples", type=int, default=3000)
    ap.add_argument("--dataset", default="RoG-webqsp")
    ap.add_argument("--split", default="train")
    ap.add_argument("--index-len", type=int, default=2)
    ap.add_argument("--max-neg-per-q", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", default="results/reranker_data/train_pairs.jsonl")
    args = ap.parse_args()

    from datasets import load_dataset

    rng = random.Random(args.seed)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(f"rmanluo/{args.dataset}", split=args.split)
    n = min(args.train_samples, len(ds))
    t0 = time.time()

    stats = {"questions_seen": 0, "questions_used": 0, "pos": 0, "neg": 0}
    with open(out_path, "w") as f:
        for i in range(n):
            d = ds[i]
            stats["questions_seen"] += 1
            mined = mine_question(d, args.index_len, args.max_neg_per_q, rng)
            if mined is None:
                continue
            q_text, pos, neg = mined
            stats["questions_used"] += 1
            for p in pos:
                f.write(json.dumps(
                    {"question": q_text, "path": p, "label": 1}) + "\n")
                stats["pos"] += 1
            for p in neg:
                f.write(json.dumps(
                    {"question": q_text, "path": p, "label": 0}) + "\n")
                stats["neg"] += 1
            if (i + 1) % 200 == 0:
                print(f"[{i+1}/{n}] used={stats['questions_used']} "
                      f"pos={stats['pos']} neg={stats['neg']} "
                      f"({time.time()-t0:.0f}s)", flush=True)

    print(json.dumps(stats, indent=2))
    print(f"Wrote {stats['pos'] + stats['neg']} pairs to {out_path} "
          f"({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
