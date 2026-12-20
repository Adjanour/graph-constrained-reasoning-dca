"""
train_reranker.py — Fine-tune a bi-encoder path relevance scorer for KGQA.

Trains on (question, path, label) JSONL pairs mined by
generate_training_data.py (positives = gold-terminal paths, negatives =
sampled non-gold paths from the same question's DFS enumeration).

Uses the sentence-transformers v3+ trainer API (CosineSimilarityLoss).
CPU-usable for small runs; GPU recommended.

Usage:
  # 1. Mine pairs (CPU, minutes)
  python experiments/learned_pruning/generate_training_data.py \
    --train-samples 3000 --output results/reranker_data/train_pairs.jsonl

  # 2. Train (CPU: cap pairs; GPU: full)
  python experiments/learned_pruning/train_reranker.py \
    --data results/reranker_data/train_pairs.jsonl \
    --max-pairs 60000 --epochs 2 --output-dir results/reranker_trained

  # 3. Sanity-check against the frozen GCR beam (zero-FNR re-ranking)
  python workflow/e5_rerank_sanity.py --model results/reranker_trained/model
"""

import argparse
import json
import logging
import random
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger("train_reranker")


def load_pairs(path: Path, max_pairs: int, seed: int, neg_ratio: float = 5.0):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            rows.append((d["question"], d["path"], float(d["label"])))
    rng = random.Random(seed)
    rng.shuffle(rows)
    pos = [r for r in rows if r[2] == 1.0]
    neg = [r for r in rows if r[2] == 0.0]
    if neg_ratio and len(neg) > neg_ratio * len(pos):
        neg = neg[: int(neg_ratio * len(pos))]
    rows = pos + neg
    rng.shuffle(rows)
    if max_pairs and len(rows) > max_pairs:
        rows = rows[:max_pairs]
    n_pos = sum(1 for r in rows if r[2] == 1.0)
    return rows, n_pos



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="results/reranker_data/train_pairs.jsonl")
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--max-pairs", type=int, default=60000,
                    help="Cap on training pairs (CPU runs: 30-60k)")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--neg-ratio", type=float, default=5.0,
                    help="Max negatives per positive in the training mix")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-dir", default=None)
    args = ap.parse_args()

    import torch
    from datasets import Dataset
    from sentence_transformers import (
        SentenceTransformer,
        SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
        losses,
    )

    rows, n_pos = load_pairs(Path(args.data), args.max_pairs, args.seed,
                             neg_ratio=args.neg_ratio)
    n_neg = len(rows) - n_pos
    log.info("Loaded %d pairs (pos=%d neg=%d) from %s",
             len(rows), n_pos, n_neg, args.data)
    if n_pos < 50:
        log.warning("Only %d positives; training will be weak.", n_pos)

    output_dir = Path(args.output_dir or
                      f"results/reranker_trained_{time.strftime('%Y%m%d_%H%M%S')}")
    output_dir.mkdir(parents=True, exist_ok=True)

    model = SentenceTransformer(args.model)
    dataset = Dataset.from_dict({
        "question": [r[0] for r in rows],
        "path": [r[1] for r in rows],
        "label": [r[2] for r in rows],
    })

    loss = losses.CosineSimilarityLoss(model)

    targs = SentenceTransformerTrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_ratio=0.1,
        logging_steps=100,
        save_strategy="no",
        seed=args.seed,
        report_to=[],
        remove_unused_columns=False,
    )
    trainer = SentenceTransformerTrainer(
        model=model,
        args=targs,
        train_dataset=dataset,
        loss=loss,
    )

    log.info("Training: %d pairs, %d epochs, batch=%d, lr=%g, device=%s",
             len(rows), args.epochs, args.batch_size, args.lr,
             "cuda" if torch.cuda.is_available() else "cpu")
    trainer.train()
    model.save_pretrained(str(output_dir / "model"))
    log.info("Model saved to %s", output_dir / "model")

    meta = {
        "base_model": args.model,
        "data": str(args.data),
        "n_pairs": len(rows),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
        "loss": "CosineSimilarityLoss",
    }
    with open(output_dir / "train_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    log.info("Meta written to %s", output_dir / "train_meta.json")
    return output_dir / "model"


if __name__ == "__main__":
    main()
