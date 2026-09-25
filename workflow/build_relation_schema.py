"""Build an independently learned relation schema from a training split.

The generated JSON is an input to ``TypeOracle.from_graph(...,
relation_schema=...)``. Never build it from the split being evaluated: that
would allow candidate edges to validate their own type compatibility.

Example:
    uv run python workflow/build_relation_schema.py \
      --dataset RoG-webqsp --split train --min-support 3 \
      --output resources/schemas/webqsp_train_relation_schema.json
"""

import argparse
import json
from pathlib import Path

from datasets import load_dataset

from approach3_symbolic.type_oracle import TypeOracle


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="RoG-webqsp")
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--min-support", type=int, default=3)
    parser.add_argument(
        "--output",
        default="resources/schemas/webqsp_train_relation_schema.json",
    )
    args = parser.parse_args()

    dataset = load_dataset(f"rmanluo/{args.dataset}", split=args.split)
    if args.max_samples:
        dataset = dataset.select(range(min(args.max_samples, len(dataset))))
    schema = TypeOracle.learn_relation_schema(
        (row["graph"] for row in dataset), min_support=args.min_support
    )
    payload = {
        "provenance": {
            "dataset": args.dataset,
            "split": args.split,
            "n_examples": len(dataset),
            "min_support": args.min_support,
        },
        "relations": {
            relation: {
                field: sorted(types) for field, types in fields.items()
            }
            for relation, fields in sorted(schema.items())
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {len(schema)} relations to {output}")


if __name__ == "__main__":
    main()
