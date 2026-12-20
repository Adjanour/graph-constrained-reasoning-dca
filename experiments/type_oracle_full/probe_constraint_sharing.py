"""Inspect bounded graph-state reuse without loading model weights.

This is a work-count probe of the current graph adapter, not a decoding or
speed benchmark. It deliberately retains that adapter's graph semantics.
Only cached Hugging Face resources are used.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=positive_int, default=4)
    parser.add_argument("--hops", type=positive_int, default=3)
    parser.add_argument("--path-cap", type=positive_int, default=2000)
    parser.add_argument("--dataset", default="rmanluo/RoG-webqsp")
    parser.add_argument("--split", default="train")
    parser.add_argument("--tokenizer", default="rmanluo/GCR-Meta-Llama-3.1-8B-Instruct")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    import datasets
    import transformers
    import src.utils as graph_utils

    dataset = datasets.load_dataset(args.dataset, split=args.split)
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.tokenizer, local_files_only=True
    )

    rows = []
    for sample in dataset.select(range(min(args.samples, len(dataset)))):
        graph = graph_utils.build_graph(sample["graph"])
        paths = graph_utils.dfs(
            graph, sample["q_entity"], args.hops, max_paths=args.path_cap
        )
        prefixes = {tuple(path[:n]) for path in paths for n in range(1, len(path) + 1)}
        extendable = sorted(
            prefix for prefix in prefixes
            if len(prefix) < args.hops and graph.out_degree(prefix[-1][2])
        )
        states = {(prefix[-1][2], args.hops - len(prefix)) for prefix in extendable}
        checks = mismatches = 0
        for prefix in extendable[:40]:
            text = "<PATH>" + graph_utils.path_to_string(prefix)
            encoded_prefix = tokenizer.encode(text, add_special_tokens=False)
            head = prefix[-1][2]
            for tail in list(graph.neighbors(head))[:5]:
                suffix = " -> " + graph[head][tail]["relation"] + " -> " + tail
                chunks = encoded_prefix + tokenizer.encode(suffix, add_special_tokens=False)
                checks += 1
                mismatches += chunks != tokenizer.encode(text + suffix, add_special_tokens=False)
        rows.append({
            "id": sample["id"],
            "input_sha256": digest(json.dumps({
                "graph": sample["graph"], "q_entity": sample["q_entity"]
            }, ensure_ascii=False, sort_keys=True)),
            "paths": len(paths),
            "cap_reached": len(paths) >= args.path_cap,
            "prefix_histories": len(prefixes),
            "extendable_histories": len(extendable),
            "extendable_graph_states": len(states),
            "outgoing_visits_per_history": sum(graph.out_degree(p[-1][2]) for p in extendable),
            "outgoing_visits_per_graph_state": sum(graph.out_degree(v) for v, _ in states),
            "token_boundary_checks": checks,
            "token_boundary_mismatches": mismatches,
        })

    output = {
        "kind": "bounded_work_count_probe_not_speed_benchmark",
        "config": {key: value for key, value in vars(args).items() if key != "output"},
        "dataset_fingerprint": dataset._fingerprint,
        "versions": {"datasets": datasets.__version__, "transformers": transformers.__version__},
        "tokenizer_backend_sha256": digest(tokenizer.backend_tokenizer.to_str()),
        "graph_adapter_sha256": hashlib.sha256((ROOT / "src/utils/graph_utils.py").read_bytes()).hexdigest(),
        "limitations": [
            "Capped DFS prefixes, not actual beam histories; input order affects cap membership.",
            "Current DiGraph adapter overwrites parallel relations with the same endpoints.",
            "Counts omit initial frontiers, tokenizer state, cache overhead, and model inference.",
            "Boundary checks sample at most 40 prefixes and 5 outgoing edges per prefix.",
            "Zero sampled boundary mismatches does not prove tokenization is compositional.",
        ],
        "rows": rows,
    }
    rendered = json.dumps(output, indent=2) + "\n"
    if args.output:
        args.output.write_text(rendered)
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
