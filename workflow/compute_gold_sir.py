"""
compute_gold_sir.py
===================
Compute gold-grounded SIR (Semantic Irrelevance Ratio) for GCR and DCA-Trie v1
on the controlled 300-question WebQSP subset (seed 42, L=2).

Definitions
-----------
A path p in the admitted set is *relevant* iff:

  A1 (terminal-precision): p's terminal entity is a gold answer entity.
  A2 (gold-path membership): p is a prefix of some gold truth path.

SIR = 1 - (relevant / |admitted|), reported per question and aggregated
over the corpus (mean of per-question SIR, and pooled).

The admitted set for GCR is all DFS paths from q_entity within L hops.
The admitted set for DCA-Trie v1 applies the TypeOracle gates (range gate
at every edge, type gate at the terminal hop).

Usage:
    uv run python workflow/compute_gold_sir.py [--max 300] [--hop 2] [--datasets RoG-webqsp ...]
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from datasets import load_dataset
from tqdm import tqdm

from approach3_symbolic.type_oracle import TypeOracle
from src import utils


def gated_paths(paths_list, oracle, ans_types, max_hop):
    """Return (kept_paths) after applying the v1 gates (range every edge, type terminal).

    Matches experiments/type_oracle_full/trie_utils.build_filtered_trie,
    including the fallback: if regex answer-type inference is empty, infer
    answer types from the terminal entities of the candidate paths.
    """
    if not ans_types:
        ans_types = oracle.infer_answer_types_from_paths(paths_list)
    kept = []
    for p in paths_list:
        admit = True
        for _, rel, tail in p:
            if not oracle.range_gate(rel, tail):
                admit = False
                break
        if admit:
            terminal = p[-1][2]
            # Match experiments/type_oracle_full/experiment.py: the type gate
            # fires at each path's OWN terminal hop (max_hop = len(p)), so
            # 1-hop paths are type-gated too.
            if not oracle.type_gate(terminal, ans_types, len(p), len(p)):
                admit = False
        if admit:
            kept.append(p)
    return kept


def gold_answer_set(data):
    return set(a.strip() for a in data["a_entity"])


def is_prefix(p, gold_paths):
    """True if path p is a prefix of (or equal to) any gold path.

    p is a tuple of triples (as produced by dfs); gold_paths are lists.
    """
    for gp in gold_paths:
        if len(p) <= len(gp):
            if p == tuple(gp[: len(p)]):
                return True
    return False


def compute_question_metrics(data, oracle, max_hop):
    g = utils.build_graph(data["graph"], undirected=False)
    entities = data.get("q_entity", [])
    if not entities:
        return None

    ans_types = oracle.infer_answer_types(data["question"])
    all_paths = utils.dfs(g, entities, max_hop)
    kept = gated_paths(all_paths, oracle, ans_types, max_hop)

    gold_ans = gold_answer_set(data)
    truth_paths = utils.get_truth_paths(data["q_entity"], data["a_entity"], g)

    def _metrics(paths):
        n = len(paths)
        if n == 0:
            return {"n": 0, "sir_a1": 0.0, "sir_a2": 0.0, "relevant_a1": 0, "relevant_a2": 0}
        rel_a1 = sum(1 for p in paths if p[-1][2].strip() in gold_ans)
        rel_a2 = sum(1 for p in paths if is_prefix(p, truth_paths))
        return {
            "n": n,
            "sir_a1": round(1.0 - rel_a1 / n, 4),
            "sir_a2": round(1.0 - rel_a2 / n, 4),
            "relevant_a1": rel_a1,
            "relevant_a2": rel_a2,
        }

    return {
        "gcr": _metrics(all_paths),
        "dca": _metrics(kept),
        "pruned": len(all_paths) - len(kept),
    }


def run(dataset_name, split, max_samples, max_hop):
    ds = load_dataset(f"rmanluo/{dataset_name}", split=split)
    if max_samples and max_samples < len(ds):
        ds = ds.select(range(max_samples))

    agg = {
        "gcr_a1": [], "gcr_a2": [], "dca_a1": [], "dca_a2": [],
        "n_gcr": 0, "n_dca": 0, "rel_gcr_a1": 0, "rel_dca_a1": 0,
        "rel_gcr_a2": 0, "rel_dca_a2": 0, "pruned": 0, "skipped": 0,
    }

    for i, d in enumerate(tqdm(ds, desc=dataset_name)):
        try:
            oracle = TypeOracle.from_graph(d["graph"])
        except Exception:
            agg["skipped"] += 1
            continue
        m = compute_question_metrics(d, oracle, max_hop)
        if m is None:
            agg["skipped"] += 1
            continue

        agg["gcr_a1"].append(m["gcr"]["sir_a1"])
        agg["gcr_a2"].append(m["gcr"]["sir_a2"])
        agg["dca_a1"].append(m["dca"]["sir_a1"])
        agg["dca_a2"].append(m["dca"]["sir_a2"])
        agg["n_gcr"] += m["gcr"]["n"]
        agg["n_dca"] += m["dca"]["n"]
        agg["rel_gcr_a1"] += m["gcr"]["relevant_a1"]
        agg["rel_dca_a1"] += m["dca"]["relevant_a1"]
        agg["rel_gcr_a2"] += m["gcr"]["relevant_a2"]
        agg["rel_dca_a2"] += m["dca"]["relevant_a2"]
        agg["pruned"] += m["pruned"]

    n_q = len(agg["gcr_a1"])
    return {
        "dataset": dataset_name,
        "samples": n_q,
        "max_hop": max_hop,
        "pooled_n_gcr": agg["n_gcr"],
        "pooled_n_dca": agg["n_dca"],
        "pooled_pruned": agg["pruned"],
        "cpr": round(agg["pruned"] / max(1, agg["n_gcr"]), 4),
        "sir_a1_gcr": round(sum(agg["gcr_a1"]) / max(1, n_q), 4),
        "sir_a1_dca": round(sum(agg["dca_a1"]) / max(1, n_q), 4),
        "sir_a2_gcr": round(sum(agg["gcr_a2"]) / max(1, n_q), 4),
        "sir_a2_dca": round(sum(agg["dca_a2"]) / max(1, n_q), 4),
        "pooled_sir_a1_gcr": round(1.0 - agg["rel_gcr_a1"] / max(1, agg["n_gcr"]), 4),
        "pooled_sir_a1_dca": round(1.0 - agg["rel_dca_a1"] / max(1, agg["n_dca"]), 4),
        "pooled_sir_a2_gcr": round(1.0 - agg["rel_gcr_a2"] / max(1, agg["n_gcr"]), 4),
        "pooled_sir_a2_dca": round(1.0 - agg["rel_dca_a2"] / max(1, agg["n_dca"]), 4),
        "skipped": agg["skipped"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=300)
    ap.add_argument("--hop", type=int, default=2)
    ap.add_argument("--split", default="test")
    ap.add_argument("--datasets", nargs="+", default=["RoG-webqsp"])
    args = ap.parse_args()

    results = []
    for ds_name in args.datasets:
        r = run(ds_name, args.split, args.max, args.hop)
        results.append(r)
        print("=" * 70)
        print(json.dumps(r, indent=2))
        print("=" * 70)

    out = os.path.join(os.path.dirname(__file__), "..", "results", "gold_sir_results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()