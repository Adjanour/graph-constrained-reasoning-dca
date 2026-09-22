"""
e3_verifier_rerank.py
=====================
E3 — answer-verifier re-ranking, computed offline on existing beams (no GPU).

Premise to test
---------------
"Filtering irrelevant paths helps accuracy." Selection-level filtering is
strictly less invasive than decode-time pruning (it never distorts generation,
it only removes candidates), so:

    if a *non-invasive* relevance filter cannot improve rank-1 accuracy,
    then an *invasive* decode-time prune cannot either (modulo its FNR cost).

This script re-ranks the k=10 GCR beams by keeping only candidates that pass a
given "verifier", then measures the official eval_hit on the new rank-1 answer.
It reproduces the offline analysis as a committed, runnable artifact.

Verifiers compared
------------------
  T0  no filter (GCR rank-1)                     — baseline
  T1  keep only gold-relevant candidates         — oracle UPPER BOUND
  T2  keep candidates whose terminal passes
      gold-derived answer types                  — ideal ontology (E2, offline)
  T3  keep candidates whose terminal passes
      regex-derived answer types                 — deployed TypeOracle (v1)

We also report official beam-recall (the paper's "Hits@1") to show that the
headline metric measures the whole beam, not the top answer.

Output: results/e3_verifier_rerank.json
"""

import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets import load_dataset  # noqa: E402

from approach3_symbolic.type_oracle import TypeOracle  # noqa: E402
from src import utils  # noqa: E402
from src.utils.qa_utils import eval_hit, match, normalize  # noqa: E402

BASE = Path(__file__).resolve().parents[1]
PREDS = BASE / "results_from_vast/thesis1/thesis1/RoG-webqsp/predictions_GCR_Baseline.jsonl"
OUT = BASE / "results/e3_verifier_rerank.json"

BEAM_RE = re.compile(r"# Reasoning Path:\s*(.*?)\s*# Answer:\s*(.*)")


def parse_beam_entry(entry):
    m = BEAM_RE.search(entry)
    if not m:
        return None, None
    path_str, ans = m.group(1).strip(), m.group(2).strip()
    return path_str, ans


def load_beams(path):
    rows = []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            beams = []
            for e in d["prediction"]:
                path_str, ans = parse_beam_entry(e)
                if ans is None:
                    continue
                terminal = path_str.split("->")[-1].strip() if path_str else None
                beams.append({"ans": ans, "terminal": terminal})
            rows.append((d["id"], beams, d["ground_truth"]))
    return rows


def rank1_evalhit(beams, gold):
    if not beams or not beams[0]["ans"]:
        return 0
    return int(eval_hit(beams[0]["ans"], gold))


def beam_recall(beams, gold):
    return int(any(rank1_evalhit([b], gold) for b in beams if b["ans"]))


# --- filters ---


def keep_gold_relevant(beams, gold):
    kept = [b for b in beams if b["ans"] and eval_hit(b["ans"], gold)]
    return kept or beams


def filter_types(beams, oracle, answer_types):
    if not answer_types:
        return beams
    kept = [b for b in beams if oracle.type_gate(b["terminal"], answer_types, 2, 2)]
    return kept or beams


def main():
    ds = load_dataset("rmanluo/RoG-webqsp", split="test")
    ds = {d["id"]: d for d in ds}

    rows = load_beams(PREDS)
    n = len(rows)

    # per-question oracle / answer types (cached; from_graph is slow)
    oracle_cache = {}
    regex_types_cache = {}

    def get_oracle(qid):
        if qid not in oracle_cache:
            oracle_cache[qid] = TypeOracle.from_graph(ds[qid]["graph"])
        return oracle_cache[qid]

    def get_regex_types(qid):
        if qid not in regex_types_cache:
            o = get_oracle(qid)
            g = utils.build_graph(ds[qid]["graph"], undirected=False)
            at = o.infer_answer_types(ds[qid]["question"])
            if not at:
                ents = ds[qid].get("q_entity", [])
                allp = utils.dfs(g, ents, 2)
                at = o.infer_answer_types_from_paths(allp)
            regex_types_cache[qid] = at
        return regex_types_cache[qid]

    def get_gold_types(qid):
        o = get_oracle(qid)
        types = set()
        for ent in ds[qid].get("a_entity", []):
            types |= set(o.get_types(ent))
        return types

    stats = defaultdict(int)
    per_question = []

    t0 = time.time()
    for i, (qid, beams, gold) in enumerate(rows):
        h0 = rank1_evalhit(beams, gold)

        b1 = keep_gold_relevant(beams, gold)
        h1 = rank1_evalhit(b1, gold)

        b2 = filter_types(beams, get_oracle(qid), get_gold_types(qid))
        h2 = rank1_evalhit(b2, gold)

        b3 = filter_types(beams, get_oracle(qid), get_regex_types(qid))
        h3 = rank1_evalhit(b3, gold)

        stats["n"] += 1
        stats["hits_t0"] += h0
        stats["hits_t1"] += h1
        stats["hits_t2"] += h2
        stats["hits_t3"] += h3
        stats["beam_recall"] += beam_recall(beams, gold)

        # mechanism
        if not h0:
            stats["hidden_correct"] += 1
            if h1:
                stats["t1_surfaced"] += 1
            if h2:
                stats["t2_surfaced"] += 1
            if h3:
                stats["t3_surfaced"] += 1
        if h0 and not h3:
            stats["t3_dropped_correct_r1"] += 1
        if h0 and not h2:
            stats["t2_dropped_correct_r1"] += 1

        if i % 50 == 0:
            print(f"  [{i}/{n}]", flush=True)

    n = stats["n"]
    summary = {
        "dataset": "RoG-webqsp (test)",
        "n_questions": n,
        "source_beams": str(PREDS.name),
        "note": (
            "Selection-level re-ranking on the frozen GCR k=10 beam. "
            "T1 is the oracle upper bound (keep gold-relevant only); T2/T3 are "
            "type gates with gold- vs regex-derived answer types."
        ),
        "rank1_hit_rate": {
            "T0_no_filter": round(stats["hits_t0"] / n, 4),
            "T1_gold_relevant_oracle": round(stats["hits_t1"] / n, 4),
            "T2_gold_types_ideal_ontology": round(stats["hits_t2"] / n, 4),
            "T3_regex_types_deployed": round(stats["hits_t3"] / n, 4),
        },
        "absolute": {
            "T0_no_filter": stats["hits_t0"],
            "T1_gold_relevant_oracle": stats["hits_t1"],
            "T2_gold_types_ideal_ontology": stats["hits_t2"],
            "T3_regex_types_deployed": stats["hits_t3"],
            "beam_recall_k10": stats["beam_recall"],
        },
        "headroom": {
            "relevance_filter_max_gain_pp": round((stats["hits_t1"] - stats["hits_t0"]) / n * 100, 1),
            "ideal_type_gain_pp": round((stats["hits_t2"] - stats["hits_t0"]) / n * 100, 1),
            "regex_type_gain_pp": round((stats["hits_t3"] - stats["hits_t0"]) / n * 100, 1),
        },
        "mechanism": {
            "hidden_correct_below_r1": stats["hidden_correct"],
            "surfaced_by_gold_relevance": stats["t1_surfaced"],
            "surfaced_by_gold_types": stats["t2_surfaced"],
            "surfaced_by_regex_types": stats["t3_surfaced"],
            "correct_r1_dropped_by_gold_types": stats["t2_dropped_correct_r1"],
            "correct_r1_dropped_by_regex_types": stats["t3_dropped_correct_r1"],
        },
        "elapsed_s": round(time.time() - t0, 1),
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(summary, f, indent=2)

    print()
    print(f"  written -> {OUT}")
    print(f"  T0 no filter (rank-1):           {summary['rank1_hit_rate']['T0_no_filter']}")
    print(f"  T1 gold-relevant (upper bound):  {summary['rank1_hit_rate']['T1_gold_relevant_oracle']}")
    print(f"  T2 gold-derived types:           {summary['rank1_hit_rate']['T2_gold_types_ideal_ontology']}")
    print(f"  T3 regex-derived types:          {summary['rank1_hit_rate']['T3_regex_types_deployed']}")
    print(f"  beam recall (paper 'Hits@1'):    {round(stats['beam_recall'] / n, 4)}")
    print(
        f"  headroom: relevance +{summary['headroom']['relevance_filter_max_gain_pp']}pp | "
        f"ideal types {summary['headroom']['ideal_type_gain_pp']:+.1f}pp | "
        f"regex types {summary['headroom']['regex_type_gain_pp']:+.1f}pp"
    )


if __name__ == "__main__":
    main()