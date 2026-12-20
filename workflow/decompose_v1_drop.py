"""
decompose_v1_drop.py
====================
Decompose the DCA-Trie v1 Hits@1 drop into mechanistic categories.

On the controlled 300q WebQSP subset, GCR_Baseline answers 257/300 and
DCA_v1_Static answers 245/300 (a -4.0pp, McNemar p=0.0018 gap). For each
question where GCR is correct and v1 is wrong, classify the failure into
one of two mechanisms:

  FNR (gold path dropped):
      v1's gates remove *every* gold truth path. The constraint deleted
      the reasoning that would have led to a correct answer. This is the
      direct cost of pruning.

  DECODE (gold path survived but answer still wrong):
      at least one gold truth path survives v1's gates, yet the beam
      still fails to surface the correct answer. The pruning changed the
      token/beam dynamics (renormalisation over a smaller decode space,
      altered ordering, lost probability mass) even though the reasoning
      content was preserved. This is invasiveness in the sense of
      Beurer-Kellner et al. (2024) / Schall & de Melo (2025): the
      constraint distorts the model's preferred decoding trajectory
      without removing the correct content.

We additionally report, for the DECODE group, how often the gold answer
string is present anywhere in the v1 beam (i.e. the answer was reachable
but not selected), which distinguishes "answer reachable, not selected"
from "answer unreachable in the surviving path set".

Usage:
    uv run python workflow/decompose_v1_drop.py \
        --pred-dir results_from_vast/thesis1/thesis1/RoG-webqsp \
        [--max 300] [--hop 2] [--out results/v1_drop_decomposition.json]
"""

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from datasets import load_dataset
from tqdm import tqdm

from approach3_symbolic.type_oracle import TypeOracle
from src import utils
from src.utils.qa_utils import eval_hit, match

_PATH_RE = re.compile(
    r"# Reasoning Path:\s*(?P<path>[^\n#]+?)\s*# Answer:\s*(?P<answer>[^\n#]+)"
)


def load_rows(path):
    rows = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            rows[r["id"]] = r
    return rows


def answers_from_beam(prediction):
    """Collect every '# Answer:' string across all beam hypotheses."""
    if isinstance(prediction, str):
        prediction = [prediction]
    answers = []
    for hyp in prediction:
        for m in _PATH_RE.finditer(hyp):
            answers.append(m.group("answer").strip())
    return answers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--max", type=int, default=300)
    ap.add_argument("--hop", type=int, default=2)
    ap.add_argument("--out", default="results/v1_drop_decomposition.json")
    args = ap.parse_args()

    ds = load_dataset("rmanluo/RoG-webqsp", split="test")
    if args.max and args.max < len(ds):
        ds = ds.select(range(args.max))

    gcr_rows = load_rows(os.path.join(args.pred_dir, "predictions_GCR_Baseline.jsonl"))
    v1_rows = load_rows(os.path.join(args.pred_dir, "predictions_DCA_v1_Static.jsonl"))

    stats = {
        "n": 0,
        "gcr_hits": 0,
        "v1_hits": 0,
        "gcr_correct_v1_wrong": 0,
        "fnr_gold_dropped": 0,
        "decode_survived_wrong": 0,
        "decode_answer_in_beam": 0,
        "decode_answer_not_in_beam": 0,
        "answer_entity_unreachable": 0,
        "gcr_wrong_v1_correct": 0,
        "both_wrong": 0,
    }
    cases = {"fnr": [], "decode": [], "unreachable": []}

    for d in tqdm(ds, desc="decompose"):
        qid = d["id"]
        if qid not in gcr_rows or qid not in v1_rows:
            continue
        gcr_r = gcr_rows[qid]
        v1_r = v1_rows[qid]
        stats["n"] += 1

        gcr_hit = bool(eval_hit(" ".join(gcr_r["prediction"]), d["answer"]))
        v1_hit = bool(eval_hit(" ".join(v1_r["prediction"]), d["answer"]))
        if gcr_hit:
            stats["gcr_hits"] += 1
        if v1_hit:
            stats["v1_hits"] += 1

        if gcr_hit and not v1_hit:
            stats["gcr_correct_v1_wrong"] += 1

            oracle = TypeOracle.from_graph(d["graph"])
            entities = d.get("q_entity", [])
            g = utils.build_graph(d["graph"], undirected=False)
            all_paths = utils.dfs(g, entities, args.hop)
            ans_types = oracle.infer_answer_types(d["question"])
            if not ans_types:
                ans_types = oracle.infer_answer_types_from_paths(all_paths)

            kept = []
            for p in all_paths:
                admit = True
                for _, rel, tail in p:
                    if not oracle.range_gate(rel, tail):
                        admit = False
                        break
                if admit:
                    terminal = p[-1][2]
                    if not oracle.type_gate(terminal, ans_types, len(p), len(p)):
                        admit = False
                if admit:
                    kept.append(p)

            gold_ans = set(a.strip() for a in d["a_entity"])

            def _reachable(paths):
                return {p[-1][2].strip() for p in paths} & gold_ans

            reachable_before = _reachable(all_paths)
            reachable_after = _reachable(kept)

            # Answer-level check: is the gold answer string present anywhere
            # in the surviving path set (i.e. reachable at all), and is it
            # present in the beam?
            terminal_ans = {p[-1][2].strip() for p in kept}
            answer_reachable = len(terminal_ans & gold_ans) > 0

            beam_answers = answers_from_beam(v1_r["prediction"])
            answer_in_beam = any(match(b, a) for a in d["answer"] for b in beam_answers)

            if not reachable_before:
                # GCR's "hit" is a substring coincidence: the gold answer
                # entity is not reachable within L hops at all, so neither
                # GCR nor v1 had a path terminating at it. Not a pruning cost.
                stats["answer_entity_unreachable"] += 1
                cases["unreachable"].append(
                    {
                        "id": qid,
                        "question": d["question"],
                        "gold_ans": d["answer"],
                        "answer_in_beam": answer_in_beam,
                    }
                )
            elif not reachable_after:
                # The gold answer entity was reachable before the gates but
                # v1 pruned every path to it. Direct pruning cost.
                stats["fnr_gold_dropped"] += 1
                cases["fnr"].append(
                    {
                        "id": qid,
                        "question": d["question"],
                        "gold_ans": d["answer"],
                        "n_paths_before": len(all_paths),
                        "n_paths_after": len(kept),
                        "answer_reachable_in_survivors": answer_reachable,
                        "answer_in_beam": answer_in_beam,
                    }
                )
            else:
                # A gold-entity path survived the gates, yet the beam still
                # missed the answer. Invasiveness / decode dynamics.
                stats["decode_survived_wrong"] += 1
                if answer_reachable:
                    stats["decode_answer_in_beam"] += 1
                else:
                    stats["decode_answer_not_in_beam"] += 1
                cases["decode"].append(
                    {
                        "id": qid,
                        "question": d["question"],
                        "gold_ans": d["answer"],
                        "n_paths_before": len(all_paths),
                        "n_paths_after": len(kept),
                        "answer_reachable_in_survivors": answer_reachable,
                        "answer_in_beam": answer_in_beam,
                        "v1_top_answers": beam_answers[:3],
                    }
                )
        elif (not gcr_hit) and v1_hit:
            stats["gcr_wrong_v1_correct"] += 1
        elif (not gcr_hit) and (not v1_hit):
            stats["both_wrong"] += 1

    result = {
        **stats,
        "gcr_hit_rate": round(stats["gcr_hits"] / stats["n"], 4),
        "v1_hit_rate": round(stats["v1_hits"] / stats["n"], 4),
        "drop_pp": round(100 * (stats["gcr_hits"] - stats["v1_hits"]) / stats["n"], 1),
        "fnr_share_of_drop": round(
            stats["fnr_gold_dropped"] / max(1, stats["gcr_correct_v1_wrong"]), 4
        ),
        "decode_share_of_drop": round(
            stats["decode_survived_wrong"] / max(1, stats["gcr_correct_v1_wrong"]), 4
        ),
    }

    print("=" * 70)
    print(json.dumps(result, indent=2))
    print("=" * 70)
    print(f"\nFNR cases ({len(cases['fnr'])}):")
    for c in cases["fnr"]:
        print(f"  {c['id']}: {c['question'][:80]} | ans={c['gold_ans'][:40]} | "
              f"paths {c['n_paths_before']}->{c['n_paths_after']} | beam_has_ans={c['answer_in_beam']}")
    print(f"\nDECODE cases ({len(cases['decode'])}):")
    for c in cases["decode"]:
        print(f"  {c['id']}: {c['question'][:80]} | ans={c['gold_ans'][:40]} | "
              f"reachable={c['answer_reachable_in_survivors']} beam_has_ans={c['answer_in_beam']}")
    print(f"\nUNREACHABLE (substring-coincidence) cases ({len(cases['unreachable'])}):")
    for c in cases["unreachable"]:
        print(f"  {c['id']}: {c['question'][:80]} | ans={c['gold_ans'][:40]} | beam_has_ans={c['answer_in_beam']}")

    out_path = os.path.join(os.path.dirname(__file__), "..", args.out)
    with open(out_path, "w") as f:
        json.dump({"summary": result, "cases": cases}, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()