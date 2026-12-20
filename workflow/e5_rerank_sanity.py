"""
e5_rerank_sanity.py
===================
R1 sanity check for the two-tier framing (docs/RESEARCH_REFRAMING.md, Tier 1).

Premise to test
---------------
Tier 1 of the two-tier thesis claims: pure re-scoring (ordering only, zero
truncation) of the constrained decoder's candidate set can capture a
meaningful fraction of the E1 oracle ceiling (+8.0pp: 77.67 -> 85.67 rank-1
official eval on the frozen GCR k=10 beam, 300 questions).

Protocol (mirrors workflow/e3_verifier_rerank.py):
  - Same frozen beam file: results_from_vast/thesis1/.../predictions_GCR_Baseline.jsonl
  - Same official eval_hit on the rank-1 answer, same 300 questions.

Difference: candidates are re-ordered by a *deployable* relevance signal:
zero-shot bi-encoder cosine (sentence-transformers/all-MiniLM-L6-v2) between
the question and (a) the full path string, (b) the terminal entity alone.
No candidates are removed; ties keep original beam order. FNR is zero by
construction.

Outcomes and their readings:
  - R1 rank-1 clearly above T0 (77.67) and moving toward T1 (85.67):
    Tier 1 is viable; proceed to decode-time integration.
  - R1 at or below T0: pure ordering with a deployable signal adds nothing;
    fall back to Tier 2 (truncation with swept k) as the only mechanism.

Output: results/e5_rerank_sanity.json
"""

import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from src.utils.qa_utils import eval_hit  # noqa: E402

BASE = Path(__file__).resolve().parents[1]
PREDS = BASE / "results_from_vast/thesis1/thesis1/RoG-webqsp/predictions_GCR_Baseline.jsonl"
OUT_DEFAULT = BASE / "results/e5_rerank_sanity.json"

BEAM_RE = re.compile(r"# Reasoning Path:\s*(.*?)\s*# Answer:\s*(.*)")


def parse_args():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2",
                    help="Encoder: HF name or local path (e.g. a fine-tuned reranker)")
    ap.add_argument("--out", default=None, help="Output JSON path")
    return ap.parse_args()



def parse_beam_entry(entry):
    m = BEAM_RE.search(entry)
    if not m:
        return None
    return m.group(1).strip(), m.group(2).strip()


def load_beams(path):
    rows = []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            beams = []
            for e in d["prediction"]:
                parsed = parse_beam_entry(e)
                if parsed is None:
                    continue
                path_str, ans = parsed
                terminal = path_str.split("->")[-1].strip() if path_str else ""
                beams.append({"path": path_str, "ans": ans, "terminal": terminal})
            rows.append((d["id"], d["question"], beams, d["ground_truth"]))
    return rows


def rank1_evalhit(beams, gold):
    if not beams or not beams[0]["ans"]:
        return 0
    return int(eval_hit(beams[0]["ans"], gold))


def beam_recall(beams, gold):
    return int(any(rank1_evalhit([b], gold) for b in beams if b["ans"]))


def resort(beams, scores):
    """Stable re-order by score descending; ties keep original beam order."""
    order = sorted(range(len(beams)), key=lambda i: (-scores[i], i))
    return [beams[i] for i in order]


def main():
    args = parse_args()
    out_path = Path(args.out) if args.out else OUT_DEFAULT

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(args.model)
    rows = load_beams(PREDS)
    stats = {
        "n": 0,
        "hits_t0": 0,
        "hits_r1_path": 0,
        "hits_r1_terminal": 0,
        "recall_k10": 0,
        "broken_path": 0,
        "gained_path": 0,
        "broken_terminal": 0,
        "gained_terminal": 0,
    }
    t0_wall = time.time()
    for qid, question, beams, gold in rows:
        if not beams:
            continue
        stats["n"] += 1
        h_t0 = rank1_evalhit(beams, gold)
        stats["hits_t0"] += h_t0
        stats["recall_k10"] += beam_recall(beams, gold)

        q_emb = model.encode(question, show_progress_bar=False)

        # Variant A: score full path strings
        p_embs = model.encode(
            [b["path"] or b["ans"] for b in beams], show_progress_bar=False
        )
        sims = (p_embs @ q_emb) / (
            np.linalg.norm(p_embs, axis=1) * np.linalg.norm(q_emb) + 1e-9
        )
        b_path = resort(beams, sims.tolist())
        h_path = rank1_evalhit(b_path, gold)
        stats["hits_r1_path"] += h_path
        stats["broken_path"] += max(0, h_t0 - h_path)
        stats["gained_path"] += max(0, h_path - h_t0)

        # Variant B: score terminal entities only
        t_embs = model.encode(
            [b["terminal"] or b["ans"] for b in beams], show_progress_bar=False
        )
        sims_t = (t_embs @ q_emb) / (
            np.linalg.norm(t_embs, axis=1) * np.linalg.norm(q_emb) + 1e-9
        )
        b_term = resort(beams, sims_t.tolist())
        h_term = rank1_evalhit(b_term, gold)
        stats["hits_r1_terminal"] += h_term
        stats["broken_terminal"] += max(0, h_t0 - h_term)
        stats["gained_terminal"] += max(0, h_term - h_t0)

    n = max(stats["n"], 1)
    payload = {
        "dataset": "RoG-webqsp (test)",
        "n_questions": stats["n"],
        "source_beams": str(PREDS.relative_to(BASE)),
        "encoder": args.model,
        "note": (
            "R1 sanity check: pure re-scoring of the frozen GCR k=10 beam, "
            "no truncation, zero FNR by construction. Reference points: "
            "T0=77.67 / T1=85.67 / T3=71.33 (zero-shot MiniLM run: "
            "R1_path=62.0, R1_terminal=50.33)."
        ),
        "rank1_hit_rate": {
            "T0_no_filter": stats["hits_t0"] / n,
            "R1_path_cosine": stats["hits_r1_path"] / n,
            "R1_terminal_cosine": stats["hits_r1_terminal"] / n,
        },
        "absolute": {
            k: stats[k]
            for k in ("hits_t0", "hits_r1_path", "hits_r1_terminal", "recall_k10")
        },
        "flips": {
            "t0_broken_by_path_rerank": stats["broken_path"],
            "t0_gained_by_path_rerank": stats["gained_path"],
            "t0_broken_by_terminal_rerank": stats["broken_terminal"],
            "t0_gained_by_terminal_rerank": stats["gained_terminal"],
        },
        "elapsed_s": round(time.time() - t0_wall, 1),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
