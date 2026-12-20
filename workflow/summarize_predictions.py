"""
summarize_predictions.py
========================
Summarize saved prediction JSONL files with the paper's audited metrics.

Purpose
-------
The audited WebQSP tables (``FINAL_PROJECT/paper/audit_results.py``) are tied to
the ``thesis1``/``lazycal1`` archives and the WebQSP dataset.  This script does
the same arithmetic on *any* run directory, using the dataset-free fields
already stored in each record (``ground_truth``, ``prediction``, ``timing_s``,
``n_paths_all``), so that new runs (CWQ subsets, full WebQSP, gate ablations)
can be summarized under identical metric definitions and compared directly to
the audited tables.

Metrics (same definitions as the audit evaluator)
-------------------------------------------------
  rank1  — official hit on the top-ranked (first) beam
  beam   — official hit on any beam; this is the "Hits@1" reported in the paper
  raw    — hit on the concatenated raw text (legacy, kept for continuity)

Paired tests use an exact two-sided McNemar (binomial) against the baseline
condition, matched on question ID.

Usage
-----
  # Auto-discover predictions_*.jsonl in a run directory
  python workflow/summarize_predictions.py --dir results_from_vast/cwq1/RoG-cwq

  # Add conditions stored elsewhere (repeatable)
  python workflow/summarize_predictions.py \
      --dir results_from_vast/thesis1/thesis1/RoG-webqsp \
      --file DCA_v3_NoGates=results_from_vast/lazycal1/lazycal1/RoG-webqsp/predictions_DCA_v3_NoGates.jsonl

  # Write the JSON summary
  python workflow/summarize_predictions.py --dir ... --out results/cwq300_summary.json

Notes
-----
- Every condition must share the identical ID set, or the pairing is refused
  (a mismatch means the runs are not comparable and should not be averaged).
- The ``--baseline`` mode must be present; default ``GCR_Baseline``.
"""

import argparse
import json
import math
import re
import statistics
import string
import sys
from pathlib import Path

# --- metric definitions, copied verbatim from FINAL_PROJECT/paper/audit_results.py
# (kept in sync deliberately: identical arithmetic, different inputs).


def normalize(text):
    text = "".join(c for c in text.lower() if c not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"\b(<pad>)\b", " ", text)
    return " ".join(text.split())


def hit(answer, gold):
    return bool(answer) and any(normalize(g) in normalize(answer) for g in gold if normalize(g))


def extract(text, mode):
    marker = re.search(r"(?:#\s*|(?:^|\n)[ \t]*)Answer:[ \t]*", text, re.I)
    if marker:
        return text[marker.end():].split("\n#", 1)[0].strip()
    if mode.startswith("DCA_v2_"):
        path = re.fullmatch(r"\s*<PATH>(.*?)</PATH>\s*", text, re.S)
        if path and "->" in path[1]:
            return path[1].rsplit("->", 1)[1].strip()
    return ""


def outcomes(record):
    predictions = record.get("prediction") or []
    beams = [predictions] if isinstance(predictions, str) else predictions
    answers = [extract(text, record["mode"]) for text in beams]
    flags = [hit(answer, record["ground_truth"]) for answer in answers]
    return {
        "rank1": bool(flags and flags[0]),
        "beam": any(flags),
        "raw": hit(" ".join(beams), record["ground_truth"]),
        "missing_rank1": not answers or not answers[0],
        "n_hypotheses": len(beams),
    }


def mcnemar(left, right):
    losses = sum(a and not b for a, b in zip(left, right))
    wins = sum(b and not a for a, b in zip(left, right))
    discordant = losses + wins
    if discordant == 0:
        return {"losses": 0, "wins": 0, "p_two_sided": 1.0, "delta_pp": 0.0}
    p = min(
        1.0,
        2 * sum(math.comb(discordant, k) for k in range(min(losses, wins) + 1)) / 2 ** discordant,
    )
    return {
        "losses": losses,
        "wins": wins,
        "p_two_sided": p,
        "delta_pp": 100 * (wins - losses) / len(left),
    }


# --- I/O -------------------------------------------------------------------


def load_records(path: Path, mode_hint: str | None = None):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    records = {}
    for r in rows:
        if mode_hint is not None:
            r.setdefault("mode", mode_hint)
        qid = r["id"]
        if qid in records:
            raise SystemExit(f"duplicate id {qid} in {path}")
        records[qid] = r
    return records


def discover(directory: Path):
    found = {}
    for path in sorted(directory.glob("predictions_*.jsonl")):
        mode = path.name[len("predictions_"):-len(".jsonl")]
        found[mode] = path
    return found


def parse_files(specs):
    out = {}
    for spec in specs:
        if "=" not in spec:
            raise SystemExit(f"--file expects MODE=PATH, got {spec!r}")
        mode, path = spec.split("=", 1)
        out[mode.strip()] = Path(path.strip())
    return out


def summarize(sources: dict, baseline: str):
    records = {mode: load_records(path, mode_hint=mode) for mode, path in sources.items()}
    if baseline not in records:
        raise SystemExit(f"baseline {baseline!r} not among {sorted(records)}")

    ids = list(records[baseline])
    for mode, rows in records.items():
        missing = set(ids) - set(rows)
        extra = set(rows) - set(ids)
        if missing or extra:
            raise SystemExit(
                f"{mode}: ID set differs from {baseline} "
                f"(missing={len(missing)}, extra={len(extra)}); runs are not comparable"
            )

    scored = {mode: {q: outcomes(rows[q]) for q in ids} for mode, rows in records.items()}

    summaries = {}
    for mode, rows in records.items():
        s = {
            "rank1": sum(scored[mode][q]["rank1"] for q in ids),
            "beam": sum(scored[mode][q]["beam"] for q in ids),
            "raw": sum(scored[mode][q]["raw"] for q in ids),
            "n": len(ids),
        }
        s["rank1_pct"] = round(100 * s["rank1"] / s["n"], 1)
        s["beam_pct"] = round(100 * s["beam"] / s["n"], 1)
        timings = [rows[q]["timing_s"] for q in ids if "timing_s" in rows[q]]
        if timings:
            s["mean_timing_s"] = round(statistics.mean(timings), 2)
        n_paths = [rows[q]["n_paths_all"] for q in ids if "n_paths_all" in rows[q]]
        if n_paths:
            s["mean_candidate_paths"] = round(statistics.mean(n_paths), 1)
        filt = [rows[q].get("n_paths_filtered") for q in ids]
        if any(f is not None for f in filt):
            tot_all = sum(rows[q].get("n_paths_all", 0) for q in ids)
            tot_filt = sum(f or 0 for f in filt)
            s["reduction_pct"] = round(100 * (1 - tot_filt / max(1, tot_all)), 1)
        summaries[mode] = s

    pairs = {}
    for mode in records:
        if mode == baseline:
            continue
        pairs[mode] = {
            metric: mcnemar(
                [scored[baseline][q][metric] for q in ids],
                [scored[mode][q][metric] for q in ids],
            )
            for metric in ("rank1", "beam", "raw")
        }

    return {"n": len(ids), "baseline": baseline, "summaries": summaries,
            "paired_against_baseline": pairs, "question_ids": ids}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", help="run directory containing predictions_*.jsonl")
    ap.add_argument("--file", action="append", default=[],
                    help="extra condition as MODE=PATH (repeatable)")
    ap.add_argument("--baseline", default="GCR_Baseline")
    ap.add_argument("--out", help="write the JSON summary here")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    sources = {}
    if args.dir:
        sources.update(discover(Path(args.dir)))
    sources.update(parse_files(args.file))
    if not sources:
        raise SystemExit("nothing to summarize: pass --dir and/or --file")

    report = summarize(sources, args.baseline)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n")

    if not args.quiet:
        n = report["n"]
        print(f"\nn = {n}  (baseline: {report['baseline']})\n")
        header = f"{'condition':<24}{'rank1':>8}{'beam':>8}{'raw':>8}{'sec/q':>8}  paired vs baseline"
        print(header)
        print("-" * len(header))
        for mode, s in report["summaries"].items():
            timing = s.get("mean_timing_s", float("nan"))
            line = f"{mode:<24}{s['rank1']:>8}{s['beam']:>8}{s['raw']:>8}{timing:>8.2f}"
            if mode in report["paired_against_baseline"]:
                p = report["paired_against_baseline"][mode]["rank1"]
                line += f"  {p['delta_pp']:+.1f}pp  loss/wins {p['losses']}/{p['wins']}  p={p['p_two_sided']:.4g}"
            print(line)
        if args.out:
            print(f"\nwritten -> {args.out}")


if __name__ == "__main__":
    main()
