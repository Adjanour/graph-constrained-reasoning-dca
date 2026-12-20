"""CPU-only, preregistered TypeOracle repair study on WebQSP validation graphs.

Run offline with ``uv run python workflow/typeoracle_dev_repair.py`` after setting
HF_HUB_OFFLINE=1 and HF_DATASETS_OFFLINE=1. No model or GPU is loaded.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import re
import subprocess
import types
from collections import Counter, defaultdict
from pathlib import Path

from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "research-planning" / "typeoracle-dev-repair"
HISTORICAL_COMMIT = "6ac238f194d088a40872507927092d8425427efd"
VALIDATION_FINGERPRINT = "be60b085e2f5bc4f"
SEED = 20261019
MODES = ("none", "range_only", "legacy", "regex_narrow", "type_parent_bridge", "target_first")
REPAIRS = ("regex_narrow", "type_parent_bridge", "target_first")

# Explicit, deliberately small semantic bridges; no test examples are imported.
TYPE_PARENTS = {
    "US President": frozenset({"Person", "Politician"}),
    "US Vice President": frozenset({"Person", "Politician"}),
    "Celebrity": frozenset({"Person"}),
    "Neighborhood": frozenset({"Location"}),
    "Canadian Province": frozenset({"Administrative Division", "Location"}),
    "Airport": frozenset({"Location"}),
    "Cemetery": frozenset({"Location", "Place of interment"}),
    "River": frozenset({"Location"}),
    "US County": frozenset({"Administrative Division", "Location"}),
}


def historical_module(path: str) -> tuple[types.ModuleType, str]:
    source = subprocess.check_output(["git", "show", f"{HISTORICAL_COMMIT}:{path}"], cwd=ROOT)
    module = types.ModuleType("historical_" + Path(path).stem)
    exec(compile(source, path, "exec"), module.__dict__)
    return module, hashlib.sha256(source).hexdigest()


def narrow_answer_types(oracle, question: str, oracle_module) -> frozenset[str]:
    """Retain original patterns except its overbroad ``what.*do`` rule."""
    normalized = oracle._normalize_question(question)
    matched = set()
    for pattern, key in oracle_module._QUESTION_PATTERNS:
        if pattern.pattern == r"\bwhat.*profession|what.*do\b":
            continue
        if pattern.search(normalized):
            matched.update(oracle_module.ANSWER_TYPE_MAP.get(key, ()))
    if re.search(r"\b(?:profession|job|occupation)\b", normalized, re.I):
        matched.update(oracle_module.ANSWER_TYPE_MAP["profession"])
    return frozenset(matched)


def target_first_answer_types(oracle, question: str, oracle_module) -> frozenset[str]:
    """Only leading answer-target templates constrain terminal types."""
    q = oracle._normalize_question(question).strip().lower()
    groups = oracle_module.ANSWER_TYPE_MAP
    if re.match(r"^who\b", q):
        return groups["who"]
    if re.match(r"^where\b", q):
        return groups["location"]
    if re.match(r"^(?:when\b|what\s+year\b)", q):
        return groups["date"]
    explicit = re.match(r"^(?:what|which)\s+(\w+)\b", q)
    if explicit:
        noun = explicit.group(1)
        if noun in {"country", "countries", "city", "cities", "county", "counties", "airport", "airports"}:
            return groups["location"]
        if noun in {"language", "languages"}:
            return groups["language"]
        if noun in {"film", "films", "movie", "movies"}:
            return groups["film"]
        if noun in {"profession", "professions", "job", "jobs", "occupation", "occupations"}:
            return groups["profession"]
    return frozenset()


def terminal_type_ok(oracle, path, expected_types, bridge: bool = False) -> bool:
    end = path[-1][2]
    if oracle.type_gate(end, expected_types, len(path), len(path)):
        return True
    if not bridge:
        return False
    recorded_types = oracle.get_types(end)
    parents = set().union(*(TYPE_PARENTS.get(typ, ()) for typ in recorded_types))
    return bool(parents & expected_types)


def render_path(path) -> str:
    """Render the graph triples legibly for blind annotation."""
    parts = [path[0][0]]
    for _, relation, tail in path:
        parts.extend((relation, tail))
    return " -> ".join(parts)


def resolved_types(oracle, question, paths, oracle_module):
    legacy = oracle.infer_answer_types(question)
    narrow = narrow_answer_types(oracle, question, oracle_module)
    legacy_fallback = not legacy
    narrow_fallback = not narrow
    if legacy_fallback:
        legacy = oracle.infer_answer_types_from_paths(paths)
    if narrow_fallback:
        narrow = oracle.infer_answer_types_from_paths(paths)
    return {
        "legacy": legacy,
        "regex_narrow": narrow,
        "type_parent_bridge": legacy,
        "target_first": target_first_answer_types(oracle, question, oracle_module),
    }, {"legacy": legacy_fallback, "regex_narrow": narrow_fallback}


def candidates_for_annotation(reservoirs, rng):
    """Choose six per stratum while preferring distinct questions."""
    selected = []
    for stratum in sorted(reservoirs):
        pool = list(reservoirs[stratum])
        rng.shuffle(pool)
        chosen, seen = [], set()
        for record in pool:
            if record["question_id"] in seen:
                continue
            chosen.append(record)
            seen.add(record["question_id"])
            if len(chosen) == 6:
                break
        if len(chosen) < 6:
            extras = [record for record in pool if record not in chosen]
            chosen.extend(extras[: 6 - len(chosen)])
        selected.extend(chosen)
    rng.shuffle(selected)
    return selected


def main():
    oracle_module, oracle_sha = historical_module("approach3_symbolic/type_oracle.py")
    graph_module, graph_sha = historical_module("src/utils/graph_utils.py")
    dataset = load_dataset("rmanluo/RoG-webqsp", split="validation")
    assert len(dataset) == 246
    assert dataset._fingerprint == VALIDATION_FINGERPRINT, "Cached dataset revision changed"
    ids = list(dataset["id"])
    assert len(ids) == len(set(ids))

    totals = {mode: Counter() for mode in MODES}
    per_question = []
    stratum_counts = Counter()
    reservoirs = defaultdict(list)
    rng = random.Random(SEED)
    reservoir_size = 300

    for index, data in enumerate(dataset):
        graph = graph_module.build_graph(data["graph"])
        # The historical DFS follows set-backed graph edges. Sort its completed
        # paths before reservoir sampling so item IDs remain stable across runs.
        paths = sorted(
            graph_module.dfs(graph, data["q_entity"], 2),
            key=lambda path: tuple(tuple(edge) for edge in path),
        )
        oracle = oracle_module.TypeOracle.from_graph(data["graph"])
        expected, fallback = resolved_types(oracle, data["question"], paths, oracle_module)
        gold = {answer.strip() for answer in data["a_entity"]}
        counts = {mode: Counter() for mode in MODES}
        for path in paths:
            end = path[-1][2].strip()
            is_gold = end in gold
            range_ok = all(oracle.range_gate(rel, tail) for _, rel, tail in path)
            allowed = {
                "none": True,
                "range_only": range_ok,
                "legacy": range_ok and terminal_type_ok(oracle, path, expected["legacy"]),
                "regex_narrow": range_ok and terminal_type_ok(oracle, path, expected["regex_narrow"]),
                "type_parent_bridge": range_ok and terminal_type_ok(
                    oracle, path, expected["type_parent_bridge"], bridge=True),
                "target_first": range_ok and terminal_type_ok(oracle, path, expected["target_first"]),
            }
            for mode in MODES:
                counts[mode]["retained"] += allowed[mode]
                counts[mode]["gold_retained"] += bool(is_gold and allowed[mode])
            stratum = ("retained" if allowed["legacy"] else "rejected") + "_" + (
                "gold" if is_gold else "nongold")
            stratum_counts[stratum] += 1
            sample = {
                "question_id": data["id"], "question": data["question"],
                "path": path, "gold_endpoint": is_gold,
                "allowed": allowed, "stratum": stratum,
            }
            pool = reservoirs[stratum]
            if len(pool) < reservoir_size:
                pool.append(sample)
            else:
                position = rng.randrange(stratum_counts[stratum])
                if position < reservoir_size:
                    pool[position] = sample
        gold_before = counts["none"]["gold_retained"]
        row = {
            "id": data["id"], "question": data["question"],
            "n_candidates": len(paths), "gold_paths_before": gold_before,
            "legacy_type_fallback": fallback["legacy"],
            "regex_narrow_type_fallback": fallback["regex_narrow"],
            "cap_reached": len(paths) >= 50000,
            "conditions": {},
        }
        for mode in MODES:
            retained = counts[mode]["retained"]
            gold_retained = counts[mode]["gold_retained"]
            condition = {
                "retained": retained,
                "gold_retained": gold_retained,
                "lost_all_gold": bool(gold_before and not gold_retained),
            }
            row["conditions"][mode] = condition
            totals[mode]["candidates_before"] += len(paths)
            totals[mode]["candidates_after"] += retained
            totals[mode]["gold_before"] += gold_before
            totals[mode]["gold_after"] += gold_retained
            totals[mode]["reachable_before"] += bool(gold_before)
            totals[mode]["lost_all_gold_questions"] += condition["lost_all_gold"]
        per_question.append(row)
        if index % 25 == 0:
            print(f"Validation graphs: {index + 1}/{len(dataset)}", flush=True)

    summary = {}
    for mode in MODES:
        t = dict(totals[mode])
        t["cpr_pct"] = 100 * (1 - t["candidates_after"] / t["candidates_before"])
        t["gold_path_preservation_pct"] = 100 * t["gold_after"] / t["gold_before"]
        t["question_reachability_loss_pct"] = 100 * t["lost_all_gold_questions"] / t["reachable_before"]
        summary[mode] = t
    legacy = summary["legacy"]
    eligible = {
        mode: bool(summary[mode]["cpr_pct"] >= 0.5 * legacy["cpr_pct"]
                   and legacy["lost_all_gold_questions"] > 0
                   and summary[mode]["lost_all_gold_questions"] <= 0.5 * legacy["lost_all_gold_questions"])
        for mode in REPAIRS
    }

    OUTPUT.mkdir(parents=True, exist_ok=True)
    packet = candidates_for_annotation(reservoirs, rng)
    assert len(packet) == 24, f"Could not fill all strata: {dict(stratum_counts)}"
    packet_stream = io.StringIO(newline="")
    writer = csv.writer(packet_stream)
    writer.writerow(["item_id", "question", "path", "label", "reason"])
    for i, item in enumerate(packet, 1):
        writer.writerow([f"VAL-{i:02d}", item["question"],
                         render_path(item["path"]), "", ""])
    packet_bytes = packet_stream.getvalue().encode()
    key_text = json.dumps({f"VAL-{i:02d}": {
        "question_id": item["question_id"], "stratum": item["stratum"],
        "gold_endpoint": item["gold_endpoint"], "allowed": item["allowed"],
    } for i, item in enumerate(packet, 1)}, indent=2)
    provenance_file = OUTPUT / "PILOT_PROVENANCE.json"
    if provenance_file.exists():
        provenance = json.loads(provenance_file.read_text())
        if hashlib.sha256(packet_bytes).hexdigest() != provenance["annotation_packet_sha256"]:
            raise RuntimeError("Annotation packet changed; preserving existing blinded labels")
        if hashlib.sha256(key_text.encode()).hexdigest() != provenance["annotation_key_sha256"]:
            raise RuntimeError("Annotation key changed; preserving existing blinded labels")
    (OUTPUT / "annotation_packet.csv").write_bytes(packet_bytes)
    (OUTPUT / "annotation_key.json").write_text(key_text)
    report = {
        "study": "typeoracle-dev-repair-1", "dataset": "rmanluo/RoG-webqsp",
        "split": "validation", "n": len(dataset), "dataset_fingerprint": dataset._fingerprint,
        "ordered_id_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        "historical_commit": HISTORICAL_COMMIT,
        "historical_oracle_sha256": oracle_sha,
        "historical_graph_adapter_sha256": graph_sha,
        "annotation_seed": SEED,
        "annotation_stratum_sizes": dict(stratum_counts),
        "legacy_type_fallback_questions": sum(r["legacy_type_fallback"] for r in per_question),
        "regex_narrow_type_fallback_questions": sum(r["regex_narrow_type_fallback"] for r in per_question),
        "graph_cap_hits": sum(r["cap_reached"] for r in per_question),
        "summary": summary,
        "repair_eligible_for_generation_test": eligible,
    }
    (OUTPUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    with (OUTPUT / "per_question.jsonl").open("w") as stream:
        for row in per_question:
            stream.write(json.dumps(row) + "\n")
    lines = [
        "# WebQSP validation TypeOracle repair study", "",
        "Exploratory CPU-only analysis under [`TYPEORACLE_DEV_REPAIR_STUDY.md`](../../TYPEORACLE_DEV_REPAIR_STUDY.md). "
        "No model answer or runtime result is inferred from these graph counts.", "",
        f"Validation questions: {len(dataset)}; fingerprint `{dataset._fingerprint}`; "
        f"ordered-ID SHA-256 `{report['ordered_id_sha256']}`. "
        f"Graph cap hits: {report['graph_cap_hits']}.", "",
        "| Condition | CPR | Gold paths preserved | Initially reachable questions losing all gold paths | Eligible for generation test? |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for mode in MODES:
        t = summary[mode]
        decision = "yes" if eligible.get(mode) else "no" if mode in REPAIRS else "control"
        lines.append(f"| {mode} | {t['cpr_pct']:.2f}% "
                     f"({t['candidates_before'] - t['candidates_after']:,}/{t['candidates_before']:,}) | "
                     f"{t['gold_path_preservation_pct']:.2f}% ({t['gold_after']:,}/{t['gold_before']:,}) | "
                     f"{t['lost_all_gold_questions']}/{t['reachable_before']} "
                     f"({t['question_reachability_loss_pct']:.2f}%) | {decision} |")
    lines += ["", "| Repair vs legacy | Lost-reachability questions recovered | Newly lost |",
              "| --- | ---: | ---: |"]
    for mode in REPAIRS:
        recovered = sum(row["conditions"]["legacy"]["lost_all_gold"]
                        and not row["conditions"][mode]["lost_all_gold"] for row in per_question)
        newly_lost = sum(not row["conditions"]["legacy"]["lost_all_gold"]
                         and row["conditions"][mode]["lost_all_gold"] for row in per_question)
        lines.append(f"| {mode} | {recovered} | {newly_lost} |")
    lines += ["", "The eligibility rule requires at least half the legacy CPR and at most "
              "half its lost-reachable-question count. This is a screening rule for a later "
              "matched generation experiment, not evidence that a repair improves answers. "
              "The historical range-only policy removes zero candidates on this validation "
              "split, so the measured pruning comes from terminal types in this setting. "
              "The 24-item blinded path packet and separate key are in this directory; "
              "single-annotator labels cannot validate population semantic SIR.", ""]
    (OUTPUT / "RESULTS.md").write_text("\n".join(lines))
    print((OUTPUT / "RESULTS.md").read_text())


if __name__ == "__main__":
    main()
