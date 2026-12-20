"""Build a reproducible, blinded sample of WebQSP validation paths.

Run with HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 uv run python
workflow/build_support_annotation_packet.py. No model or GPU is used.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from datasets import load_dataset

from workflow.typeoracle_dev_repair import (
    HISTORICAL_COMMIT,
    ROOT,
    VALIDATION_FINGERPRINT,
    historical_module,
    render_path,
    resolved_types,
    terminal_type_ok,
)

OUTPUT = ROOT / "docs" / "research-planning" / "support-annotation-v1"
SEED = 20261019_2
QUESTION_COUNT = 50
PATHS_PER_STRATUM = 2
STRATA = ("rejected_gold", "rejected_nongold", "retained_gold", "retained_nongold")


def select_questions(question_ids: list[str], count: int, seed: int) -> list[str]:
    if len(set(question_ids)) != len(question_ids):
        raise ValueError("Question IDs must be unique")
    if not 0 < count <= len(question_ids):
        raise ValueError("Question count is outside the population")
    return sorted(random.Random(seed).sample(sorted(question_ids), count))


def unique_sorted_paths(paths) -> list[tuple]:
    """Deduplicate the historical DFS output without relying on set order."""
    return sorted({tuple(tuple(edge) for edge in path) for path in paths})


def sample_question_paths(
    records: list[dict], question_id: str, seed: int, per_stratum: int
) -> list[dict]:
    """Uniformly sample up to k distinct paths within each question/stratum."""
    pools = defaultdict(list)
    for record in records:
        pools[record["stratum"]].append(record)
    selected = []
    for stratum in STRATA:
        pool = sorted(pools[stratum], key=lambda item: item["path"])
        count = min(per_stratum, len(pool))
        if not count:
            continue
        # A separate stable seed prevents a new stratum from changing the
        # draw in another stratum, and avoids Python's process-random hash().
        digest = hashlib.sha256(f"{seed}:{question_id}:{stratum}".encode()).digest()
        rng = random.Random(int.from_bytes(digest, "big"))
        for index in sorted(rng.sample(range(len(pool)), count)):
            selected.append({
                **pool[index],
                "stratum_size": len(pool),
                "within_question_probability": count / len(pool),
            })
    return selected


def csv_bytes(header: list[str], rows: list[list[str]]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(header)
    writer.writerows(rows)
    return stream.getvalue().encode()


def write_frozen(path: Path, content: bytes) -> None:
    if path.exists() and path.read_bytes() != content:
        raise RuntimeError(f"Refusing to replace frozen annotation artifact: {path}")
    path.write_bytes(content)


def main() -> None:
    dataset = load_dataset("rmanluo/RoG-webqsp", split="validation")
    if len(dataset) != 246 or dataset._fingerprint != VALIDATION_FINGERPRINT:
        raise RuntimeError("Validation dataset differs from the preregistered snapshot")
    ids = list(dataset["id"])
    chosen_ids = set(select_questions(ids, QUESTION_COUNT, SEED))
    oracle_module, oracle_sha = historical_module("approach3_symbolic/type_oracle.py")
    graph_module, graph_sha = historical_module("src/utils/graph_utils.py")
    selected = []
    population_paths = 0
    deduplicated_paths = 0
    selected_questions_with_paths = 0
    for data in dataset:
        if data["id"] not in chosen_ids:
            continue
        graph = graph_module.build_graph(data["graph"])
        raw_paths = graph_module.dfs(graph, data["q_entity"], 2)
        paths = unique_sorted_paths(raw_paths)
        population_paths += len(raw_paths)
        deduplicated_paths += len(paths)
        selected_questions_with_paths += bool(paths)
        oracle = oracle_module.TypeOracle.from_graph(data["graph"])
        expected, _ = resolved_types(oracle, data["question"], paths, oracle_module)
        gold = {answer.strip() for answer in data["a_entity"]}
        records = []
        for path in paths:
            is_gold = path[-1][2].strip() in gold
            admitted = all(oracle.range_gate(rel, tail) for _, rel, tail in path)
            admitted = admitted and terminal_type_ok(oracle, path, expected["legacy"])
            stratum = ("retained" if admitted else "rejected") + ("_gold" if is_gold else "_nongold")
            records.append({
                "question_id": data["id"],
                "question": data["question"],
                "path": path,
                "legacy_admitted": admitted,
                "gold_endpoint": is_gold,
                "stratum": stratum,
            })
        selected.extend(sample_question_paths(records, data["id"], SEED, PATHS_PER_STRATUM))

    if len(chosen_ids) != QUESTION_COUNT:
        raise AssertionError("Question draw was incomplete")
    random.Random(SEED + 1).shuffle(selected)
    packet_rows = []
    key = {}
    question_probability = QUESTION_COUNT / len(dataset)
    for index, record in enumerate(selected, 1):
        item_id = f"ANN-{index:04d}"
        packet_rows.append([item_id, record["question"], render_path(record["path"])])
        key[item_id] = {
            "question_id": record["question_id"],
            "stratum": record["stratum"],
            "legacy_admitted": record["legacy_admitted"],
            "gold_endpoint": record["gold_endpoint"],
            "stratum_size_within_question": record["stratum_size"],
            "question_inclusion_probability": question_probability,
            "path_inclusion_probability_given_question": record["within_question_probability"],
            "overall_inclusion_probability": question_probability * record["within_question_probability"],
        }
    packet = csv_bytes(["item_id", "question", "path"], packet_rows)
    key_bytes = (json.dumps(key, indent=2) + "\n").encode()
    manifest = {
        "dataset": "rmanluo/RoG-webqsp",
        "split": "validation",
        "dataset_fingerprint": dataset._fingerprint,
        "historical_commit": HISTORICAL_COMMIT,
        "historical_oracle_sha256": oracle_sha,
        "historical_graph_adapter_sha256": graph_sha,
        "question_population": len(dataset),
        "question_sample_size": QUESTION_COUNT,
        "selected_questions_with_paths": selected_questions_with_paths,
        "paths_per_question_stratum_cap": PATHS_PER_STRATUM,
        "selected_question_raw_paths": population_paths,
        "selected_question_distinct_paths": deduplicated_paths,
        "sampled_paths": len(selected),
        "seed": SEED,
        "sampling": "Uniform question draw without replacement; then uniform distinct-path draw without replacement within each question and legacy-gate x gold-endpoint stratum.",
        "packet_sha256": hashlib.sha256(packet).hexdigest(),
        "key_sha256": hashlib.sha256(key_bytes).hexdigest(),
        "annotation_status": "unlabeled",
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "unblinding").mkdir(exist_ok=True)
    write_frozen(OUTPUT / "packet.csv", packet)
    write_frozen(OUTPUT / "unblinding" / "key.json", key_bytes)
    write_frozen(OUTPUT / "manifest.json", (json.dumps(manifest, indent=2) + "\n").encode())
    blank_rows = [[row[0], "", "", "", ""] for row in packet_rows]
    form = csv_bytes(["item_id", "label", "answer_or_contribution", "supporting_hops", "reason"], blank_rows)
    write_frozen(OUTPUT / "unblinding" / "annotator_a.csv", form)
    reviewer_rows = [[item_id, question, path, "", "", "", ""]
                     for item_id, question, path in packet_rows]
    reviewer_form = csv_bytes(
        ["item_id", "question", "path", "label", "answer_or_contribution", "supporting_hops", "reason"],
        reviewer_rows,
    )
    write_frozen(OUTPUT / "annotator_b.csv", reviewer_form)
    print(json.dumps({
        "question_sample_size": QUESTION_COUNT,
        "selected_questions_with_paths": selected_questions_with_paths,
        "sampled_paths": len(selected),
        "sampled_strata": dict(Counter(record["stratum"] for record in selected)),
        "packet_sha256": manifest["packet_sha256"],
        "key_sha256": manifest["key_sha256"],
        "output": str(OUTPUT),
    }, indent=2))


if __name__ == "__main__":
    main()
