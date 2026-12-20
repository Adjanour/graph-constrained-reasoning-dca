"""Validate independent support-path forms without unblinding gate outcomes."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "docs" / "research-planning" / "support-annotation-v1"
LABELS = {"supporting", "partial", "non_supporting", "unknown"}


def validate_form(rows: list[dict], expected_ids: list[str]) -> tuple[int, dict[str, str]]:
    if [row["item_id"] for row in rows] != expected_ids:
        raise ValueError("Annotation form IDs or row order differ from packet")
    labels = {}
    for row in rows:
        label = row["label"].strip()
        if not label:
            if any(row[field].strip() for field in ("answer_or_contribution", "supporting_hops", "reason")):
                raise ValueError(f"{row['item_id']} has notes but no label")
            continue
        if label not in LABELS:
            raise ValueError(f"{row['item_id']} has invalid label: {label}")
        if not row["reason"].strip():
            raise ValueError(f"{row['item_id']} needs a relation-based reason")
        if label in {"supporting", "partial"} and not row["answer_or_contribution"].strip():
            raise ValueError(f"{row['item_id']} needs its answer or contribution")
        if label in {"supporting", "partial"} and not row["supporting_hops"].strip():
            raise ValueError(f"{row['item_id']} needs its supporting hop numbers")
        labels[row["item_id"]] = label
    return len(labels), labels


def main() -> None:
    manifest = json.loads((DIRECTORY / "manifest.json").read_text())
    packet_bytes = (DIRECTORY / "packet.csv").read_bytes()
    key_bytes = (DIRECTORY / "unblinding" / "key.json").read_bytes()
    if hashlib.sha256(packet_bytes).hexdigest() != manifest["packet_sha256"]:
        raise RuntimeError("Packet differs from the frozen manifest")
    if hashlib.sha256(key_bytes).hexdigest() != manifest["key_sha256"]:
        raise RuntimeError("Unblinding key differs from the frozen manifest")
    packet = list(csv.DictReader(packet_bytes.decode().splitlines()))
    ids = [row["item_id"] for row in packet]
    if len(ids) != manifest["sampled_paths"] or len(set(ids)) != len(ids):
        raise RuntimeError("Packet row count or item IDs are invalid")
    annotations = {}
    counts = {}
    for reviewer in ("a", "b"):
        base = DIRECTORY / "unblinding" if reviewer == "a" else DIRECTORY
        rows = list(csv.DictReader((base / f"annotator_{reviewer}.csv").open()))
        if reviewer == "b" and any(
            (row["item_id"], row["question"], row["path"])
            != (item["item_id"], item["question"], item["path"])
            for row, item in zip(rows, packet)
        ):
            raise ValueError("Reviewer form question/path differs from frozen packet")
        counts[reviewer], annotations[reviewer] = validate_form(rows, ids)
    result = {"items": len(ids), "labeled_by_a": counts["a"], "labeled_by_b": counts["b"]}
    if all(count == len(ids) for count in counts.values()):
        pairs = Counter((annotations["a"][item], annotations["b"][item]) for item in ids)
        result["exact_agreement"] = sum(count for (a, b), count in pairs.items() if a == b) / len(ids)
        result["label_pairs"] = {f"{a} / {b}": count for (a, b), count in sorted(pairs.items())}
        result["status"] = "ready_for_adjudication"
    else:
        result["status"] = "awaiting_independent_labels"
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
