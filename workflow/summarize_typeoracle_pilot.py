"""Summarize blind path labels after unblinding the saved gate-status key."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "docs" / "research-planning" / "typeoracle-dev-repair"
LABELS = {"supporting", "non_supporting", "unknown"}
MODES = ("none", "range_only", "legacy", "regex_narrow", "type_parent_bridge", "target_first")


def main():
    provenance = json.loads((DIRECTORY / "PILOT_PROVENANCE.json").read_text())
    for name, field in (("annotation_packet.csv", "annotation_packet_sha256"),
                        ("annotation_key.json", "annotation_key_sha256"),
                        ("pilot_labels.csv", "pilot_labels_sha256_at_unblinding")):
        digest = hashlib.sha256((DIRECTORY / name).read_bytes()).hexdigest()
        assert digest == provenance[field], f"{name} no longer matches the labeled pilot"
    packet = {row["item_id"]: row for row in csv.DictReader((DIRECTORY / "annotation_packet.csv").open())}
    labels = {row["item_id"]: row for row in csv.DictReader((DIRECTORY / "pilot_labels.csv").open())}
    key = json.loads((DIRECTORY / "annotation_key.json").read_text())
    assert len(packet) == len(labels) == len(key) == 24
    assert set(packet) == set(labels) == set(key)
    assert all(row["label"] in LABELS and row["reason"] for row in labels.values())
    assert all(not row["label"] and not row["reason"] for row in packet.values())
    strata = Counter(info["stratum"] for info in key.values())
    assert set(strata.values()) == {6} and len(strata) == 4

    label_counts = Counter(row["label"] for row in labels.values())
    lines = [
        "# Pilot path-support annotation on the validation split", "",
        "One reader labeled 24 completed graph paths from the question and relation chain "
        "without seeing the historical gate verdict or exact gold-endpoint flag. Labels were "
        "written to `pilot_labels.csv` before the key was opened; packet and key hashes are "
        "pinned in `PILOT_PROVENANCE.json`. The packet deliberately "
        "balances four gate-status × endpoint-status strata (six paths each), so its class "
        "fractions are **not** population SIR estimates and have no inter-annotator reliability.", "",
        f"Labels: {label_counts['supporting']} supporting, "
        f"{label_counts['non_supporting']} non-supporting, {label_counts['unknown']} unknown.", "",
        "| Condition | Supporting paths retained | Non-supporting paths rejected | Unknown paths retained |",
        "| --- | ---: | ---: | ---: |",
    ]
    for mode in MODES:
        supporting_retained = sum(row["label"] == "supporting" and key[item]["allowed"][mode]
                                  for item, row in labels.items())
        nonsupporting_rejected = sum(row["label"] == "non_supporting" and not key[item]["allowed"][mode]
                                     for item, row in labels.items())
        unknown_retained = sum(row["label"] == "unknown" and key[item]["allowed"][mode]
                               for item, row in labels.items())
        lines.append(f"| {mode} | {supporting_retained}/{label_counts['supporting']} | "
                     f"{nonsupporting_rejected}/{label_counts['non_supporting']} | "
                     f"{unknown_retained}/{label_counts['unknown']} |")
    lines += ["", "| Historical-gate / endpoint stratum | Supporting | Non-supporting | Unknown |",
              "| --- | ---: | ---: | ---: |"]
    for stratum in sorted(strata):
        counts = Counter(labels[item]["label"] for item, info in key.items() if info["stratum"] == stratum)
        lines.append(f"| {stratum} | {counts['supporting']} | {counts['non_supporting']} | {counts['unknown']} |")
    rejected_support = sum(
        row["label"] == "supporting" and not key[item]["allowed"]["legacy"]
        for item, row in labels.items()
    )
    retained_gold_nonsupport = sum(
        row["label"] == "non_supporting" and key[item]["stratum"] == "retained_gold"
        for item, row in labels.items()
    )
    lines += [
        "", f"{rejected_support} of {label_counts['supporting']} provisionally supporting paths are "
        "rejected by the historical gate. "
        f"{retained_gold_nonsupport}/6 *retained gold-endpoint* sampled paths are judged "
        "non-supporting. "
        "These examples demonstrate why endpoint membership and semantic support must not be "
        "treated as the same label. Because selection was stratified, the labels are from a "
        "single reader, and some paths are ambiguous, the table cannot establish a semantic "
        "false-negative rate or rank the repairs statistically. `unknown` is retained rather "
        "than forced into either binary class.", "",
        "The development graph-count screen in `RESULTS.md` found no repair eligible for a "
        "generation-time claim under the frozen threshold. The annotation pilot supports a "
        "different, narrower conclusion: exact gold endpoints are an imperfect proxy, and "
        "hard type rejection can remove relation chains that appear useful. A real semantic "
        "SIR experiment needs a larger probability sample, a written adjudication guide, "
        "at least two independent annotators, agreement reporting, and uncertainty bounds.", "",
    ]
    (DIRECTORY / "PILOT_ANNOTATION.md").write_text("\n".join(lines))
    print((DIRECTORY / "PILOT_ANNOTATION.md").read_text())


if __name__ == "__main__":
    main()
