"""Sampling and artifact invariants for the blinded support-path packet."""

import tempfile
import unittest
from pathlib import Path

from workflow.build_support_annotation_packet import (
    sample_question_paths,
    select_questions,
    unique_sorted_paths,
    write_frozen,
)
from workflow.check_support_annotations import validate_form


class AnnotationSamplingTests(unittest.TestCase):
    def test_question_draw_is_independent_of_input_order(self):
        ids = [f"q-{i}" for i in range(20)]
        self.assertEqual(select_questions(ids, 7, 42), select_questions(list(reversed(ids)), 7, 42))

    def test_path_draw_is_stable_and_probability_uses_full_stratum(self):
        records = [
            {"stratum": "rejected_nongold", "path": (("a", "r", str(i)),)}
            for i in range(10)
        ] + [{"stratum": "retained_gold", "path": (("a", "g", "z"),)}]
        first = sample_question_paths(records, "q-1", 123, 2)
        second = sample_question_paths(list(reversed(records)), "q-1", 123, 2)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 3)
        probabilities = {row["stratum"]: row["within_question_probability"] for row in first}
        self.assertEqual(probabilities, {"rejected_nongold": 0.2, "retained_gold": 1.0})

    def test_duplicate_dfs_paths_are_counted_once(self):
        paths = [[("a", "r", "b")], [("a", "r", "b")], [("a", "s", "c")]]
        self.assertEqual(len(unique_sorted_paths(paths)), 2)

    def test_frozen_packet_cannot_be_silently_replaced(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "packet.csv"
            write_frozen(path, b"first")
            write_frozen(path, b"first")
            with self.assertRaises(RuntimeError):
                write_frozen(path, b"different")
            self.assertEqual(path.read_bytes(), b"first")

    def test_annotation_validation_requires_evidence_and_preserves_ids(self):
        row = {
            "item_id": "ANN-0001", "label": "supporting",
            "answer_or_contribution": "Team Lotus", "supporting_hops": "1,2",
            "reason": "Team membership identifies the team.",
        }
        self.assertEqual(validate_form([row], ["ANN-0001"]), (1, {"ANN-0001": "supporting"}))
        with self.assertRaises(ValueError):
            validate_form([{**row, "reason": ""}], ["ANN-0001"])
        with self.assertRaises(ValueError):
            validate_form([row], ["ANN-0002"])


if __name__ == "__main__":
    unittest.main()
