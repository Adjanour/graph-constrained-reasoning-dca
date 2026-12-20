"""Regression checks for the predeclared CPU-only repair hypotheses."""

import unittest

from workflow.typeoracle_dev_repair import (
    ROOT,
    historical_module,
    narrow_answer_types,
    target_first_answer_types,
    terminal_type_ok,
)


class RepairPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if (ROOT / "BUNDLE_MANIFEST.json").is_file() and not (ROOT / ".git").exists():
            raise unittest.SkipTest("historical comparison requires the full Git checkout")
        cls.module, _ = historical_module("approach3_symbolic/type_oracle.py")
        cls.oracle = cls.module.TypeOracle.from_graph(
            [["Lyndon B. Johnson", "common.topic.notable_types", "US President"]]
        )

    def test_profession_suffix_in_place_name_no_longer_triggers(self):
        question = "what county is greeley colorado in"
        self.assertIn("Profession", self.oracle.infer_answer_types(question))
        self.assertNotIn("Profession", narrow_answer_types(self.oracle, question, self.module))

    def test_explicit_occupation_cue_still_triggers(self):
        types = narrow_answer_types(self.oracle, "what is her occupation", self.module)
        self.assertIn("Profession", types)

    def test_target_first_ignores_topic_word(self):
        types = target_first_answer_types(self.oracle, "which countries speak German", self.module)
        self.assertIn("Country", types)
        self.assertNotIn("Human Language", types)

    def test_unrecognized_target_abstains(self):
        self.assertFalse(target_first_answer_types(self.oracle, "what is there to do in Vienna", self.module))

    def test_parent_bridge_accepts_president_under_person(self):
        path = [("Kennedy", "government.us_president.vice_president", "Lyndon B. Johnson")]
        expected = frozenset({"Person"})
        self.assertFalse(terminal_type_ok(self.oracle, path, expected))
        self.assertTrue(terminal_type_ok(self.oracle, path, expected, bridge=True))


if __name__ == "__main__":
    unittest.main()
