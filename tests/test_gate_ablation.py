"""Tests for the constraint-component ablation (range / type / both / none).

The deployed policy is ``both``.  The journal ablation needs each gate on its
own, so ``gate_policy`` makes the choice explicit.  These tests pin the
semantics, the legacy-boolean bridge, and the runner wiring — all without
model weights.
"""

import experiment
import gate_policy
import main
from gate_policy import GateMode, coerce_gate_mode, path_admitted


class FakeOracle:
    """Stands in for ``TypeOracle``: named edges/tails fail their gate."""

    def __init__(self, bad_relations=(), bad_tails=()):
        self.bad_relations = set(bad_relations)
        self.bad_tails = set(bad_tails)

    def range_gate(self, relation, tail):
        return relation not in self.bad_relations

    def type_gate(self, tail, answer_types, hop, max_hops):
        return tail not in self.bad_tails


PATHS = [
    [("h", "r_ok", "t_ok")],
    [("h", "r_bad", "t_ok")],
    [("h", "r_ok", "t_bad")],
    [("h", "r_bad", "t_bad")],
]


def _admitted(mode):
    oracle = FakeOracle(bad_relations={"r_bad"}, bad_tails={"t_bad"})
    return [p for p in PATHS if path_admitted(mode, oracle, p, frozenset({"t_ok"}))]


def test_each_gate_mode_admits_exactly_its_own_constraint():
    assert len(_admitted(GateMode.NONE)) == 4
    # range gate drops the two r_bad paths
    assert _admitted(GateMode.RANGE) == [PATHS[0], PATHS[2]]
    # type gate drops the two t_bad paths
    assert _admitted(GateMode.TYPE) == [PATHS[0], PATHS[1]]
    # both leaves only the path that passes each
    assert _admitted(GateMode.BOTH) == [PATHS[0]]


def test_empty_path_is_admitted_by_every_mode():
    oracle = FakeOracle(bad_relations={"r_bad"}, bad_tails={"t_bad"})
    for mode in GateMode:
        assert path_admitted(mode, oracle, [], frozenset())


def test_legacy_boolean_bridge_preserves_deployed_behaviour():
    assert coerce_gate_mode(True) is GateMode.BOTH
    assert coerce_gate_mode(False) is GateMode.NONE
    assert coerce_gate_mode(None) is GateMode.BOTH
    assert coerce_gate_mode("RANGE ") is GateMode.RANGE
    assert coerce_gate_mode(GateMode.TYPE) is GateMode.TYPE


def test_ablation_conditions_are_registered_and_routed():
    for cond, mode in experiment.GATE_ABLATION_CONDITIONS.items():
        assert cond in main.CONDITIONS_BY_METHOD["gate-ablation"]
    assert experiment.GATE_ABLATION_CONDITIONS["DCA_RangeOnly"] is GateMode.RANGE
    assert experiment.GATE_ABLATION_CONDITIONS["DCA_TypeOnly"] is GateMode.TYPE
    assert experiment.GATE_ABLATION_CONDITIONS["DCA_v1_Static"] is GateMode.BOTH

    for method in ("gate-ablation", "journal-webqsp"):
        conditions = main.CONDITIONS_BY_METHOD[method]
        assert conditions, method
        assert len(conditions) == len(set(conditions)), method


def test_journal_webqsp_lists_the_full_utility_table():
    assert main.CONDITIONS_BY_METHOD["journal-webqsp"] == [
        "GCR_Baseline", "DCA_RangeOnly", "DCA_TypeOnly", "DCA_v1_Static",
        "E2_GoldTypes", "E1_GoldRelevant", "DCA_v3_Lazy", "DCA_v3_NoGates",
    ]


def test_filtered_paths_are_monotone_in_the_gates(tokenizer, webqsp):
    """Adding a gate can only remove paths: none >= single >= both."""
    question = webqsp[0]
    prep = experiment.PrepCache.build(question, 2, enumerate_paths=True)
    answer_types = prep.oracle.infer_answer_types(question["question"])

    counts = {
        mode: len(prep._filtered_paths(answer_types, mode))
        for mode in GateMode
    }

    assert counts[GateMode.NONE] >= counts[GateMode.RANGE] >= counts[GateMode.BOTH]
    assert counts[GateMode.NONE] >= counts[GateMode.TYPE] >= counts[GateMode.BOTH]


def test_static_default_matches_the_deployed_both_policy():
    """``get_filtered_token_ids`` without a mode must equal explicit ``BOTH``."""
    import inspect

    sig = inspect.signature(experiment.PrepCache.get_filtered_token_ids)
    assert sig.parameters["gate_mode"].default is GateMode.BOTH
    assert gate_policy.coerce_gate_mode(sig.parameters["gate_mode"].default) is GateMode.BOTH


def test_ablation_runner_executes_through_real_prep(tokenizer, webqsp):
    """Exercise the runner the paid batch uses, with the stub decoder.

    This is the end-to-end wiring: real PrepCache, real TypeOracle, real trie
    build, stubbed generation.  At least one condition must produce a scorable
    record, and every record must be labelled with its gate mode.
    """
    import test_v3_runner as helpers

    model = helpers.StubModel(tokenizer)
    builder = helpers.StubBuilder()
    cases = [
        ("DCA_RangeOnly", GateMode.RANGE),
        ("DCA_TypeOnly", GateMode.TYPE),
        ("DCA_v1_Static", GateMode.BOTH),
    ]

    scored = 0
    for question in webqsp:
        prep = experiment.PrepCache.build(question, 2, enumerate_paths=True)
        for cond, mode in cases:
            result, trie_ok = experiment._run_static_gated(
                model, builder, question, question["id"], cond, prep, gate_mode=mode,
            )
            if not trie_ok:
                continue
            scored += 1
            assert result["mode"] == cond
            assert result["gate_mode"] == mode.value
            assert result["n_paths_filtered"] <= result["n_paths_all"]

    assert scored > 0, "no ablation condition produced a scorable record"
