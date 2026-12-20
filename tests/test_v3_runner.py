"""Wiring tests for the v3 condition.

Covers the experiment-runner path without model weights: the runner must reach
``LazyGraphConstraint``, skip the DFS, and emit a record in the same shape as
the baseline's so ``compute_hits`` scores both conditions identically.
"""

import json
from types import SimpleNamespace

import experiment
import main
from utils import PATH_END, PATH_START


class StubBuilder:
    PATH_START_TOKEN = PATH_START
    PATH_END_TOKEN = PATH_END

    def process_input(self, data, return_tire=False):
        return f"Question: {data['question']}", [], None


class StubModel:
    """Decodes greedily through whatever constraint it is handed."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.seen_constraint = None

    def prepare_model_prompt(self, query):
        return query

    def generate_sentence(self, llm_input, trie, **kwargs):
        self.seen_constraint = trie
        end_id = self.tokenizer.convert_tokens_to_ids(PATH_END)
        ids = self.tokenizer(PATH_START, add_special_tokens=False).input_ids
        for _ in range(200):
            allowed = trie.get(ids)
            if not allowed:
                break
            ids.append(allowed[0])
            if ids[-1] == end_id:
                break
        return self.tokenizer.decode(ids) + " # Answer: stub"


def test_every_method_maps_to_registered_conditions():
    registered = {
        "GCR_Baseline", "DCA_v1_Static", "DCA_v2_Dynamic", "DCA_v2_NoGates",
        "DCA_v3_Lazy", "DCA_v3_NoGates",
        "DCA_v4_Chain", "DCA_v4_ChainNoGates", "E1_GoldRelevant", "E2_GoldTypes",
        "DCA_GlobalState_Conservative", "DCA_v2_Global", "DCA_v2_GlobalNoGates",
        "DCA_RangeOnly", "DCA_TypeOnly",
    }
    for method, conditions in main.CONDITIONS_BY_METHOD.items():
        assert set(conditions) <= registered, method


def test_conservative_method_keeps_global_state_controls_together():
    assert main.CONDITIONS_BY_METHOD["global-conservative"] == [
        "GCR_Baseline",
        "DCA_v3_NoGates",
        "DCA_GlobalState_Conservative",
    ]


def test_global_v2_method_uses_the_single_pass_chain_conditions():
    assert main.CONDITIONS_BY_METHOD["v2-global"] == [
        "GCR_Baseline",
        "DCA_v2_GlobalNoGates",
        "DCA_v2_Global",
    ]
    assert main.CONDITIONS_BY_METHOD["v2"] == ["DCA_v2_Global"]
    assert main.CONDITIONS_BY_METHOD["v2-legacy"] == ["DCA_v2_Dynamic"]


def test_global_v2_condition_is_routed_to_the_chain_runner(tokenizer, webqsp):
    question = webqsp[0]
    model = StubModel(tokenizer)
    prep = experiment.PrepCache.build(question, 2, enumerate_paths=False)

    result, trie_ok = experiment._run_global_chain(
        model, StubBuilder(), question, question["id"], "DCA_v2_Global", prep,
        index_len=2, max_new_tokens=256, beam_size=5,
    )

    from lazy_constraint import WellFormedChainConstraint

    assert trie_ok
    assert isinstance(model.seen_constraint, WellFormedChainConstraint)
    assert result["mode"] == "DCA_v2_Global"


def test_relation_schema_loader_accepts_training_schema_artifact(tmp_path):
    artifact = tmp_path / "schema.json"
    artifact.write_text(json.dumps({
        "provenance": {"split": "train"},
        "relations": {
            "custom.relation": {"domain": ["Topic"], "range": ["Person"]},
        },
    }))

    schema = main._load_relation_schema(artifact)

    assert schema == {
        "custom.relation": {
            "domain": frozenset({"Topic"}),
            "range": frozenset({"Person"}),
        }
    }


def test_preflight_normalizes_multiple_model_paths(tmp_path, monkeypatch):
    seen_paths = []
    monkeypatch.setattr(
        main,
        "_model_is_cached",
        lambda path: seen_paths.append(path) or True,
    )
    args = SimpleNamespace(
        model_path=["first/model", "second/model"],
        dtype="bf16",
        quant="none",
        allow_cpu=False,
        k=5,
    )

    assert main._preflight(
        args, tmp_path, "Test GPU", 24.0, (8, 0)
    ) == []
    assert seen_paths == ["first/model", "second/model"]


def test_dry_run_is_an_explicit_cpu_safe_runner_mode():
    args = main._build_parser().parse_args(["--dry-run"])

    assert args.dry_run is True


def test_run_v3_produces_a_baseline_shaped_record(tokenizer, webqsp):
    from lazy_constraint import LazyGraphConstraint

    question = webqsp[0]
    model = StubModel(tokenizer)
    prep = experiment.PrepCache.build(question, 2, enumerate_paths=False)
    assert prep.all_paths == [], "v3 must not pay for the DFS"

    result, trie_ok = experiment._run_v3(
        model, StubBuilder(), question, question["id"], "DCA_v3_Lazy", prep,
        index_len=2, max_new_tokens=256, beam_size=5,
    )

    assert trie_ok
    assert isinstance(model.seen_constraint, LazyGraphConstraint)
    assert result["mode"] == "DCA_v3_Lazy"
    assert result["prediction"].startswith(PATH_START)
    assert result["lazy_stats"]["frontier_builds"] > 0

    # Same keys the baseline emits, so compute_hits treats them alike.
    for key in ("id", "question", "prediction", "ground_truth", "mode"):
        assert key in result


def test_nogates_condition_disables_the_gates(tokenizer, webqsp):
    question = webqsp[0]
    model = StubModel(tokenizer)
    prep = experiment.PrepCache.build(question, 2, enumerate_paths=False)

    experiment._run_v3(
        model, StubBuilder(), question, question["id"], "DCA_v3_NoGates", prep,
        index_len=2, max_new_tokens=256, beam_size=5, gates_enabled=False,
    )
    assert model.seen_constraint.gates_enabled is False


def test_hits_evaluation_accepts_a_v3_record(tokenizer, webqsp):
    question = webqsp[0]
    model = StubModel(tokenizer)
    prep = experiment.PrepCache.build(question, 2, enumerate_paths=False)
    result, _ = experiment._run_v3(
        model, StubBuilder(), question, question["id"], "DCA_v3_Lazy", prep,
        index_len=2, max_new_tokens=256, beam_size=5,
    )
    assert experiment.compute_hits([result]) in (0, 1)
