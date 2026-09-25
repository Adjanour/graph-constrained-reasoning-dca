import json
from types import SimpleNamespace

import experiment


class Tokenizer:
    eos_token_id = 0

    def __call__(self, texts, **kwargs):
        return SimpleNamespace(input_ids=[[ord(c) for c in text] for text in texts])


def prep(graph):
    return experiment.PrepCache.build({
        "id": "q1", "question": "Which person?", "q_entity": ["Start"],
        "a_entity": ["Gold"], "answer": ["Gold"], "graph": graph,
    }, 1)


def test_missing_gold_types_uses_baseline_tokens_and_runs_decoder(monkeypatch):
    cache = prep([["Start", "r", "Gold"], ["Start", "r", "Other"]])
    tokenizer = Tokenizer()
    tokens, paths = cache.get_gold_type_token_ids(tokenizer)
    assert tokens == cache.get_all_token_ids(tokenizer)
    assert tokens and paths == cache.all_paths
    assert all(row[-1] == tokenizer.eos_token_id for row in tokens)

    sentinel = object()
    monkeypatch.setattr(experiment, "build_trie_from_token_ids", lambda *_: sentinel)
    calls = []

    def decode(model, builder, data, trie):
        calls.append(trie)
        return ["# Answer: Gold"], []

    monkeypatch.setattr(experiment, "run_constrained_decoding", decode)
    result, ok = experiment._run_gold_types(
        SimpleNamespace(tokenizer=tokenizer), None, cache.data, "q1", "E2_GoldTypes", cache,
    )
    assert ok and calls == [sentinel]
    assert result["prediction"] == ["# Answer: Gold"]
    assert result["n_paths_all"] == result["n_paths_filtered"] == 2


def test_known_gold_types_filter_incompatible_but_keep_unknown_entities():
    cache = prep([
        ["Start", "r", "Gold"], ["Start", "r", "Other"], ["Start", "r", "Unknown"],
        ["Gold", "common.topic.notable_types", "Person"],
        ["Other", "common.topic.notable_types", "Place"],
    ])
    tokens, paths = cache.get_gold_type_token_ids(Tokenizer())
    assert {path[-1][2] for path in paths} == {"Gold", "Unknown"}
    assert len(tokens) == 2


def test_missing_gold_types_with_no_paths_is_still_empty():
    assert prep([]).get_gold_type_token_ids(Tokenizer()) == ([], [])


def test_resumed_run_reports_new_metrics_without_changing_legacy_score(tmp_path):
    records = [
        {"id": "q1", "prediction": ["# Answer: London", "# Answer: Paris"],
         "ground_truth": ["Paris"]},
        {"id": "q2", "prediction": "# Reasoning Path: Paris -> r -> London\n# Answer: London",
         "ground_truth": ["Paris"]},
        {"id": "q3", "prediction": "", "ground_truth": ["Paris"]},
    ]
    path = tmp_path / "predictions_GCR_Baseline.jsonl"
    original = "".join(json.dumps(row) + "\n" for row in records)
    path.write_text(original)
    metrics = experiment.run_condition(
        model=None, input_builder=None, dataset=records, cond_name="GCR_Baseline",
        ds_dir=tmp_path, force_rerun=False, index_len=2, max_new_tokens=256,
        sample_timeout_s=1,
    )
    assert path.read_text() == original
    assert metrics["n"] == 3
    assert metrics["rank1_answer_hit_pct"] == 0.0
    assert metrics["beam_answer_hit_pct"] == 33.3
    assert metrics["legacy_raw_hit_pct"] == metrics["hit_at_1"] == 66.7
    assert metrics["legacy_raw_hits"] == metrics["hits"] == 2
    assert metrics["evaluation_version"] == 2


def test_global_conservative_summary_aggregates_runtime_gate_diagnostics(tmp_path):
    record = {
        "id": "q1",
        "prediction": "# Answer: Paris",
        "ground_truth": ["Paris"],
        "lazy_stats": {
            "candidates_materialised": 7,
            "frontier_builds": 2,
            "gate_diagnostics": {
                "range_evaluated": 4,
                "range_blocked": 1,
                "type_evaluated": 2,
                "type_blocked": 0,
                "type_soft_mismatches": 2,
            },
        },
    }
    path = tmp_path / "predictions_DCA_GlobalState_Conservative.jsonl"
    path.write_text(json.dumps(record) + "\n")

    metrics = experiment.run_condition(
        model=None,
        input_builder=None,
        dataset=[record],
        cond_name="DCA_GlobalState_Conservative",
        ds_dir=tmp_path,
        force_rerun=False,
        index_len=2,
        max_new_tokens=256,
        sample_timeout_s=1,
    )

    assert metrics["avg_candidates_materialised"] == 7.0
    assert metrics["gate_diagnostics"] == record["lazy_stats"]["gate_diagnostics"]
