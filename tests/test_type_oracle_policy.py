"""Behavioral contract for independently sourced TypeOracle evidence."""

from approach3_symbolic.type_oracle import TypeOracle
from experiment import aggregate_gate_audits


def test_candidate_edge_cannot_validate_its_own_curated_range_contradiction():
    graph = [
        ["A Film", "film.film.directed_by", "Paris"],
        ["Paris", "common.topic.notable_types", "City/Town/Village"],
    ]

    oracle = TypeOracle.from_graph(graph)

    assert oracle.range_gate("film.film.directed_by", "Paris") is False


def test_external_schema_is_independent_of_candidate_edges():
    graph = [
        ["Topic", "custom.relation", "Paris"],
        ["Paris", "common.topic.notable_types", "City/Town/Village"],
    ]
    schema = {
        "custom.relation": {
            "domain": frozenset(),
            "range": frozenset({"Person"}),
        }
    }

    oracle = TypeOracle.from_graph(graph, relation_schema=schema)

    assert oracle.range_gate("custom.relation", "Paris") is False


def test_missing_independent_schema_or_entity_types_admits_conservatively():
    graph = [
        ["Topic", "unknown.relation", "Typed Tail"],
        ["Typed Tail", "common.topic.notable_types", "Person"],
        ["Topic", "film.film.directed_by", "Untyped Tail"],
    ]
    oracle = TypeOracle.from_graph(graph)

    assert oracle.range_gate("unknown.relation", "Typed Tail") is True
    assert oracle.range_gate("film.film.directed_by", "Untyped Tail") is True


def test_range_decision_exposes_evidence_source_and_reason():
    graph = [
        ["A Film", "film.film.directed_by", "Paris"],
        ["Paris", "common.topic.notable_types", "City/Town/Village"],
    ]
    curated = TypeOracle.from_graph(graph).range_decision(
        "film.film.directed_by", "Paris"
    )
    unknown = TypeOracle.from_graph(graph).range_decision(
        "unknown.relation", "Paris"
    )
    external = TypeOracle.from_graph(
        graph,
        relation_schema={
            "custom.relation": {
                "domain": frozenset(),
                "range": frozenset({"Person"}),
            }
        },
    ).range_decision("custom.relation", "Paris")

    assert (curated.admit, curated.active, curated.source, curated.reason) == (
        False, True, "curated", "incompatible_types"
    )
    assert (unknown.admit, unknown.active, unknown.source, unknown.reason) == (
        True, False, "none", "missing_relation_schema"
    )
    assert (external.admit, external.active, external.source, external.reason) == (
        False, True, "external", "incompatible_types"
    )


def test_conservative_policy_keeps_regex_type_mismatches_as_soft_evidence():
    graph = [
        ["Topic", "custom.relation", "Paris"],
        ["Paris", "common.topic.notable_types", "City/Town/Village"],
    ]
    expected = frozenset({"Person"})

    hard = TypeOracle.from_graph(graph, hard_type_gate=True)
    conservative = TypeOracle.from_graph(graph, hard_type_gate=False)

    assert hard.type_gate("Paris", expected, hop=1, max_hop=1) is False
    assert conservative.type_gate("Paris", expected, hop=1, max_hop=1) is True
    decision = conservative.type_decision("Paris", expected, hop=1, max_hop=1)
    assert (decision.admit, decision.active, decision.source, decision.reason) == (
        True, True, "question_type", "incompatible_types_soft"
    )


def test_path_audit_reports_gate_specific_gold_false_negatives():
    graph = [
        ["Topic", "custom.relation", "Gold Person"],
        ["Topic", "custom.relation", "Gold Place"],
        ["Topic", "custom.relation", "Unknown"],
        ["Gold Person", "common.topic.notable_types", "Person"],
        ["Gold Place", "common.topic.notable_types", "City/Town/Village"],
    ]
    paths = [
        [["Topic", "custom.relation", "Gold Person"]],
        [["Topic", "custom.relation", "Gold Place"]],
        [["Topic", "custom.relation", "Unknown"]],
    ]
    schema = {
        "custom.relation": {
            "domain": frozenset(),
            "range": frozenset({"Person"}),
        }
    }
    oracle = TypeOracle.from_graph(graph, relation_schema=schema)

    audit = oracle.audit_paths(
        paths,
        gold_entities={"Gold Person", "Gold Place"},
        answer_types=frozenset({"Person"}),
    )

    assert audit["n_paths"] == 3
    assert audit["n_gold_paths"] == 2
    assert audit["combined"]["blocked_paths"] == 1
    assert audit["combined"]["blocked_gold_paths"] == 1
    assert audit["combined"]["gold_fnr"] == 0.5
    assert audit["range"]["blocked_gold_paths"] == 1
    assert audit["type"]["blocked_gold_paths"] == 1
    assert audit["range_by_source"]["external"]["blocked_gold_paths"] == 1


def test_aggregate_gate_audits_uses_one_gold_denominator():
    summary = aggregate_gate_audits([
        {
            "n_paths": 3,
            "n_gold_paths": 2,
            "range": {"blocked_paths": 1, "blocked_gold_paths": 1},
            "type": {"blocked_paths": 0, "blocked_gold_paths": 0},
            "combined": {"blocked_paths": 1, "blocked_gold_paths": 1},
            "range_by_source": {"curated": {"blocked_paths": 1, "blocked_gold_paths": 1}},
            "soft_type_mismatch_paths": 2,
            "soft_type_mismatch_gold_paths": 1,
        },
        {
            "n_paths": 2,
            "n_gold_paths": 3,
            "range": {"blocked_paths": 2, "blocked_gold_paths": 1},
            "type": {"blocked_paths": 1, "blocked_gold_paths": 1},
            "combined": {"blocked_paths": 2, "blocked_gold_paths": 2},
            "range_by_source": {"external": {"blocked_paths": 2, "blocked_gold_paths": 1}},
            "soft_type_mismatch_paths": 0,
            "soft_type_mismatch_gold_paths": 0,
        },
    ])

    assert summary["n_paths"] == 5
    assert summary["n_gold_paths"] == 5
    assert summary["range"]["gold_fnr"] == 0.4
    assert summary["type"]["gold_fnr"] == 0.2
    assert summary["combined"]["gold_fnr"] == 0.6
    assert summary["range_by_source"]["curated"]["gold_fnr"] == 0.2
    assert summary["soft_type_mismatch_gold_paths"] == 1


def test_training_schema_requires_support_from_independent_graphs():
    train_graphs = [
        [
            ["Topic 1", "custom.relation", "Person 1"],
            ["Person 1", "common.topic.notable_types", "Person"],
        ],
        [
            ["Topic 2", "custom.relation", "Person 2"],
            ["Person 2", "common.topic.notable_types", "Person"],
        ],
        [
            ["Topic 3", "custom.relation", "Place 1"],
            ["Place 1", "common.topic.notable_types", "City/Town/Village"],
        ],
    ]

    schema = TypeOracle.learn_relation_schema(train_graphs, min_support=2)

    assert schema["custom.relation"]["range"] == frozenset({"Person"})
