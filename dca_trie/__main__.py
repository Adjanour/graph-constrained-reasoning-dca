"""Run a deterministic oracle example without model or dataset downloads."""

import argparse
import json
from pathlib import Path

from dca_trie import TypeOracle


def evaluate(record: dict) -> dict:
    """Evaluate outgoing one-hop candidates with independent range evidence."""
    if not isinstance(record, dict) or not isinstance(record.get("question"), str):
        raise ValueError("input must contain a question string")
    graph = record.get("graph")
    if not isinstance(graph, list) or any(
        not isinstance(edge, list) or len(edge) != 3
        or any(not isinstance(value, str) for value in edge)
        for edge in graph
    ):
        raise ValueError("graph must contain [head, relation, tail] string triples")
    topic = record.get("topic_entity")
    if not isinstance(topic, str):
        raise ValueError("topic_entity must be a string")
    schema = record.get("relation_schema", {})
    if not isinstance(schema, dict) or any(
        not isinstance(relation, str) or not isinstance(ranges, list)
        or any(not isinstance(value, str) for value in ranges)
        for relation, ranges in schema.items()
    ):
        raise ValueError("relation_schema must map relation names to lists of range types")
    oracle = TypeOracle.from_graph(
        graph,
        relation_schema={key: {"range": frozenset(value)} for key, value in schema.items()},
    )
    answer_types = oracle.infer_answer_types(record["question"])
    candidates = []
    for head, relation, tail in graph:
        if head != topic or relation in {
            "common.topic.notable_types", "freebase.type_hints.included_types"
        }:
            continue
        range_decision = oracle.range_decision(relation, tail)
        type_decision = oracle.type_decision(tail, answer_types, hop=1, max_hop=1)
        candidates.append({
            "triple": [head, relation, tail],
            "admit": range_decision.admit and type_decision.admit,
            "range_reason": range_decision.reason,
            "type_reason": type_decision.reason,
        })
    return {"question": record["question"], "candidates": candidates}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=Path(__file__).with_name("example.json"),
        help="JSON question, graph triples, topic_entity, and independent relation_schema",
    )
    args = parser.parse_args()
    try:
        result = evaluate(json.loads(args.input.read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
