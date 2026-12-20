# Code guide

Run [the example](GETTING_STARTED.md) first. This guide maps its behavior to
the code and identifies where to add a feature.

## File map

| File or directory | Responsibility |
| --- | --- |
| `dca_trie/__init__.py` | Public `TypeOracle` and `GateDecision` imports |
| `dca_trie/__main__.py` | Example input validation, one-hop checks, JSON output |
| `dca_trie/example.json` | Small input you can copy and edit |
| `approach3_symbolic/type_oracle.py` | Type extraction, question patterns, schema, admission checks |
| `experiments/type_oracle_full/gate_policy.py` | Experimental combinations of semantic checks |
| `src/trie.py` | Token-prefix trie implementations |
| `experiments/type_oracle_full/trie_utils.py` | Eager path/trie construction |
| `experiments/type_oracle_full/lazy_constraint.py` | Lazy path and explicit-chain constraints |
| `src/graph_constrained_decoding.py` | Adapts a constraint to token-generation callbacks |
| `experiments/type_oracle_full/main.py` | Research CLI and run configuration |
| `workflow/` | Data preparation and analysis scripts; read each script's inputs first |
| `tests/` | Examples, constraint behavior, and historical regression checks |

The `approach3_symbolic` name is retained because research scripts import it.
Use `dca_trie` in new application code. The example does not import the model
runner or load a model.

## Oracle methods

| Method | Input and result |
| --- | --- |
| `TypeOracle.from_graph(graph, relation_schema=...)` | Builds entity-type evidence and loads range rules |
| `infer_answer_types(question)` | Returns a set of expected types inferred from question patterns |
| `range_decision(relation, tail)` | Returns admission, evidence source, types, and a reason |
| `type_decision(entity, answer_types, hop, max_hop)` | Returns the terminal-type decision; intermediate hops pass |
| `range_gate(...)` / `type_gate(...)` | Boolean forms of those checks |
| `is_admissible(relation, tail, answer_types, hop, max_hop)` | Combines both checks |

Inspect `GateDecision.admit`, `.active`, `.source`, `.reason`,
`.expected_types`, and `.entity_types` when diagnosing a result.
A decision may admit a candidate with `active=False` because evidence was
missing. Do not count that as a successful type match.

For a path that may end before the hop limit, check terminal compatibility
at its actual endpoint. Passing the current hop as both `hop` and `max_hop`
requests a terminal decision; otherwise `hop < max_hop` passes as intermediate.
Keep stopping policy consistent when comparing implementations.

## Choose an extension

To support a different graph source, start by converting its records into
triples and supplying consistent entity/type labels. The built-in schema is
Freebase-oriented; a new graph may need its own relation ranges.

To add an admission rule, begin in `type_oracle.py` or the experimental
`gate_policy.py`. Add tests for a compatible case, an incompatible case, and
missing evidence. Keep schema-building data separate from evaluation candidates.

To change path construction, inspect `LazyGraphConstraint` and the eager
builders. Their interface returns allowed next-token IDs for a prefix. Compare
accepted sequences, termination, and token masks before comparing runtime.
Check the empty-prefix and dead-end behavior described in
[Limitations](LIMITATIONS.md).

To run full model experiments, follow the
[experiment guide](../experiments/type_oracle_full/README.md).

## Names used by the experiment CLI

| CLI name | Meaning |
| --- | --- |
| `baseline` | Eager unfiltered linear paths |
| `v1` | Eager static filtering |
| `v3` / `v3-nogates` | Lazy linear paths with / without semantic checks |
| `v2` / `v2-nogates` | Global chain conditions |
| `v2-global` | Baseline and both global chain conditions |
| `v2-legacy` / `v2-legacy-nogates` | Restart-per-hop historical conditions |
| `v4` / `v4-nogates` | Explicit triple-chain conditions |

Keep these identifiers unchanged in saved result files so comparisons remain
traceable. Use descriptive names in new documentation. Run `main.py --help`
for the complete CLI rather than assuming a higher version number is preferred.
