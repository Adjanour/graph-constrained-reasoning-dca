# Behavior and limitations

Read this before relying on the checker or comparing model experiments.

## Symbolic checks

- Missing entity types, missing relation ranges, and unrecognized question types
  pass conservatively. Admission does not mean the fact was verified.
- Question-type inference uses patterns. Ambiguous wording or entity names can
  produce an incorrect type signal and remove a valid answer.
- A training-derived range describes observed types, not every logically valid
  type. Keep its data source and coverage visible.
- Type-compatible paths can be irrelevant to the question. The example admits
  both a director and an actor for this reason.
- Labels must match the supplied schema. The example does not resolve aliases,
  convert arbitrary ontologies, or supply missing graph evidence.

## Decoding experiments

The shared `GraphConstrainedDecoding.allowed_tokens_fn` currently returns the
full vocabulary if a constrained lookup is empty. This fallback means that
integration must not be described as strictly constrained for every prefix.
Handle and test empty lookups explicitly before relying on strict rejection.

The explicit-chain implementation also has a dead-end closure policy. Review
its stopping behavior before comparing it with a linear-path constraint.
Changing graph direction, cycle handling, tokenization, stopping, or the output
format changes what sequences may be generated.

Eager/lazy construction and semantic filtering are separate comparisons.
A smaller trie does not by itself establish lower end-to-end latency, and a
passing test suite does not establish higher answer accuracy.

## Reproduction requirements

The CPU example includes all required input. Full model experiments additionally
need compatible model/tokenizer files, dataset revisions, schema artifacts, and
hardware. Saved predictions and data caches are not distributed in the source
bundle. Some tests skip when those artifacts or Git history are unavailable.
See [Testing](TESTING.md) for how to inspect skips.

When reporting a result, record question IDs, input revisions, settings,
failures, and the source commit. Distinguish answer-only rank-one accuracy from
answer coverage across multiple generated candidates.
