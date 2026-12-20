# Concepts

## Graphs and paths

A **knowledge graph** stores entities connected by named relations.
A triple is `[head, relation, tail]`, such as `["Film", "director", "Alex"]`.
A **path** follows connected triples. One edge is one **hop**; a two-hop path
passes through two edges. A **question subgraph** is the smaller graph supplied
for one question.

An **entity type** labels an entity, for example `Person` or `Location`.
A relation's **range** describes permitted tail types. If `director` expects a
person, an edge ending at a known location can fail the range check.
A **schema** is the collection of these relation/type rules.

## TypeOracle

An **oracle** here is a function that checks whether a candidate is allowed.
It is not a language model and does not provide the correct answer.

`TypeOracle` applies two checks:

- **Range check:** does the tail entity's recorded type match the relation's range?
- **Terminal type check:** when a path is considered as a completed answer,
  does its final entity match the type inferred from the question?

The terminal check uses question patterns, such as interpreting “who” as a
person question. Missing schema or type evidence passes. A pass therefore
means “not rejected by these checks,” not “proved correct.”

A director and an actor can both be people. Type compatibility alone cannot
choose which relation answers “Who directed this film?”

## Tries and constrained decoding

A language model generates **tokens**, which may represent words or word
fragments. **Decoding** selects successive tokens. **Constrained decoding**
limits the next token choices according to a rule.

A **trie** is a prefix tree: sequences sharing a beginning share tree nodes.
This project represents graph paths as token sequences and uses a constraint's
`get(prefix_token_ids)` method to ask which token IDs may follow a prefix.

- **Eager construction** prepares candidate paths and the trie before generation.
- **Lazy construction** prepares continuations when generation reaches a prefix.

These describe when the constraint is built. Semantic checks separately decide
which candidates are admitted. Changing both at once makes their effects
harder to distinguish.

A **linear path** continues from its last entity. An **explicit triple chain**
can return to an entity introduced earlier. These are different output formats
and should be evaluated separately.

The CPU walkthrough exercises the oracle only. Model decoding additionally
needs a tokenizer, checkpoint, dataset, and suitable runtime environment.
See [Code guide](CODE_GUIDE.md) for the implementation and
[External resources](RESOURCES.md) for background.
