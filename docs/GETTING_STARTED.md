# Getting started

This walkthrough runs a symbolic type checker on a small graph. It requires
basic Python knowledge. Read [Concepts](CONCEPTS.md) if graph terminology is new.

## 1. Open the project

Install [uv](https://docs.astral.sh/uv/getting-started/installation/).
Clone the repository and open its root directory:

```bash
git clone https://github.com/Adjanour/graph-constrained-reasoning-dca.git
cd graph-constrained-reasoning-dca
```

For a ZIP distribution, extract it and open the `dca-trie` directory instead.
The project root contains `README.md`, `pyproject.toml`, and `dca_trie/`.
Run the following commands from that directory.

## 2. Run the example

```bash
uv run --no-project --python 3.11 python -m dca_trie
```

`--no-project` avoids installing the model dependencies. uv may download
Python 3.11 if it is missing. With Python 3.11+ installed, the alternative
`python -m dca_trie` needs no uv installation.

No GPU, dataset, model weights, API keys, or cloud account are needed.
The command prints JSON with a `candidates` list:

| Candidate | `admit` | Reason |
| --- | --- | --- |
| Example Film → director → Alex | `true` | Alex is a person |
| Example Film → actor → Sam | `true` | Sam is also a person |
| Example Film → location → Example City | `false` | A location fails the question's person-type check |

The question asks who directed the film. The actor still passes because type
checks test compatibility, not relevance. A model or another selection method
must still choose among admitted candidates.

Each result includes `range_reason` and `type_reason`. `admit` is true only
when both checks allow the candidate. Missing evidence passes conservatively;
see [Limitations](LIMITATIONS.md).

## 3. Try your own input

Copy [example.json](../dca_trie/example.json) to `my_question.json`, edit it,
and run:

```bash
uv run --no-project --python 3.11 python -m dca_trie --input my_question.json
```

| Field | Format |
| --- | --- |
| `question` | Question text |
| `topic_entity` | Entity whose outgoing edges the example will check |
| `graph` | List of `[head, relation, tail]` string triples |
| `relation_schema` | Optional mapping from relation names to lists of allowed tail types |

Entity types are supplied as triples, for example
`["Alex", "common.topic.notable_types", "Person"]`.
Use the same entity names and type labels throughout. The example does not
resolve aliases, map arbitrary graph formats, or infer missing entity types.
Supplied relation ranges override built-in entries for the same relation;
other built-in entries remain available. Obtain range evidence from independent
metadata or training data, rather than the candidates being judged.

The example checks only outgoing one-hop candidates. For multi-hop paths and
language-model decoding, see [Code guide](CODE_GUIDE.md).

## 4. Call the checker from Python

Save this as `check_example.py` in the project root:

```python
from dca_trie import TypeOracle

oracle = TypeOracle.from_graph(
    [["Alex", "common.topic.notable_types", "Person"]],
    relation_schema={"example.director": {"range": frozenset({"Person"})}},
)
decision = oracle.range_decision("example.director", "Alex")
print(decision.admit, decision.reason)
```

Run `uv run --no-project --python 3.11 python check_example.py`.
Expected output: `True compatible_types`.
The JSON example accepts lists of types; the Python API uses sets such as
`frozenset({"Person"})` in each relation's `range` field.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| `uv: command not found` | Follow the uv installation link above and reopen the terminal |
| `No module named dca_trie` | Run from the project root, not from inside `docs/` or `dca_trie/` |
| Input file cannot be opened | Resolve `--input` relative to the current terminal directory |
| Invalid JSON or graph triples | Compare your input with `dca_trie/example.json` |
| No candidates | Check that `topic_entity` exactly matches an outgoing edge's head |
| Unexpected candidate passes | Read both reason fields; missing type/schema evidence is allowed |

Next: [Code guide](CODE_GUIDE.md) for extension points, or
[Testing](TESTING.md) for the development environment.
