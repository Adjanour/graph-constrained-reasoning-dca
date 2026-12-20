# DCA-Trie

DCA-Trie provides graph constraints and symbolic type checks for language-model
reasoning over knowledge graphs. It extends
[Graph-constrained Reasoning (GCR)](https://arxiv.org/abs/2410.13080).

A knowledge graph stores facts as triples such as
`["Example Film", "example.director", "Alex"]`.
The code can check candidate graph edges and restrict which tokens a language
model may generate. Type checks can remove incompatible candidates, but do
not determine whether a candidate answers the question.

## Run the example

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```bash
git clone https://github.com/Adjanour/graph-constrained-reasoning-dca.git
cd graph-constrained-reasoning-dca
uv run --no-project --python 3.11 python -m dca_trie
```

If you received a ZIP, extract it, open a terminal in the extracted `dca-trie`
folder, and run only the last command. With Python 3.11+ already installed,
`python -m dca_trie` also works.

The example uses Python's standard library. It needs no model, dataset, API
key, GPU, or cloud account. uv may download Python if needed.
The three admission decisions should be `true`, `true`, `false`.

## Where to go next

| Task | Guide |
| --- | --- |
| Run the example and supply your own graph | [Getting started](docs/GETTING_STARTED.md) |
| Understand graphs, tries, and type checks | [Concepts](docs/CONCEPTS.md) |
| Find the right function to extend | [Code guide](docs/CODE_GUIDE.md) |
| Install development dependencies and run tests | [Testing](docs/TESTING.md) |
| Understand current behavior and limitations | [Limitations](docs/LIMITATIONS.md) |
| Run model experiments | [Experiment guide](experiments/type_oracle_full/README.md) |
| Read background material | [External resources](docs/RESOURCES.md) |

Use `from dca_trie import TypeOracle` for the symbolic checks.
The CPU example evaluates one-hop candidates; it does not run an LLM or
construct a decoding trie. Those components have a separate setup.

See [CONTRIBUTING.md](CONTRIBUTING.md), [LICENSE](LICENSE), and
[ATTRIBUTIONS.md](ATTRIBUTIONS.md) before reusing or extending the code.
