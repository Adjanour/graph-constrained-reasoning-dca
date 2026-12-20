# Decoding research experiments

Start with [the CPU walkthrough](../../docs/GETTING_STARTED.md). This directory
contains advanced model experiments, not the installation smoke test. Preserve
the historical module and condition names when comparing saved results.

## Methods

| CLI method | Meaning |
| --- | --- |
| `baseline` | Eager unfiltered linear paths |
| `v1` | Static filtering before eager trie construction |
| `v3` / `v3-nogates` | Lazy linear paths, with / without semantic gates |
| `v2` / `v2-nogates` | Global chain experiment, with / without gates |
| `v2-global` | Baseline plus the two global chain conditions |
| `v2-legacy` / `v2-legacy-nogates` | Historical restart-per-hop variants |
| `v4` / `v4-nogates` | Explicit triple-chain variants |
| `lazy-ablation` | Baseline, static filtering, lazy gated and lazy ungated |

`main.py --help` lists all methods and flags. Chain and linear-path methods
have different output languages. An accuracy difference between them does
not isolate the effect of lazy construction or semantic pruning.

## Before inference

Read [current limitations](../../docs/LIMITATIONS.md),
[the code guide](../../docs/CODE_GUIDE.md), and
[GPU environment setup](../../docs/GPU_SETUP.md). Model/data downloads,
large GPU allocations, and optional authentication are separate from the
CPU example. The default local uv environment uses CPU Torch.

To inspect options without launching cloud compute:

```bash
uv run --no-sync python experiments/type_oracle_full/main.py --help
```

With required data and tokenizer cached, a bounded dry run is available:

```bash
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 uv run --no-sync python \
  experiments/type_oracle_full/main.py --dry-run --method v2-global \
  --datasets RoG-webqsp --split validation --max-samples 1
```

A dry run builds the first sets of possible continuations. It is not a full traversal, beam-search
correctness proof, or answer-quality measurement. Without cached artifacts it
fails; the self-contained TypeOracle example needs none of those artifacts.

## Model experiments

Use the prepared GPU environment's interpreter to avoid replacing its CUDA
Torch with the project's local CPU build. Start on bounded development IDs
and freeze settings before using the test split. Supply training-derived
schema through `--relation-schema`; do not derive judging evidence from the
candidate itself or use reference answers to filter candidates in a deployed system.

The CLI exposes `--max-samples`, `--sample-timeout`, `--max-runtime-hours`,
`--cost-per-hour`, and `--run-name`. Runtime/cost estimates are not hard
provider spending limits. No cloud launch is needed for tests.

## Outputs and resumption

Keep each run's `config.json`, `summary.json`, `status.json`, `run.log`, and
dataset prediction JSONL files together. Record the commit and dirty state,
model/tokenizer/data revisions, schema identity, question IDs, generation
settings, and hardware. Keep failed and empty outcomes in the denominator.

Use a fresh run name when scientific configuration changes. Read the CLI's
resume/locking behavior before reusing a directory. `--force-rerun` can break
locks and must not be used casually. Saved result directories are ignored;
a fresh clone does not contain every historical experiment artifact.

## Offline checks

```bash
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 uv run --no-sync python -m pytest -q
```

Some tests skip if tokenizers or datasets are not cached. The public example
tests run without those artifacts. A passing suite does not establish an
accuracy improvement, language equivalence beyond tested fixtures, or a
measured performance gain.
