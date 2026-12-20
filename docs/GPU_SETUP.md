# GPU research environment

The CPU example in [Getting started](GETTING_STARTED.md) is the installation
smoke test. It requires no GPU or provider account. This guide applies only
when running full model experiments on separately provisioned hardware.

## Plan the run

Choose a dataset revision, development IDs, model revision, methods, output
directory, and runtime/cost ceiling before provisioning. The runner estimates
cost; it does not replace a provider spending limit. Use your own account and
credentials. No credentials or personal account settings are distributed here.

The runner currently checks for at least 17 GB VRAM and recommends 22 GB.
Model downloads require about 20 GB plus output space. These are preflight
thresholds, not a guarantee that every beam configuration will fit.

## Prepare the environment

For CPU/CUDA package selection, consult the official
[uv with PyTorch guide](https://docs.astral.sh/uv/guides/integration/pytorch/).

Use Python 3.11+ and uv. Read `scripts/setup-env.sh` and
`scripts/install_flash_attn.sh` before running them; they are advanced host
setup helpers, not part of the CPU walkthrough. FlashAttention is optional;
the runner also supports `--attn-impl sdpa`.

The project configuration selects **CPU Torch for local development**.
Do not run an ordinary `uv sync` on a prepared GPU environment and assume
it preserves the CUDA installation. Install a Torch build matching the
host's driver using the provider's documented environment, then verify:

```bash
./.venv/bin/python -c 'import torch; print(torch.__version__); print(torch.cuda.is_available())'
./.venv/bin/python experiments/type_oracle_full/main.py --help
```

These commands inspect the environment; they do not launch remote compute.
Some models require a license acceptance or your own Hugging Face access.
Keep any token outside the repository, in the provider's secret manager or
your environment. Never paste tokens into notebooks, shell history, or issues.

## Start with a bounded development run

After verifying data/model access and your budget, use the runner directly
in the prepared environment. For example, the following command performs
inference on one validation question; it is **not** a setup check:

```bash
./.venv/bin/python experiments/type_oracle_full/main.py \
  --method baseline --datasets RoG-webqsp --split validation \
  --max-samples 1 --attn-impl sdpa --run-name development-check \
  --max-runtime-hours 0.1
```

Confirm the selected dataset actually provides that split. A runtime check
between conditions does not forcibly interrupt a long-running condition.
Set a separate provider timeout and terminate the instance after collecting
results. Never run the full test split just to check installation.

## Preserve and recover results

Use a new descriptive run name when scientific configuration changes.
Retain config, predictions, status, summary, logs, and failures together.
Read [the runner guide](../experiments/type_oracle_full/README.md) before
resuming. Download artifacts before releasing ephemeral storage, then verify
that provider instances and attached paid resources are stopped or released.
