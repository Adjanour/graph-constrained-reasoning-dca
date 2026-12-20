# Development setup and tests

The [CPU example](GETTING_STARTED.md) requires no project dependencies.
Use this page when modifying the code or running the research tests.
Commands assume a terminal in the project root and uv installed.

## Install development dependencies

```bash
uv sync --locked --extra dev
```

This installs the pinned research environment, including a large CPU Torch
build. Internet access and sufficient disk space are needed on first setup.
Do not use this command to prepare a CUDA environment; see
[GPU setup](GPU_SETUP.md).

## Start with the self-contained tests

```bash
uv run --no-sync python -m pytest tests/test_public_example.py tests/test_sharing.py -q
```

These check example behavior, invalid inputs, execution without site packages,
and privacy reporting. They do not need model weights or dataset caches.

## Run the full offline suite

```bash
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 uv run --no-sync python -m pytest -q -rs
```

The environment-variable syntax above is for bash/zsh. In PowerShell, set
`$env:HF_HUB_OFFLINE="1"` and `$env:HF_DATASETS_OFFLINE="1"`, then run
`uv run --no-sync python -m pytest -q -rs`.

`-rs` prints skipped-test reasons. Tests using a tokenizer or dataset can skip
if its files are not cached. Historical comparisons require old Git commits
and skip in the source-only ZIP. A skip is an unmet test requirement, not a
passed check. Offline mode prevents these tests from fetching missing artifacts.

## Check source hygiene

```bash
uv run --no-project --python 3.11 python scripts/check_shareable.py
```

The scanner reports matching locations without echoing secrets. It does not
audit Git history or binary attachments. See [Sharing](SHARING.md) for its scope.
For writing tests and selecting individual cases, use the
[pytest invocation guide](https://docs.pytest.org/en/stable/how-to/usage.html).
