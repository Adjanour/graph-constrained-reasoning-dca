# Contributing

Start with [Getting started](docs/GETTING_STARTED.md) and
[Code guide](docs/CODE_GUIDE.md). Use a branch and pull request for changes.

1. Identify the behavior to change and the module responsible for it.
2. Add or update a small example covering the change. For an admission rule,
   test compatible, incompatible, and missing-evidence cases.
3. Run the relevant tests using [Testing](docs/TESTING.md).
4. Describe the change, its expected effect, and verification commands in the PR.

Keep formatting and documentation cleanup separate from algorithm changes.
Preserve existing imports and recorded experiment condition IDs.
For decoding changes, check allowed token sequences and stopping before
interpreting accuracy or performance; see [Limitations](docs/LIMITATIONS.md).

Keep credentials, personal paths, private notes, cached data, and generated
results out of source commits. Preserve upstream credit and licensing.
Use [Sharing](docs/SHARING.md) to prepare a source bundle.
