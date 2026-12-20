# Create a source bundle

This page is for maintainers preparing a ZIP for collaborators.
For running an existing ZIP, use [Getting started](GETTING_STARTED.md).

From a Git checkout, run:

```bash
uv run --no-project --python 3.11 python scripts/export_collaborator_bundle.py \
  --output dca-trie-source.zip
```

Choose a new filename for each export; existing archives are not overwritten.
The bundle contains selected source files, tests, setup files, contributor
guides, LICENSE, and ATTRIBUTIONS. It excludes Git history, notebooks, binary
attachments, local account state, personal notes, cached data, and saved results.
It is a source snapshot, not a release of experiment artifacts.

`BUNDLE_MANIFEST.json` records source commit, uncommitted-change status, and
file hashes. Exports include current working files, so review local changes
before distribution. Historical comparison tests skip when Git history is
absent; see [Testing](TESTING.md).

The exporter runs the text privacy scanner before writing the ZIP.
New Markdown guides must be added to its `DOCUMENTATION` list;
unlisted notes are excluded by default. To scan the checkout separately:

```bash
uv run --no-project --python 3.11 python scripts/check_shareable.py
```

The scanner checks common credentials, personal paths, personal email patterns,
and saved notebook outputs. It prints file locations rather than matched
secret values. It does not audit binary attachments or Git history and is not
a guarantee that every kind of private information has been detected.
Previously published credentials must be revoked at the provider; deletion
from source files does not invalidate historical copies.
