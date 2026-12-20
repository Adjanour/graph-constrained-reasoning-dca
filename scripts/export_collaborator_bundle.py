"""Export a checked source snapshot without personal state or Git history."""

import argparse
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

from check_shareable import ROOT, inspect_files, source_files

ROOT_FILES = {
    "README.md", "CONTRIBUTING.md", "AGENTS.md", "LICENSE", "ATTRIBUTIONS.md",
    "pyproject.toml", "uv.lock", ".gitignore", ".env.example",
}
DIRECTORIES = {
    "dca_trie", "approach3_symbolic", "src", "experiments", "workflow", "scripts", "tests",
}
SUFFIXES = {".py", ".sh", ".json", ".toml"}
# Opt in documentation explicitly so new planning notes cannot enter an export.
DOCUMENTATION = {
    "docs/README.md", "docs/GETTING_STARTED.md", "docs/CONCEPTS.md",
    "docs/CODE_GUIDE.md", "docs/LIMITATIONS.md", "docs/TESTING.md",
    "docs/RESOURCES.md", "docs/GPU_SETUP.md", "docs/VAST_AI_SETUP.md",
    "docs/SHARING.md", "approach3_symbolic/README.md",
    "experiments/type_oracle_full/README.md",
}


def selected_files() -> list[Path]:
    selected = []
    for path in source_files():
        relative = path.relative_to(ROOT)
        if not path.is_file() or path.is_symlink():
            continue
        if any(part.startswith(".") or part == "__pycache__" for part in relative.parts[:-1]):
            continue
        if str(relative) in ROOT_FILES | DOCUMENTATION:
            selected.append(path)
        elif relative.parts[0] in DIRECTORIES and path.suffix in SUFFIXES:
            # Generated probe measurements are research records, not source.
            if path.suffix != ".json" or relative.parts[0] == "dca_trie":
                selected.append(path)
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = selected_files()
    findings = inspect_files(paths)
    if findings:
        parser.error("privacy check failed:\n" + "\n".join(findings))
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT))
    # Read once so hashes describe the exact bytes written to the archive.
    content = {str(path.relative_to(ROOT)): path.read_bytes() for path in paths}
    manifest = {
        "source_commit": commit,
        "includes_uncommitted_changes": dirty,
        "scope": "source snapshot; no Git history, results, private planning or binary attachments",
        "sha256": {name: hashlib.sha256(data).hexdigest() for name, data in content.items()},
    }
    try:
        with zipfile.ZipFile(args.output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, data in content.items():
                archive.writestr(f"dca-trie/{name}", data)
            archive.writestr("dca-trie/BUNDLE_MANIFEST.json", json.dumps(manifest, indent=2) + "\n")
    except FileExistsError:
        parser.error("output already exists; choose a new filename")
    print(f"Exported {len(paths)} files to {args.output}")


if __name__ == "__main__":
    main()
