"""Check shareable text for common private material without echoing secrets."""

import argparse
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = {
    "personal home path": re.compile(r"/(?:home|Users)/[A-Za-z0-9_.-]+/"),
    "personal email": re.compile(r"[\w.+-]+@(?:gmail|yahoo|outlook)\.com", re.I),
    "provider token": re.compile(
        r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}"
        r"|hf_[A-Za-z0-9]{25,}|sk-(?:proj-)?[A-Za-z0-9_-]{30,}"
        r"|AKIA[A-Z0-9]{16})\b"
    ),
    "credential assignment": re.compile(
        r"(?:api[_ -]?key|access[_ -]?token|secret[_ -]?key)"
        r"[\s\"']*[:=][\s\"']*[A-Za-z0-9_/-]{32,}", re.I
    ),
    "private key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
}


def source_files(root: Path = ROOT) -> list[Path]:
    """Tracked and unignored files, without traversing caches or cloud state."""
    manifest_path = root / "BUNDLE_MANIFEST.json"
    if not (root / ".git").exists() and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        paths = []
        for name in manifest["sha256"]:
            relative = Path(name)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("invalid path in bundle manifest")
            paths.append(root / relative)
        return sorted(paths)
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=root, capture_output=True, check=True,
    )
    return sorted({root / p for p in result.stdout.decode().split("\0") if p})


def inspect_files(paths: list[Path], root: Path = ROOT) -> list[str]:
    findings = []
    for path in paths:
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if path.is_symlink():
            findings.append(f"{relative}: symlink requires manual review")
            continue
        if any(part in {".aws", ".codex", ".claude"} for part in relative.parts):
            findings.append(f"{relative}: local account configuration")
        if path.name.startswith(".env") and path.name != ".env.example":
            findings.append(f"{relative}: environment file")
        try:
            content = path.read_text(encoding="utf-8")
        except (UnicodeError, OSError):
            continue  # Binary attachments need a separate manual review.
        for line_number, line in enumerate(content.splitlines(), 1):
            for label, pattern in PATTERNS.items():
                if pattern.search(line):
                    findings.append(f"{relative}:{line_number}: {label}")
        if path.suffix == ".ipynb":
            try:
                notebook = json.loads(content)
                if any(cell.get("outputs") for cell in notebook.get("cells", [])):
                    findings.append(f"{relative}: saved notebook outputs")
            except (ValueError, AttributeError):
                findings.append(f"{relative}: invalid notebook JSON")
    return findings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    findings = inspect_files(source_files())
    if findings:
        print("\n".join(findings))
        raise SystemExit(1)
    print("No matching private material in current tracked/unignored text files.")
    print("Git history and binary attachments require separate review.")


if __name__ == "__main__":
    main()
