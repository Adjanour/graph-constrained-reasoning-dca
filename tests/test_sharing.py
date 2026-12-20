"""Checks for privacy reporting and source-snapshot boundaries."""

import json
from pathlib import Path

import pytest

from scripts.check_shareable import inspect_files, source_files


def test_reports_location_without_echoing_credentials(tmp_path):
    secret = "gh" + "p_" + "a" * 36
    source = tmp_path / "settings.py"
    source.write_text(f'token = "{secret}"\n')
    findings = inspect_files([source], root=tmp_path)
    assert any("settings.py:1: provider token" in row for row in findings)
    assert all(secret not in row for row in findings)


def test_notebook_outputs_are_rejected(tmp_path):
    source = tmp_path / "analysis.ipynb"
    source.write_text(json.dumps({"cells": [{"outputs": [{"text": "private output"}]}]}))
    assert inspect_files([source], root=tmp_path) == ["analysis.ipynb: saved notebook outputs"]


def test_bundle_manifest_supports_scanning_without_git(tmp_path):
    source = tmp_path / "example.py"
    source.write_text("print('hello')\n")
    (tmp_path / "BUNDLE_MANIFEST.json").write_text(json.dumps({"sha256": {source.name: "hash"}}))
    assert source_files(tmp_path) == [source]
    assert inspect_files(source_files(tmp_path), root=tmp_path) == []


def test_manifest_cannot_escape_bundle(tmp_path):
    (tmp_path / "BUNDLE_MANIFEST.json").write_text(json.dumps({"sha256": {"../private": "hash"}}))
    with pytest.raises(ValueError, match="invalid path"):
        source_files(tmp_path)


def test_export_excludes_unlisted_notes(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import export_collaborator_bundle as exporter

    names = [
        "README.md", "docs/GETTING_STARTED.md", "docs/private-notes.md",
        "docs/research-planning/plan.md", "approach3_symbolic/private-notes.md",
    ]
    paths = [tmp_path / name for name in names]
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("example\n")
    monkeypatch.setattr(exporter, "ROOT", tmp_path)
    monkeypatch.setattr(exporter, "source_files", lambda: paths)
    selected = {str(path.relative_to(tmp_path)) for path in exporter.selected_files()}
    assert selected == {"README.md", "docs/GETTING_STARTED.md"}
