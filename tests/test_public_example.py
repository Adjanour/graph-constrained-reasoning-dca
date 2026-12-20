"""Contract checks for the collaborator example without model dependencies."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from dca_trie.__main__ import evaluate

ROOT = Path(__file__).resolve().parents[1]


def test_example_exposes_compatibility_limit():
    record = json.loads((ROOT / "dca_trie/example.json").read_text())
    candidates = evaluate(record)["candidates"]
    assert [row["admit"] for row in candidates] == [True, True, False]
    assert candidates[-1]["type_reason"] == "incompatible_types"
    record["graph"] = [edge for edge in record["graph"] if edge[0] != "Example City"]
    candidates = evaluate(record)["candidates"]
    assert candidates[-1]["admit"]
    assert candidates[-1]["type_reason"] == "missing_entity_types"


@pytest.mark.parametrize("record", [{}, {"question": "Who?", "graph": [["broken"]]}])
def test_invalid_input(record):
    with pytest.raises(ValueError):
        evaluate(record)


def test_cli_runs_without_site_packages():
    result = subprocess.run(
        [sys.executable, "-S", "-m", "dca_trie"], cwd=ROOT,
        capture_output=True, text=True, check=True,
    )
    assert len(json.loads(result.stdout)["candidates"]) == 3


def test_cli_rejects_missing_input(tmp_path):
    result = subprocess.run(
        [sys.executable, "-S", "-m", "dca_trie", "--input", str(tmp_path / "missing.json")],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 2
    assert "Traceback" not in result.stderr
