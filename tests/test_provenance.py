"""The published files are the ones listed in docs/provenance.json."""

import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "docs" / "provenance.json").read_text(encoding="utf-8"))
ENTRIES = [entry for part in MANIFEST.values() if isinstance(part, list) for entry in part]


@pytest.mark.parametrize("entry", ENTRIES, ids=lambda entry: entry["file"])
def test_file_matches_the_manifest(entry):
    assert hashlib.sha256((ROOT / entry["file"]).read_bytes()).hexdigest() == entry["sha256"]


@pytest.mark.parametrize(("part", "count"), [("code_and_checkpoints", 5), ("part_b_package", 8)])
def test_unchanged_files_equal_the_research_files(part, count):
    unchanged = [entry for entry in MANIFEST[part] if entry["change"] == "none"]
    assert len(unchanged) == count
    assert all(entry["sha256"] == entry["research_sha256"] for entry in unchanged)


def test_every_file_of_the_part_b_folder_is_listed():
    listed = {entry["file"] for entry in MANIFEST["part_b_package"]}
    skipped = {"data", "results", "__pycache__", ".DS_Store"}  # ignored by git
    assert listed == {f"part_b/{p.name}" for p in (ROOT / "part_b").iterdir() if p.name not in skipped}
