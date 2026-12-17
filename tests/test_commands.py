"""The commands named in the README exist and reproduce one part at a time."""

import re
import subprocess
import sys

import pytest
from conftest import ROOT

DOCUMENTS = ["README.md", "docs/reproduction.md", "part_a/README.md", "part_b/README.md"]


def run(*args):
    return subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, capture_output=True, text=True)


@pytest.mark.parametrize("document", DOCUMENTS)
def test_every_documented_script_and_link_exists(document):
    path = ROOT / document
    text = path.read_text(encoding="utf-8")
    scripts = set(re.findall(r"python (\S+\.py)", text))
    assert scripts, document
    for name in scripts:
        assert (ROOT / name).is_file(), f"{document}: {name}"
    for name in re.findall(r"^\| `([\w./]+\.\w+)`", text, re.MULTILINE):
        assert (path.parent / name).is_file(), f"{document}: {name}"
    for link in re.findall(r"\]\((?!https?:|#)([^)#\s]+)", text):
        assert (path.parent / link).exists(), f"{document}: {link}"


def check(path, part, data_dir, reference=ROOT / "results" / "frozen" / "predictions.csv"):
    script = ROOT / "scripts" / "validate_predictions.py"
    return run(script, path, "--part", part, "--data", data_dir, "--reference", reference)


def test_part_a_alone_reproduces_its_60_rows(data_dir, tmp_path):
    out = tmp_path / "part_a.csv"
    done = run(ROOT / "part_a" / "run.py", "--data", data_dir, "--output", out)
    assert done.returncode == 0, done.stderr
    checked = check(out, "a", data_dir)
    assert checked.returncode == 0, checked.stderr
    assert "format valid: 60 rows" in checked.stdout


def test_the_part_b_reference_file_agrees_with_the_submission(data_dir):
    checked = check(ROOT / "part_b" / "presented_predictions.csv", "b", data_dir)
    assert checked.returncode == 0, checked.stderr
    assert "format valid: 32 rows" in checked.stdout


def test_one_part_does_not_pass_as_the_whole_submission(data_dir, frozen_dir, tmp_path):
    header, *rows = (frozen_dir / "predictions.csv").read_text(encoding="utf-8").splitlines()
    only_b = tmp_path / "b.csv"
    only_b.write_text("\n".join([header, *rows[60:]]) + "\n", encoding="utf-8")
    assert check(only_b, "b", data_dir).returncode == 0
    for part in ("a", "all"):
        checked = check(only_b, part, data_dir)
        assert checked.returncode == 1 and "case IDs are missing" in checked.stderr


def test_an_unknown_row_in_the_reference_is_reported(data_dir, frozen_dir, tmp_path):
    frozen = frozen_dir / "predictions.csv"
    longer = tmp_path / "reference.csv"
    longer.write_text(frozen.read_text(encoding="utf-8") + "unknown,,,,au,4.0\n", encoding="utf-8")
    checked = check(frozen, "all", data_dir, reference=longer)
    assert checked.returncode != 0 and "different cases" in checked.stderr


def test_the_part_b_reference_file_can_be_the_reference(data_dir):
    path = ROOT / "part_b" / "presented_predictions.csv"
    assert check(path, "b", data_dir, reference=path).returncode == 0


def test_a_changed_value_is_reported(data_dir, tmp_path):
    text = (ROOT / "part_b" / "presented_predictions.csv").read_text(encoding="utf-8")
    changed = tmp_path / "p.csv"
    changed.write_text(text.replace("diff-001,au,4.075", "diff-001,au,4.076"), encoding="utf-8")
    checked = check(changed, "b", data_dir)
    assert checked.returncode == 1 and "differ" in checked.stderr
