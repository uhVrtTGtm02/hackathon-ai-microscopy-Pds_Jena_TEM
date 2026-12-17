"""Predictions depend on the arrays only: not on case IDs, file names, order or counts_per_px."""

import ast
import csv
import re
from pathlib import Path

import numpy as np
import pytest

import tem_inverse
from tem_inverse import part_a, part_b
from tem_inverse.io import ARRAYS, load_array, read_cases
from tem_inverse.predict import predict_part_a, predict_part_b

CTF_CASES = ["ctf-000", "ctf-017", "ctf-042"]
DIFFRACTION_CASES = ["diff-002", "diff-015"]
OPAQUE = {"ctf-000": "q7", "ctf-017": "k2", "ctf-042": "z9", "diff-002": "b4", "diff-015": "m1"}
PACKAGE = Path(tem_inverse.__file__).parent
PATH_PART = re.compile(r"(^|[/\\])(results|frozen)([/\\]|$)")


@pytest.fixture(scope="module")
def original(data_dir):
    """The chosen organizer rows with their arrays."""
    by_name = {c["case"]: c for c in read_cases(data_dir)}
    return {name: (by_name[name], load_array(data_dir, by_name[name])) for name in OPAQUE}


@pytest.fixture(scope="module")
def renamed(original, tmp_path_factory):
    """The same arrays under opaque IDs and file names, in reverse order, without counts_per_px."""
    folder = tmp_path_factory.mktemp("opaque")
    columns = ["case", "part", "file", "kV", "Cs_mm", "pixel_A", "camera_length_mm", "k_per_px_invA"]
    rows = []
    for name, (case, array) in original.items():
        opaque = OPAQUE[name]
        file = f"data_{opaque}.npz"
        np.savez(folder / file, **{ARRAYS[case["part"]]: array})
        rows.append({**case, "case": opaque, "file": file})
    with (folder / "cases.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(reversed(rows))
    return folder


def test_the_renamed_folder_is_reversed_and_has_no_counts(renamed):
    cases = read_cases(renamed)
    assert [c["case"] for c in cases] == [OPAQUE[n] for n in reversed(OPAQUE)]
    assert "counts_per_px" not in cases[0]


def test_part_a_gives_the_same_numbers_for_renamed_cases(original, renamed):
    rows = {r["case"]: r for r in predict_part_a(renamed)}
    assert list(rows) == [OPAQUE[n] for n in reversed(CTF_CASES)]
    for name in CTF_CASES:
        expected = part_a.estimate(original[name][1])._asdict()
        got = rows[OPAQUE[name]]
        assert {k: got[k] for k in expected} == expected
        assert got["specimen"] == "" and got["a_A"] == ""


def test_part_b_gives_the_same_numbers_for_renamed_cases(original, renamed, template_source):
    rows, diagnostics = predict_part_b(renamed, template_source)
    assert [r["case"] for r in rows] == [OPAQUE[n] for n in reversed(DIFFRACTION_CASES)]
    for row, diag in zip(rows, diagnostics, strict=True):
        name = next(n for n, o in OPAQUE.items() if o == row["case"])
        case, pattern = original[name]
        expected = part_b.estimate(pattern, case["camera_length_mm"], case["k_per_px_invA"], case["kV"])
        assert (row["specimen"], row["a_A"]) == (expected["specimen"], expected["a_A"])
        assert diag == {"case": row["case"], **expected}


def string_constants(tree):
    """String literals that are not docstrings."""
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Module | ast.FunctionDef | ast.ClassDef)
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
    }
    return [
        n.value
        for n in ast.walk(tree)
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docstrings
    ]


INFERENCE_FILES = [
    PACKAGE / "predict.py",
    *sorted((PACKAGE / "part_a").glob("*.py")),
    *sorted((PACKAGE / "part_b").glob("*.py")),
]


@pytest.mark.parametrize("path", INFERENCE_FILES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_inference_code_never_reads_results_or_a_frozen_file(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for text in string_constants(tree):
        assert not PATH_PART.search(text.lower()), (path.name, text)
    called = {
        n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
    }
    assert "read_csv" not in called, path.name


def test_the_scan_sees_the_files_it_should():
    assert len(INFERENCE_FILES) >= 10
