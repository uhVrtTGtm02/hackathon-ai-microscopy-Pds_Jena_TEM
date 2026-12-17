"""Outputs are never mixed up, frozen files never overwritten and bad values never pass a comparison."""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from tem_inverse import part_a, part_b, predict, upstream
from tem_inverse.io import COLUMNS, check_outputs, write_rows
from tem_inverse.validation import largest_differences

ROOT = Path(__file__).resolve().parents[1]
ROW = {**dict.fromkeys(COLUMNS, ""), "case": "ctf-000", "defocus_nm": "-50", "astigmatism_nm": "3",
       "astigmatism_deg": "10"}  # fmt: skip


def _script(path):
    spec = importlib.util.spec_from_file_location(path.parent.name + "_run", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_outputs_must_differ_and_stay_out_of_the_frozen_folder(tmp_path):
    check_outputs(tmp_path / "a.csv", None, tmp_path / "b.csv")
    with pytest.raises(ValueError, match="same file"):
        check_outputs(tmp_path / "a.csv", tmp_path / "sub" / ".." / "a.csv")
    for name in ("predictions.csv", "sub/predictions.csv"):
        with pytest.raises(ValueError, match="frozen"):
            check_outputs(ROOT / "results" / "frozen" / name)


def test_the_command_refuses_the_frozen_file_before_it_reads_any_data(tmp_path):
    with pytest.raises(SystemExit):
        predict.main(["--data", str(tmp_path), "--output", str(ROOT / "results" / "frozen" / "new.csv")])


def test_the_default_templates_are_the_ones_in_the_repository(monkeypatch, tmp_path):
    used = []
    monkeypatch.setattr(predict, "predict_part_b", lambda data, source: used.append(source) or ([], []))
    (tmp_path / "cases.csv").write_text("case,part\n", encoding="utf-8")
    assert predict.main(["--data", str(tmp_path), "--output", str(tmp_path / "p.csv")], part="b") == 1
    part_b.templates.load(ROOT / used[0])


def test_a_failed_write_keeps_the_previous_file(tmp_path):
    path = tmp_path / "p.csv"
    write_rows(path, [ROW], COLUMNS)
    before = path.read_bytes()
    with pytest.raises(ValueError):
        write_rows(path, [ROW, {"unknown": 1}], COLUMNS)
    assert path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["p.csv"]


def test_writing_leaves_neighbouring_files_alone(tmp_path):
    neighbour = tmp_path / "p.csv.partial"
    neighbour.write_text("keep")
    write_rows(tmp_path / "p.csv", [ROW], COLUMNS)
    assert neighbour.read_text() == "keep"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["p.csv", "p.csv.partial"]


@pytest.mark.parametrize("bad", ["nan", "inf"])
@pytest.mark.parametrize("key", ["defocus_nm", "astigmatism_deg"])
def test_a_comparison_with_a_non_finite_value_is_an_error(bad, key):
    with pytest.raises(ValueError, match="finite"):
        largest_differences([ROW], [{**ROW, key: bad}])


def test_the_exit_wave_comparison_rejects_nan(tmp_path):
    run = _script(ROOT / "experiments" / "exit_wave" / "run.py")
    rows = [dict.fromkeys(run.COLUMNS, "1"), {**dict.fromkeys(run.COLUMNS, "1"), "case": "2"}]
    write_rows(tmp_path / "ref.csv", [{**rows[0], "defocus_nm": "nan"}, rows[1]], run.COLUMNS)
    assert math.isnan(run.compare(rows, tmp_path / "ref.csv"))
    assert not run.agrees(math.nan) and not run.agrees(None) and run.agrees(0.0)


def test_complex_input_is_rejected():
    with pytest.raises(ValueError, match="real"):
        part_a.check_image(np.ones((224, 224), complex))
    with pytest.raises(ValueError, match="real"):
        part_b.check_pattern(np.ones((256, 256), complex))


def test_generated_folders_are_replaced_only_if_they_hold_nothing_else(tmp_path):
    new, old = tmp_path / "new", tmp_path / "old"
    for folder in (new, old):
        folder.mkdir()
        (folder / "a.f32").write_text("x")
    (old / "my_code.py").write_text("keep")
    with pytest.raises(upstream.UpstreamError, match="my_code.py"):
        upstream.replace_dir(new, old)
    assert (old / "my_code.py").read_text() == "keep"


def test_a_folder_with_the_name_of_a_generated_file_is_kept(tmp_path):
    new, old = tmp_path / "new", tmp_path / "old"
    new.mkdir()
    (new / "a.f32").write_text("x")
    (old / "a.f32").mkdir(parents=True)
    (old / "a.f32" / "mine.txt").write_text("keep")
    with pytest.raises(upstream.UpstreamError, match="a.f32"):
        upstream.replace_dir(new, old)
    assert (old / "a.f32" / "mine.txt").exists()


def test_a_modified_checkout_is_refused(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git = ("git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com")
    upstream._capture(*git, "init", "-q")
    (repo / "sim.js").write_text("1")
    upstream._capture(*git, "add", ".")
    upstream._capture(*git, "commit", "-q", "-m", "one")
    commit = upstream.head_commit(repo)
    upstream.checkout("unused", commit, repo)
    (repo / "sim.js").write_text("2")
    with pytest.raises(upstream.UpstreamError, match="modified"):
        upstream.checkout("unused", commit, repo)
