"""The frozen predictions file, the format validator, the CSV round trip and the command line."""

import csv

import numpy as np
import pytest

from tem_inverse import part_a
from tem_inverse import predict as predict_module
from tem_inverse.io import COLUMNS, read_cases, read_predictions, write_rows
from tem_inverse.part_a import LensEstimate
from tem_inverse.predict import predict_part_a
from tem_inverse.validation import largest_differences, problems

BLANK = dict.fromkeys(COLUMNS, "")


def organizer_cases():
    ctf = [{"case": f"ctf-{i:03d}", "part": "ctf"} for i in range(60)]
    diffraction = [{"case": f"diff-{i:03d}", "part": "diffraction"} for i in range(32)]
    return ctf + diffraction


def valid_rows():
    rows = []
    for case in organizer_cases():
        row = {**BLANK, "case": case["case"]}
        if case["part"] == "ctf":
            row.update(defocus_nm="-60.5", astigmatism_nm="12.25", astigmatism_deg="45.0")
        else:
            row.update(specimen="au", a_A="4.08")
        rows.append(row)
    return rows


# The frozen file ----------------------------------------------------------------------------------


def test_frozen_predictions_have_the_exact_layout(data_dir, frozen_dir):
    path = frozen_dir / "predictions.csv"
    assert path.read_text(encoding="utf-8").splitlines()[0] == ",".join(COLUMNS)
    rows = read_predictions(path)
    ids = [r["case"] for r in rows]
    cases = read_cases(data_dir)
    assert len(rows) == len(set(ids)) == 92
    assert ids == [c["case"] for c in cases]
    assert [c["part"] for c in cases] == ["ctf"] * 60 + ["diffraction"] * 32
    assert problems(rows, cases) == []


# The validator ------------------------------------------------------------------------------------


def test_the_synthetic_valid_file_passes():
    assert problems(valid_rows(), organizer_cases()) == []


def broken(index, **changes):
    rows = valid_rows()
    rows[index] = {**rows[index], **changes}
    return rows


def drop_row():
    return valid_rows()[:-1]


def duplicate_row():
    rows = valid_rows()
    rows[5] = dict(rows[4])
    return rows


def swapped_rows():
    rows = valid_rows()
    rows[0], rows[1] = rows[1], rows[0]
    return rows


def extra_column():
    return broken(0, extra="1")


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        (drop_row(), "missing, unknown or not in"),
        (duplicate_row(), "duplicate"),
        (swapped_rows(), "not in the organizer's order"),
        (extra_column(), "columns must be"),
        (broken(0, defocus_nm="nan"), "ctf-000: lens values"),
        (broken(0, astigmatism_nm="inf"), "ctf-000: lens values"),
        (broken(0, defocus_nm="-151"), "ctf-000: lens values"),
        (broken(0, defocus_nm="-19.9"), "ctf-000: lens values"),
        (broken(0, defocus_nm="50"), "ctf-000: lens values"),
        (broken(0, astigmatism_nm="41"), "ctf-000: lens values"),
        (broken(0, astigmatism_deg="180"), "ctf-000: lens values"),
        (broken(0, astigmatism_deg="-1"), "ctf-000: lens values"),
        (broken(0, defocus_nm=""), "ctf-000: lens values"),
        (broken(0, specimen="au"), "ctf-000: specimen and a_A must be blank"),
        (broken(0, a_A="4.0"), "ctf-000: specimen and a_A must be blank"),
        (broken(60, specimen="AU"), "diff-000: unknown specimen"),
        (broken(60, specimen=""), "diff-000: unknown specimen"),
        (broken(60, a_A="nan"), "diff-000: a_A must be finite"),
        (broken(60, a_A="inf"), "diff-000: a_A must be finite"),
        (broken(60, a_A="-4.0"), "diff-000: a_A must be finite"),
        (broken(60, defocus_nm="-50"), "diff-000: lens values must be blank"),
        (broken(60, astigmatism_deg="0"), "diff-000: lens values must be blank"),
    ],
)
def test_problems_reports(rows, expected):
    found = problems(rows, organizer_cases())
    assert any(expected in message for message in found), found


def test_the_limits_of_the_ranges_are_accepted():
    rows = broken(0, defocus_nm="-150", astigmatism_nm="40", astigmatism_deg="179.999")
    rows[1] = {**rows[1], "defocus_nm": "-20", "astigmatism_nm": "0", "astigmatism_deg": "0"}
    assert problems(rows, organizer_cases()) == []


def test_the_organizer_file_must_have_the_expected_counts():
    found = problems(valid_rows()[1:], organizer_cases()[1:])
    assert any("has 59 ctf cases, expected 60" in message for message in found)


# Differences between two files --------------------------------------------------------------------


def pair(**changes):
    row = {**BLANK, "case": "ctf-000", "defocus_nm": "-50", "astigmatism_nm": "5", "astigmatism_deg": "10"}
    return [row], [{**row, **changes}]


def test_largest_differences_wraps_the_axis_at_180():
    new, old = pair(astigmatism_deg="179.5")
    new[0]["astigmatism_deg"] = "0.5"
    assert largest_differences(new, old)["astigmatism_deg"] == pytest.approx(1.0)


def test_largest_differences_takes_the_largest_per_column():
    new, old = pair(defocus_nm="-52.5", astigmatism_nm="4")
    worst = largest_differences(new, old)
    assert worst["defocus_nm"] == 2.5 and worst["astigmatism_nm"] == 1.0 and worst["a_A"] == 0.0


def test_largest_differences_raises_on_different_cases():
    new, old = pair()
    old[0]["case"] = "ctf-001"
    with pytest.raises(ValueError, match="different cases"):
        largest_differences(new, old)


def test_largest_differences_raises_on_a_label_mismatch():
    new, old = pair(specimen="au")
    with pytest.raises(ValueError, match="specimen"):
        largest_differences(new, old)


def test_largest_differences_raises_on_a_blank_mismatch():
    new, old = pair(a_A="4.0")
    with pytest.raises(ValueError, match="a_A is blank in one file only"):
        largest_differences(new, old)


# Writing and reading ------------------------------------------------------------------------------


def test_write_rows_then_read_predictions_keeps_floats_exactly(tmp_path):
    values = [0.1 + 0.2, 1 / 3, -25.38039779663086, 1e-300, float(np.float32(2.7)), 4.075976426027783]
    rows = [
        {**BLANK, "case": f"ctf-{i:03d}", "defocus_nm": v, "astigmatism_nm": -v, "astigmatism_deg": v * 7}
        for i, v in enumerate(values)
    ]
    write_rows(tmp_path / "sub" / "p.csv", rows, COLUMNS)
    back = read_predictions(tmp_path / "sub" / "p.csv")
    for row, new in zip(rows, back, strict=True):
        assert new["case"] == row["case"] and new["specimen"] == "" and new["a_A"] == ""
        for key in ("defocus_nm", "astigmatism_nm", "astigmatism_deg"):
            assert float(new[key]) == row[key]


def test_only_a_part_b_file_may_leave_out_the_lens_columns(tmp_path):
    path = tmp_path / "p.csv"
    path.write_text("case,specimen,a_A\ndiff-000,si,5.43\n", encoding="utf-8")
    assert read_predictions(path, part_b=True) == [
        {**BLANK, "case": "diff-000", "specimen": "si", "a_A": "5.43"}
    ]
    with pytest.raises(ValueError, match="header"):
        read_predictions(path)


def test_a_file_that_ends_inside_a_quote_is_rejected(tmp_path):
    path = tmp_path / "p.csv"
    path.write_text(",".join(COLUMNS) + '\ndiff-000,,,,si,"5.43', encoding="utf-8")
    with pytest.raises(csv.Error):
        read_predictions(path)


def test_read_predictions_rejects_a_wrong_header(tmp_path):
    path = tmp_path / "p.csv"
    path.write_text("case,defocus_nm\nctf-000,-50\n", encoding="utf-8")
    with pytest.raises(ValueError, match="header"):
        read_predictions(path)


# Command line -------------------------------------------------------------------------------------


@pytest.fixture
def small_folder(tmp_path):
    """Sixty ctf cases that all point at one tiny file; the estimator is replaced in each test."""
    folder = tmp_path / "data"
    (folder / "ctf").mkdir(parents=True)
    np.savez(folder / "ctf" / "x.npz", image=np.ones((4, 4)))
    header = ["case", "part", "file", "kV", "Cs_mm", "pixel_A", "camera_length_mm", "k_per_px_invA"]
    with (folder / "cases.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        for i in range(60):
            writer.writerow([f"ctf-{i:03d}", "ctf", "ctf/x.npz", 200, 1.2, 0.892857, "", ""])
    return folder


def run_cli(folder, tmp_path):
    out = tmp_path / "out" / "p.csv"
    return predict_module.main(["--data", str(folder), "--output", str(out)], part="a"), out


def test_cli_returns_1_and_writes_nothing_for_an_invalid_prediction(
    monkeypatch, small_folder, tmp_path, capsys
):
    monkeypatch.setattr(part_a, "estimate", lambda image: LensEstimate(50.0, 1.0, 10.0))
    code, out = run_cli(small_folder, tmp_path)
    assert code == 1
    assert not out.exists() and not out.parent.exists()
    assert "ctf-000: lens values" in capsys.readouterr().err


def test_cli_writes_the_file_for_a_valid_prediction(monkeypatch, small_folder, tmp_path, capsys):
    monkeypatch.setattr(part_a, "estimate", lambda image: LensEstimate(-50.0, 1.0, 10.0))
    code, out = run_cli(small_folder, tmp_path)
    assert code == 0
    assert len(read_predictions(out)) == 60
    assert "wrote 60 rows" in capsys.readouterr().out


def test_a_missing_data_folder_gives_file_not_found(tmp_path):
    missing = tmp_path / "nowhere"
    with pytest.raises(FileNotFoundError, match="cases.csv"):
        predict_part_a(missing)
    with pytest.raises(FileNotFoundError):
        predict_module.main(["--data", str(missing), "--output", str(tmp_path / "p.csv")], part="a")
    assert not (tmp_path / "p.csv").exists()


def test_a_missing_array_file_gives_file_not_found(small_folder):
    (small_folder / "ctf" / "x.npz").unlink()
    with pytest.raises(FileNotFoundError, match="missing input"):
        predict_part_a(small_folder)
