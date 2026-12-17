"""case_score against hand values, the stored scores of the metric files and the organizer's scorer."""

import csv
import importlib.util
import math
from pathlib import Path

import pytest

from tem_inverse.scoring import NOMINAL_A, case_score

METRICS = Path(__file__).resolve().parents[1] / "results" / "metrics"
E1 = math.exp(-1)


def lens(f, a, axis):
    return {"defocus_nm": f, "astigmatism_nm": a, "astigmatism_deg": axis}


def test_exact_lens_estimate_scores_100():
    assert case_score(lens(-80, 10, 40), lens(-80, 10, 40)) == pytest.approx(100)


def test_defocus_error_at_the_tolerance_costs_a_factor_e():
    assert case_score(lens(-75, 10, 40), lens(-80, 10, 40)) == pytest.approx(100 * E1)


def test_astigmatism_error_at_the_tolerance_costs_a_factor_e():
    assert case_score(lens(-80, 13, 40), lens(-80, 10, 40)) == pytest.approx(100 * E1)


def test_axis_error_at_the_tolerance_costs_a_factor_e_for_strong_astigmatism():
    assert case_score(lens(-80, 10, 50), lens(-80, 10, 40)) == pytest.approx(100 * E1)


def test_axis_weight_falls_linearly_below_3_nm_of_astigmatism():
    assert case_score(lens(-80, 1.5, 50), lens(-80, 1.5, 40)) == pytest.approx(100 * (0.5 + 0.5 * E1))
    assert case_score(lens(-80, 0.0, 90), lens(-80, 0.0, 0)) == pytest.approx(100)


def test_axis_difference_wraps_at_180_degrees():
    assert case_score(lens(-80, 10, 179), lens(-80, 10, 1)) == pytest.approx(100 * math.exp(-0.04))


def test_missing_axis_is_charged_by_the_axis_weight():
    assert case_score(lens(-80, 10, ""), lens(-80, 10, 40)) == pytest.approx(0)
    assert case_score(lens(-80, 1.5, None), lens(-80, 1.5, 40)) == pytest.approx(50)


def test_missing_lens_value_or_missing_prediction_scores_zero():
    assert case_score(lens("", 10, 40), lens(-80, 10, 40)) == 0
    assert case_score(None, lens(-80, 10, 40)) == 0


def test_lattice_label_and_value_each_carry_half():
    truth = {"specimen": "au", "a_A": 4.078}
    assert case_score({"specimen": "au", "a_A": 4.078}, truth) == pytest.approx(100)
    assert case_score({"specimen": "au", "a_A": 4.098}, truth) == pytest.approx(50 + 50 * E1)
    assert case_score({"specimen": "si", "a_A": 4.078}, truth) == pytest.approx(50)
    assert case_score({"specimen": " AU ", "a_A": "4.078"}, truth) == pytest.approx(100)
    assert case_score({"specimen": "au", "a_A": ""}, truth) == pytest.approx(50)
    assert case_score(None, truth) == 0


def test_nominal_lattices():
    assert NOMINAL_A == {"au": 4.078, "si": 5.431, "sto": 3.905}


def _read(name):
    with (METRICS / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_every_stored_part_a_score_is_reproduced():
    rows = _read("part_a_local_validation.csv")
    assert len(rows) == 1792
    for r in rows:
        truth = lens(r["true_f"], r["true_A"], r["true_phi"])
        assert case_score(lens(r["f"], r["A"], r["phi"]), truth) == pytest.approx(float(r["score"]), abs=1e-8)


@pytest.mark.parametrize("name,count", [("part_b_changed_field.csv", 240), ("part_b_thermal.csv", 18)])
def test_every_stored_part_b_score_and_lookup_score_is_reproduced(name, count):
    rows = _read(name)
    assert len(rows) == count
    for r in rows:
        truth = {"specimen": r["material"], "a_A": r["a_true"]}
        fit = {"specimen": r["specimen"], "a_A": r["a_A"]}
        lookup = {"specimen": r["specimen"], "a_A": NOMINAL_A[r["specimen"]]}
        assert case_score(fit, truth) == pytest.approx(float(r["score"]), abs=1e-8)
        assert case_score(lookup, truth) == pytest.approx(float(r["lookup_score"]), abs=1e-8)


def test_agrees_with_the_organizer_scorer_when_the_kit_is_present(data_dir):
    path = data_dir.parent / "score_analysis.py"
    if not path.is_file():
        pytest.skip("organizer score_analysis.py not found next to the data folder")
    spec = importlib.util.spec_from_file_location("organizer_score", path)
    organizer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(organizer)
    for r in _read("part_a_local_validation.csv")[::7]:
        truth = {"defocus_nm": r["true_f"], "astigmatism_nm": r["true_A"], "astigmatism_deg": r["true_phi"]}
        pred = lens(r["f"], r["A"], r["phi"])
        assert case_score(pred, truth) == pytest.approx(organizer.case_score(pred, truth), abs=1e-12)
    for r in _read("part_b_changed_field.csv")[::5]:
        truth = {"specimen": r["material"], "a_A": r["a_true"]}
        pred = {"specimen": r["specimen"], "a_A": r["a_A"]}
        assert case_score(pred, truth) == pytest.approx(organizer.case_score(pred, truth), abs=1e-12)
    wrong = {"specimen": "si", "a_A": "4.078"}
    assert case_score(wrong, {"specimen": "au", "a_A": "4.078"}) == organizer.case_score(
        wrong, {"specimen": "au", "a_A": "4.078"}
    )
