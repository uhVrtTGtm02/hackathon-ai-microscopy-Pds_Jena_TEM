"""The headline numbers of the local validation, recomputed from results/metrics."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def summary():
    spec = importlib.util.spec_from_file_location(
        "summarize_results", ROOT / "scripts" / "summarize_results.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def part_a(summary):
    return summary.load_part_a()


@pytest.fixture(scope="module")
def changed_field(summary):
    return summary.load_part_b("part_b_changed_field.csv")


def test_part_a_has_256_images_per_method(part_a):
    counts = part_a.groupby("method").size()
    assert (counts == 256).all()
    assert part_a.layout.nunique() == 8
    assert part_a.groupby(["layout", "dose"]).case.nunique().eq(8).all()


def test_part_a_mean_scores(summary, part_a):
    overall = summary.part_a_scores(part_a)["All"]
    expected = {"M0": 78.54, "direct CNN": 95.37, "M1": 98.90, "M6": 99.29, "P*": 99.41}
    for method, value in expected.items():
        assert overall[method] == pytest.approx(value, abs=0.005), method


def test_the_organizer_fit_with_our_focus_correction(summary, part_a):
    score, f_error = summary.corrected_reference(part_a)
    assert score == pytest.approx(82.95, abs=0.005)
    assert f_error == pytest.approx(4.129, abs=5e-4)


def test_part_a_scores_by_dose(summary, part_a):
    table = summary.part_a_scores(part_a)
    assert table.loc["P*", "50"] == pytest.approx(99.105, abs=5e-4)
    assert table.loc["P*", "noise-free"] == pytest.approx(99.536, abs=5e-4)
    assert table.loc["M0", "50"] == pytest.approx(79.093, abs=5e-4)


def test_part_a_mean_absolute_errors(summary, part_a):
    errors = summary.part_a_errors(part_a)
    assert errors.loc["P*", "axis_error"] == pytest.approx(0.266, abs=5e-4)
    assert errors.loc["P*", "f_error"] == pytest.approx(0.104, abs=5e-4)
    assert errors.loc["M6", "A_error"] == pytest.approx(0.126, abs=5e-4)
    assert errors.loc["M0", "f_error"] == pytest.approx(5.089, abs=5e-4)


def test_paired_differences_with_layout_bootstrap(summary, part_a):
    mean, low, high = summary.paired_difference(part_a, "Pstar", "M6")
    assert (mean, low, high) == pytest.approx((0.119, -0.096, 0.303), abs=5e-4)
    mean, low, high = summary.paired_difference(part_a, "Pstar", "M1")
    assert (mean, low, high) == pytest.approx((0.506, 0.309, 0.774), abs=5e-4)


def test_part_b_changed_field_headline(summary, changed_field):
    s = summary.part_b_summary(changed_field)
    assert s["labels correct"] == s["N"] == 240
    assert s["MAE"] == pytest.approx(0.00716, abs=5e-6)
    assert s["score"] == pytest.approx(94.02, abs=0.005)
    assert s["lookup score"] == pytest.approx(100.0)
    assert (s["large errors"], s["large and unflagged"], s["warned"]) == (12, 0, 136)


def test_part_b_by_camera_length(summary, changed_field):
    table = summary.part_b_by_camera(changed_field)
    assert list(table.index) == [600, 800, 1000, 1500, 2000]
    assert list(table["large errors"]) == [0, 0, 0, 4, 8]
    assert list(table["warned"]) == [20, 20, 20, 28, 48]
    assert table.loc[2000, "score"] == pytest.approx(89.05, abs=0.005)


def test_axis_uncertainty_ranking(summary):
    s = summary.uncertainty_summary(summary.load_uncertainty())
    assert s["all"] == pytest.approx(0.266, abs=5e-4)
    assert s["information half"] == pytest.approx(0.105, abs=5e-4)
    assert s["inverse amplitude half"] == pytest.approx(0.104, abs=5e-4)


def test_retention_curve_keeps_the_smallest_ranking_values_first(summary):
    curve = summary.retention_curve([1.0, 2.0, 3.0, 4.0], [0.4, 0.1, 0.3, 0.2], [0.5, 1.0])
    assert list(curve) == pytest.approx([3.0, 2.5])


def test_thermal_summary(summary):
    table = summary.thermal_summary(summary.load_part_b("part_b_thermal.csv"))
    total = table.loc["all heated"]
    assert (total["N"], total["warned"]) == (12, 9)
    assert total["score"] == pytest.approx(93.85, abs=0.005)
    assert total["lookup score"] == pytest.approx(75.80, abs=0.005)
    assert total["edge MAE"] == pytest.approx(0.00604, abs=5e-6)
