"""Part A contracts: sign, units, axis convention, offset, polar grid, input checks, frozen values."""

import csv
import math
from types import SimpleNamespace

import numpy as np
import pytest

from tem_inverse import part_a
from tem_inverse.config import PART_A
from tem_inverse.io import load_array, read_cases
from tem_inverse.part_a import ctf_fit, ctf_physics, estimator, refinement

GRID_SHAPE = (ctf_physics.N_SECTORS, ctf_physics.N_RADII)


def synthetic_image(f, amplitude, axis_deg, seed=0):
    """Positive image: a white random object filtered by sin(chi), written out without the package's code."""
    rng = np.random.default_rng(seed)
    freq = np.fft.fftfreq(224, d=200 / 224)  # 1/angstrom
    row, col = np.meshgrid(freq, freq, indexing="ij")
    q, phi = np.hypot(row, col), np.arctan2(row, col)
    defocus_A = 10 * (f + amplitude * np.cos(2 * (phi - np.deg2rad(axis_deg))))
    wavelength, cs_A = 0.0250793, 1.2e7  # 200 kV, 1.2 mm
    chi = np.pi * wavelength * defocus_A * q**2 + 0.5 * np.pi * cs_A * wavelength**3 * q**4
    obj = rng.standard_normal((224, 224))
    filtered = np.fft.ifft2(np.fft.fft2(obj) * np.sin(chi)).real
    return 1 + 0.1 * filtered / filtered.std()


def wrap_diff(a, b):
    return abs((a - b + 90) % 180 - 90)


@pytest.fixture(scope="module")
def ctf_cases(data_dir):
    return [c for c in read_cases(data_dir) if c["part"] == "ctf"]


def image_of(data_dir, ctf_cases, name):
    return load_array(data_dir, next(c for c in ctf_cases if c["case"] == name))


def frozen_rows(frozen_dir, name):
    with (frozen_dir / name).open(newline="") as stream:
        return {r["case"]: r for r in csv.DictReader(stream)}


# Synthetic recovery -------------------------------------------------------------------------------


# This image has no simulator bias, so the fit must return the true focus plus the calibrated 1.15 nm.
# With 0.5 nm for noise, an offset that is missing (0) or applied twice (2.30) fails.
@pytest.mark.parametrize("truth", [(-80.0, 15.0, 40.0), (-40.0, 30.0, 170.0), (-120.0, 5.0, 90.0)])
def test_sign_and_parameters_are_recovered_on_a_synthetic_image(truth):
    f, amplitude, axis = truth
    got = part_a.estimate(synthetic_image(f, amplitude, axis))
    assert got.defocus_nm == pytest.approx(f + 1.15, abs=0.5)
    assert abs(got.astigmatism_nm - amplitude) < 2
    assert wrap_diff(got.astigmatism_deg, axis) < 3
    assert 0 <= got.astigmatism_deg < 180


def test_the_robust_fit_has_the_same_sign_and_accuracy():
    got = part_a.estimate_robust(synthetic_image(-80.0, 15.0, 40.0))
    assert got.defocus_nm == pytest.approx(-80 + 1.15, abs=0.5)


# Units and phase ----------------------------------------------------------------------------------


def independent_psi(df_nm, q, cs_mm=1.2, kv=200.0):
    """2 chi from chi = pi lambda df g^2 + 0.5 pi Cs lambda^3 g^4 with lengths in angstrom."""
    lam = 12.2643 / math.sqrt(kv * 1e3 * (1 + 0.978476e-6 * kv * 1e3))
    df, cs = 10 * df_nm, cs_mm * 1e7
    chi = math.pi * lam * df * q**2 + 0.5 * math.pi * cs * lam**3 * q**4
    return 2 * chi


def test_phase_matches_an_independent_formula_in_angstrom():
    q = np.array([0.05, 0.2, 0.45, 0.7])
    for f, u, v, phi in [(-60.0, 0.0, 0.0, 0.3), (-90.0, 12.0, -7.0, 1.1), (-30.0, -20.0, 5.0, 2.9)]:
        df = f + u * np.cos(2 * phi) + v * np.sin(2 * phi)
        expected = np.array([independent_psi(df, x) for x in q])
        assert np.allclose(ctf_physics.psi((f, u, v), q, np.full(q.size, phi)), expected, rtol=1e-12)


def test_fit_module_phase_agrees_with_the_physics_module():
    grid = ctf_physics.band_grid()
    got = ctf_fit.psi(grid.q, grid.phi, -75.0, 11.0, -4.0)
    assert np.allclose(got, ctf_physics.psi((-75.0, 11.0, -4.0)), rtol=1e-12, atol=1e-9)


def test_nanometre_to_angstrom_scale_is_ten():
    q = np.array([0.3])
    step = ctf_physics.psi((-51.0, 0, 0), q, q) - ctf_physics.psi((-50.0, 0, 0), q, q)
    assert step[0] == pytest.approx(-2 * math.pi * ctf_physics.LAMBDA * 10 * 0.3**2, rel=1e-12)


# Axis convention ----------------------------------------------------------------------------------


@pytest.mark.parametrize("axis", [0.0, 12.5, 89.0, 90.0, 135.0, 179.75])
def test_to_physical_round_trip_and_period_of_180_degrees(axis):
    f, amplitude = -70.0, 13.0
    for shift in (0.0, 180.0, -180.0, 360.0):
        t = np.deg2rad(axis + shift)
        got = part_a.to_physical(f, amplitude * np.cos(2 * t), amplitude * np.sin(2 * t))
        assert got.defocus_nm == f
        assert got.astigmatism_nm == pytest.approx(amplitude, abs=1e-12)
        assert wrap_diff(got.astigmatism_deg, axis) < 1e-9


def test_axis_stays_below_180_for_a_rounding_error_in_v():
    assert part_a.to_physical(-70.0, 13.0, -1e-15).astigmatism_deg < 180


def test_axis_is_wrapped_into_zero_to_180():
    assert part_a.to_physical(-50, 1, 0).astigmatism_deg == 0.0
    assert part_a.to_physical(-50, -1, 0).astigmatism_deg == 90.0
    assert part_a.to_physical(-50, 0, -1).astigmatism_deg == 135.0


def test_defocus_is_f_plus_a_along_the_axis_and_f_minus_a_across():
    f, amplitude, axis = -60.0, 18.0, 33.0
    theta = np.deg2rad(axis)
    params = (f, amplitude * np.cos(2 * theta), amplitude * np.sin(2 * theta))
    assert ctf_physics._defocus(params, theta) == pytest.approx(f + amplitude)
    assert ctf_physics._defocus(params, theta + np.pi / 2) == pytest.approx(f - amplitude)


# Focus offset -------------------------------------------------------------------------------------


def test_the_focus_offset_is_one_value_everywhere():
    assert PART_A["focus_offset_nm"] == 1.15
    assert refinement.OFFSET == PART_A["focus_offset_nm"]
    assert estimator.OFFSET == PART_A["focus_offset_nm"]


def test_the_focus_offset_is_applied_once_in_pstar(monkeypatch, data_dir, ctf_cases):
    """If the optimiser returns its start, P* must return the robust fit: offset removed, then restored."""
    monkeypatch.setattr(refinement, "minimize", lambda fun, x0, **kwargs: SimpleNamespace(x=x0))
    image = image_of(data_dir, ctf_cases, "ctf-000")
    assert part_a.estimate(image) == part_a.estimate_robust(image)


# Polar grid ---------------------------------------------------------------------------------------


def test_polar_grid_has_48_sectors_89_radii_and_14_empty_cells():
    counts = ctf_physics.band_grid().counts
    assert counts.shape == GRID_SHAPE == (48, 89)
    assert counts.sum() == 16620 == ctf_physics.band_grid().q.size
    assert (counts == 0).sum() == 14


def test_the_three_grid_definitions_agree():
    counts = ctf_physics.band_grid().counts
    mask = estimator.valid_mask()
    assert np.array_equal(mask, counts > 0)
    geometry = refinement._geometry()
    assert np.array_equal(geometry["full"], np.flatnonzero(counts.ravel()))
    assert np.array_equal(geometry["n"], counts.ravel()[geometry["full"]])
    assert geometry["q"].size == 16620 and geometry["full"].size == 48 * 89 - 14
    assert np.allclose(geometry["q"], ctf_physics.band_grid().q, rtol=0, atol=1e-15)


def test_features_have_the_frozen_shape_and_type(data_dir, ctf_cases):
    x, baseline = part_a.features(image_of(data_dir, ctf_cases, "ctf-000"))
    assert x.shape == (6, 48, 89) and x.dtype == np.float32
    assert baseline.shape == (3,) and baseline.dtype == np.float32
    assert np.isfinite(x).all()


# Input checks -------------------------------------------------------------------------------------


def good_image():
    return np.linspace(1.0, 2.0, 224 * 224).reshape(224, 224)


def test_check_image_accepts_a_valid_image():
    assert part_a.check_image(good_image()).shape == (224, 224)


@pytest.mark.parametrize(
    "bad",
    [
        np.ones((223, 224)),
        np.ones((224, 224, 1)),
        np.ones(224 * 224),
        np.where(np.eye(224) > 0, np.nan, 1.0),
        np.where(np.eye(224) > 0, np.inf, 1.0),
        np.where(np.eye(224) > 0, -0.5, 1.0),
        np.full((224, 224), 3.0),
    ],
    ids=["rows", "channel", "flat", "nan", "inf", "negative", "constant"],
)
def test_check_image_rejects(bad):
    with pytest.raises(ValueError):
        part_a.check_image(bad)


def test_estimate_rejects_a_bad_image_before_fitting():
    with pytest.raises(ValueError):
        part_a.estimate(np.full((224, 224), 3.0))


def test_check_optics_accepts_the_calibrated_values_as_text_or_numbers():
    part_a.check_optics("200", "1.2", "0.892857")
    part_a.check_optics(200, 1.2, 0.892857)


@pytest.mark.parametrize(
    "args",
    [(300, 1.2, 0.892857), (200, 1.0, 0.892857), (200, 1.2, 1.0), (200, 1.2, float("nan"))],
    ids=["kV", "Cs", "pixel", "nan pixel"],
)
def test_check_optics_rejects(args):
    with pytest.raises(ValueError):
        part_a.check_optics(*args)


# Frozen values ------------------------------------------------------------------------------------

CASES = ["ctf-000", "ctf-017", "ctf-042"]


def close(got, row, tol=1e-6):
    assert abs(got.defocus_nm - float(row["defocus_nm"])) <= tol
    assert abs(got.astigmatism_nm - float(row["astigmatism_nm"])) <= tol
    assert wrap_diff(got.astigmatism_deg, float(row["astigmatism_deg"])) <= tol


@pytest.mark.parametrize("name", CASES)
def test_estimate_matches_the_frozen_submission(name, data_dir, ctf_cases, frozen_dir):
    close(
        part_a.estimate(image_of(data_dir, ctf_cases, name)), frozen_rows(frozen_dir, "predictions.csv")[name]
    )


@pytest.mark.parametrize("name", CASES)
def test_estimate_robust_matches_the_frozen_m1_file(name, data_dir, ctf_cases, frozen_dir):
    close(
        part_a.estimate_robust(image_of(data_dir, ctf_cases, name)),
        frozen_rows(frozen_dir, "part_a_M1.csv")[name],
    )
