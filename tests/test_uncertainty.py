"""Uncertainty scales of P*: regression against the research code and unit checks."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tem_inverse import part_a
from tem_inverse.uncertainty import caution, estimate_uncertainty, propagate

# Recorded by running the research functions optics.fit, optics.information and trust.propagate
# on two official images. Only derived numbers are stored.
ORIGINAL = json.loads((Path(__file__).parent / "fixtures" / "uncertainty_original.json").read_text())


@pytest.fixture(scope="module")
def results(data_dir):
    out = {}
    for case in ORIGINAL:
        with np.load(data_dir / "ctf" / f"{case}.npz") as archive:
            image = archive["image"]
        out[case] = (image, estimate_uncertainty(image))
    return out


@pytest.mark.parametrize("case", sorted(ORIGINAL))
def test_matches_the_research_code(results, case):
    want = ORIGINAL[case]
    got = results[case][1]
    assert np.allclose(got.scale, want["scale"], rtol=1e-6, atol=0)
    assert np.allclose(got.covariance, want["cov"], rtol=1e-6, atol=1e-12)
    assert np.allclose(got.info_map.sum(0), want["info_by_radius"], rtol=1e-6, atol=1e-12)
    assert got.caution == want["caution"]
    assert np.allclose([got.lens.defocus_nm, *got.fuv[1:]], want["fuv"], rtol=0, atol=1e-6)


@pytest.mark.parametrize("case", sorted(ORIGINAL))
def test_lens_is_the_submission_estimate(results, case):
    image, got = results[case]
    want = part_a.estimate(image)
    assert got.lens == pytest.approx(want, abs=1e-6)


def test_information_map_adds_up_to_the_inverse_covariance(results):
    got = results["ctf-000"][1]
    assert got.info_map.shape == (48, 89, 3)
    assert np.allclose(got.info_map.sum((0, 1)), np.diag(np.linalg.inv(got.covariance)))
    assert (got.info_map >= 0).all()


def test_scale_of_axis_is_in_degrees():
    scale = propagate(np.diag([4.0, 9.0, 16.0]), np.array([-70.0, 10.0, 0.0]))
    assert np.allclose(scale, [2.0, 3.0, np.rad2deg(0.2)])
    assert np.isfinite(propagate(np.eye(3), np.array([-50.0, 0.0, 0.0]))).all()


def test_caution_levels():
    assert caution(0.0).startswith("Suppress direction")
    assert caution(2.99).startswith("Weak axis")
    assert caution(3.0).startswith("No low-magnitude flag")


def test_default_prediction_does_not_import_torch():
    code = "import sys, tem_inverse.predict, tem_inverse.uncertainty; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)
