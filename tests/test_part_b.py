"""Part B contracts: camera constants, lattice relation, reflection rules, frozen values, guards."""

import csv
import math

import numpy as np
import pandas as pd
import pytest

from tem_inverse import part_b
from tem_inverse.config import PART_B
from tem_inverse.io import load_array, read_cases
from tem_inverse.part_b import diffraction, templates

CASE_NAMES = ["diff-002", "diff-015"]
TIMING_AND_FILE = {"cpu_s", "wall_s", "sha256"}


@pytest.fixture
def loaded(template_source):
    templates.load(template_source)


@pytest.fixture
def one_pattern():
    rng = np.random.default_rng(3)
    return rng.uniform(1.0, 2.0, (256, 256))


def same(value, text):
    """A returned value against its CSV text: strings and integers exactly, floats to 1e-9."""
    if isinstance(value, bool):
        return str(value) == text
    if isinstance(value, int | np.integer):
        return int(text) == value
    if isinstance(value, float | np.floating):
        return math.isnan(value) if text in ("", "nan") else abs(value - float(text)) <= 1e-9
    return ("" if value is None else str(value)) == text


# Constants and lattice relations ------------------------------------------------------------------


def test_camera_constants_match_the_organizer_table(data_dir):
    seen = {}
    for case in read_cases(data_dir):
        if case["part"] == "diffraction":
            seen.setdefault(int(case["camera_length_mm"]), set()).add(float(case["k_per_px_invA"]))
    assert set(seen) == set(diffraction.K) == set(PART_B["camera_lengths_mm"])
    for camera, values in seen.items():
        assert values == {diffraction.K[camera]}


def spots(g):
    """Opposite peak pairs as the detector table: the first half points at the second half."""
    n = len(g)
    return pd.DataFrame(
        {
            "g_invA": np.r_[g, g],
            "opposite_id": np.r_[np.arange(n, 2 * n), np.arange(n)],
            "response": np.ones(2 * n),
            "fit_ok": np.ones(2 * n, bool),
        }
    )


@pytest.mark.parametrize(
    ("material", "a", "hkl"),
    [
        ("au", 4.10, [(1, 1, 1), (2, 0, 0), (2, 2, 0), (3, 1, 1), (4, 0, 0)]),
        ("si", 5.45, [(1, 1, 1), (2, 2, 0), (3, 1, 1), (4, 0, 0), (3, 3, 1)]),
        ("sto", 3.92, [(1, 1, 0), (2, 0, 0), (2, 1, 0), (2, 2, 0), (3, 1, 0)]),
    ],
)
def test_lattice_parameter_is_the_root_of_hkl_over_g_in_angstrom(material, a, hkl):
    g = np.array([math.sqrt(sum(i * i for i in h)) / a for h in hkl])
    found, fit, families, _ = diffraction.spot_index(spots(g), diffraction.K[1500])
    assert found == material
    assert fit == pytest.approx(a, rel=1e-9)
    assert families == len(hkl)


def allowed(material, hkl):
    h, k, n = (int(c) for c in hkl)
    all_odd = h % 2 == k % 2 == n % 2 == 1
    all_even = h % 2 == k % 2 == n % 2 == 0
    if material == "au":
        return all_odd or all_even
    if material == "si":
        return all_odd or (all_even and (h + k + n) % 4 == 0)
    return True


@pytest.mark.parametrize("material", sorted(diffraction.REF))
def test_reflection_families_have_allowed_indices(material):
    nominal, families = diffraction.REF[material]
    assert nominal > 0 and families
    for hkl, weight in families:
        assert len(hkl) == 3 and 0 < weight <= 1
        assert allowed(material, hkl), (material, hkl)


def test_the_selection_rules_reject_forbidden_reflections():
    assert not allowed("au", "110") and not allowed("si", "200") and not allowed("si", "222")
    assert allowed("si", "400") and allowed("au", "200")


# Frozen values ------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", CASE_NAMES)
def test_estimate_matches_every_frozen_diagnostic(name, data_dir, loaded, frozen_dir):
    case = next(c for c in read_cases(data_dir) if c["case"] == name)
    with (frozen_dir / "part_b_diagnostics.csv").open(newline="") as stream:
        frozen = next(r for r in csv.DictReader(stream) if r["case"] == name)
    result = part_b.estimate(
        load_array(data_dir, case), case["camera_length_mm"], case["k_per_px_invA"], case["kV"]
    )
    keys = [k for k in frozen if k not in TIMING_AND_FILE | {"case"}]
    assert set(keys) == set(result)
    for key in keys:
        assert same(result[key], frozen[key]), (name, key, result[key], frozen[key])
    assert result["review"] == (frozen["review"] == "True")


# Templates ----------------------------------------------------------------------------------------


def write_folder(target):
    """The loaded templates as the .f32 files that scripts/prepare_assets.py writes."""
    for (material, camera), template in diffraction.TEMPLATES.items():
        (target / f"{material}_{camera}.f32").write_bytes(template.astype("<f4").tobytes())
    return target


def write_archive(path, change=None, leave_out=None):
    arrays = {f"{m}_{c}_0": t.astype("<f4") for (m, c), t in diffraction.TEMPLATES.items()}
    if change:
        arrays[change] = arrays[change] * np.float32(1.001)
    arrays.pop(leave_out, None)
    np.savez(path, **arrays)
    return path


def test_templates_load_rejects_a_missing_file(tmp_path, loaded):
    write_folder(tmp_path)
    (tmp_path / "si_800.f32").unlink()
    with pytest.raises(FileNotFoundError, match="si_800"):
        templates.load(tmp_path)


def test_templates_load_rejects_a_corrupted_file(tmp_path, loaded):
    write_folder(tmp_path)
    path = tmp_path / "sto_1500.f32"
    data = bytearray(path.read_bytes())
    data[1000] ^= 0x01
    path.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="sto_1500"):
        templates.load(tmp_path)


def test_templates_load_gives_the_same_arrays_from_a_folder_and_an_archive(tmp_path, loaded):
    sources = [write_folder(tmp_path), write_archive(tmp_path / "t.npz")]
    expected = dict(diffraction.TEMPLATES)
    assert len(expected) == 15
    for source in sources:
        diffraction.TEMPLATES.clear()
        templates.load(source)
        assert diffraction.TEMPLATES.keys() == expected.keys()
        assert all(np.array_equal(diffraction.TEMPLATES[key], expected[key]) for key in expected)


def test_templates_load_rejects_a_bad_archive(tmp_path, loaded):
    changed = write_archive(tmp_path / "changed.npz", change="si_600_0")
    incomplete = write_archive(tmp_path / "incomplete.npz", leave_out="au_2000_0")
    with pytest.raises(ValueError, match="si_600"):
        templates.load(changed)
    with pytest.raises(ValueError, match="au_2000"):
        templates.load(incomplete)


def test_a_failed_load_keeps_the_templates_in_use(tmp_path, loaded):
    before = dict(diffraction.TEMPLATES)
    incomplete = write_archive(tmp_path / "incomplete.npz", leave_out="sto_800_0")
    for source, error in [(tmp_path / "nowhere", FileNotFoundError), (incomplete, ValueError)]:
        with pytest.raises(error):
            templates.load(source)
        assert diffraction.TEMPLATES == before


def test_template_rotation_by_90_degrees_is_a_circular_shift_of_270(loaded):
    k = diffraction.K[600]
    template = diffraction.TEMPLATES["au", 600]
    z = diffraction.ps(np.rot90(template), k)
    ref = diffraction.ps(template, k)
    corr = np.fft.irfft(np.sum(z * np.conj(ref), axis=0), n=360)
    assert corr.argmax() == 270


# Guards -------------------------------------------------------------------------------------------


def test_estimate_without_templates_raises(monkeypatch, one_pattern):
    monkeypatch.setattr(diffraction, "TEMPLATES", {})
    with pytest.raises(RuntimeError, match="templates"):
        part_b.estimate(one_pattern, 600, diffraction.K[600])


def test_a_calibration_that_disagrees_with_the_camera_length_raises(loaded, one_pattern):
    with pytest.raises(ValueError, match="calibration"):
        part_b.estimate(one_pattern, 600, diffraction.K[1000])


@pytest.mark.parametrize("fault", [{"specimen": "", "a_A": 4.0}, {"specimen": "au", "a_A": math.nan}])
def test_an_unresolved_geometry_raises_instead_of_exporting_nan(monkeypatch, one_pattern, fault):
    monkeypatch.setattr(diffraction, "TEMPLATES", {("au", 600): 0})
    monkeypatch.setattr(diffraction, "analyse", lambda pattern, row: fault)
    with pytest.raises(ValueError, match="unresolved"):
        part_b.estimate(one_pattern, 600, diffraction.K[600])


@pytest.mark.parametrize(
    ("camera", "k"), [(700, 0.0), (600, math.nan)], ids=["no such camera", "nan calibration"]
)
def test_estimate_rejects_bad_scalars(monkeypatch, one_pattern, camera, k):
    monkeypatch.setattr(diffraction, "TEMPLATES", {("au", 600): 0})
    with pytest.raises(ValueError):
        part_b.estimate(one_pattern, camera, k)


def test_estimate_rejects_wrong_kv(one_pattern):
    with pytest.raises(ValueError, match="kV"):
        part_b.estimate(one_pattern, 600, diffraction.K[600], kV=300)


@pytest.mark.parametrize(
    "bad",
    [np.ones((255, 256)), np.full((256, 256), np.nan), -np.ones((256, 256)), np.full((256, 256), 2.0)],
    ids=["shape", "nan", "negative", "constant"],
)
def test_check_pattern_rejects(bad):
    with pytest.raises(ValueError):
        part_b.check_pattern(bad)
