"""The stand-alone Part B folder agrees with the frozen submission."""

import csv
import hashlib
import importlib.util

import numpy as np
import pytest
from conftest import ROOT

from tem_inverse import part_b
from tem_inverse.config import PART_B
from tem_inverse.io import load_array, read_cases


@pytest.fixture(scope="module")
def package():
    """part_b/diffraction.py, loaded from its file because the folder is not an installed package."""
    spec = importlib.util.spec_from_file_location("part_b_diffraction", ROOT / "part_b" / "diffraction.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_shipped_reference_patterns_are_the_recorded_ones():
    with np.load(ROOT / "part_b" / "templates.npz", allow_pickle=False) as archive:
        for name, expected in PART_B["templates_sha256"].items():
            data = archive[name.removesuffix(".f32") + "_0"].astype("<f4").tobytes()
            assert hashlib.sha256(data).hexdigest() == expected, name


def test_the_folder_reproduces_the_frozen_part_b_rows(package, data_dir, frozen_dir):
    with (frozen_dir / "part_b_diagnostics.csv").open(newline="") as stream:
        frozen = {row["case"]: row for row in csv.DictReader(stream)}
    cases = [case for case in read_cases(data_dir) if case["part"] == "diffraction"]
    assert len(cases) == len(frozen) == 32
    for case in cases:
        result = package.analyse(load_array(data_dir, case).astype(float), case)
        expected = frozen[case["case"]]
        assert result["specimen"] == expected["specimen"], case["case"]
        assert abs(result["a_A"] - float(expected["a_A"])) <= 1e-9, case["case"]
        assert str(result["review"]) == expected["review"], case["case"]


def test_both_estimators_agree_where_the_template_fit_is_rejected(package):
    """The public patterns all pass the gate. These 15 shipped fields of another stage position do not."""
    archive_path = ROOT / "part_b" / "templates.npz"
    part_b.templates.load(archive_path)
    methods = set()
    with np.load(archive_path, allow_pickle=False) as archive:
        for material in PART_B["specimens"]:
            for camera, k in package.K.items():
                pattern = archive[f"{material}_{camera}_3"].astype(float)
                submitted = part_b.estimate(pattern, camera, k)
                edited = package.analyse(pattern, {"camera_length_mm": camera, "k_per_px_invA": k})
                for key in ("specimen", "method", "review"):
                    assert edited[key] == submitted[key], (material, camera, key)
                assert abs(edited["a_A"] - submitted["a_A"]) <= 1e-9, (material, camera)
                methods.add(submitted["method"])
    assert methods == {"fixed_scale", "geometry"}
