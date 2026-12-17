"""The exit-wave comparison method on the first public CTF case. Skips without assets/exit_wave."""

import importlib
import os
import sys
from pathlib import Path

import pytest

from tem_inverse.io import load_array, read_cases

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "experiments" / "exit_wave"


@pytest.fixture(scope="module")
def exit_wave():
    refs = Path(os.environ.get("TEM_INVERSE_EXIT_WAVE", ROOT / "assets" / "exit_wave"))
    if not (refs / "wave0.f32").is_file():
        pytest.skip("exit-wave assets not found: run scripts/prepare_assets.py or set TEM_INVERSE_EXIT_WAVE")
    os.environ["TEM_INVERSE_EXIT_WAVE"] = str(refs)
    sys.path.insert(0, str(EXPERIMENT))
    try:
        yield importlib.import_module("exit_wave")
    finally:
        sys.path.remove(str(EXPERIMENT))


def test_first_case_matches_the_recorded_fit(exit_wave, data_dir):
    case = next(row for row in read_cases(data_dir) if row["case"] == "ctf-000")
    result = exit_wave.analyse(load_array(data_dir, case).astype(float), case)
    assert result["method"] == "wave_sqrt"
    assert result["defocus_nm"] == pytest.approx(-25.1801, abs=5e-4)
    assert result["astigmatism_nm"] == pytest.approx(11.9086, abs=5e-4)
    assert result["astigmatism_deg"] == pytest.approx(121.6663, abs=5e-4)
