"""Locations of the organizer data and the Part B templates. Tests that need the data skip if it is absent."""

import os
from pathlib import Path

import pytest

from tem_inverse.config import UPSTREAM

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")  # no module above imports numpy, so this still takes effect

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def frozen_dir():
    return ROOT / "results" / "frozen"


@pytest.fixture(scope="session")
def data_dir():
    path = Path(os.environ.get("TEM_INVERSE_DATA", ROOT / "external" / "kit" / UPSTREAM["kit"]["data"]))
    if not (path / "cases.csv").exists():
        pytest.skip("organizer data not found: run scripts/prepare_data.py or set TEM_INVERSE_DATA")
    return path


@pytest.fixture(scope="session")
def template_source():
    """part_b/templates.npz, or a folder generated with scripts/prepare_assets.py."""
    return Path(os.environ.get("TEM_INVERSE_TEMPLATES", ROOT / "part_b" / "templates.npz"))
