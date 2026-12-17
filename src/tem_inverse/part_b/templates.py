"""Checked loading of the 15 simulated reference patterns."""

import hashlib
from pathlib import Path

import numpy as np

from ..config import PART_B
from . import diffraction


def _read(source):
    """(name, bytes) of each template in an archive like part_b/templates.npz or a folder of .f32 files."""
    source = Path(source)
    if source.is_file():
        with np.load(source, allow_pickle=False) as archive:
            for name in PART_B["templates_sha256"]:
                key = f"{Path(name).stem}_0"
                if key not in archive:
                    raise ValueError(f"{source} has no array {key}")
                yield name, archive[key].astype("<f4").tobytes()
    elif source.is_dir():
        for name in PART_B["templates_sha256"]:
            path = source / name
            if not path.is_file():
                raise FileNotFoundError(f"missing template {path}: run scripts/prepare_assets.py")
            yield name, path.read_bytes()
    else:
        raise FileNotFoundError(f"no templates at {source}: run from the repository root or pass --templates")


def load(source):
    """Read every template, compare it with the recorded SHA-256 and hand it to the estimator."""
    loaded = {}
    for name, data in _read(source):
        if hashlib.sha256(data).hexdigest() != PART_B["templates_sha256"][name]:
            raise ValueError(f"template {name} in {source} differs from the one used for our results")
        material, camera = Path(name).stem.split("_")
        loaded[material, int(camera)] = np.frombuffer(data, "<f4").reshape(256, 256).astype(float)
    diffraction.TEMPLATES.clear()
    diffraction.TEMPLATES.update(loaded)
    diffraction.tmpl.cache_clear()
