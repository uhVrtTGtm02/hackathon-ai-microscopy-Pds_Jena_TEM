"""Location and SHA-256 check of the model files in models/."""

import hashlib
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parents[3] / "models"
SHA256 = {
    "best_M6.pt": "e0a99c9cc9ebbc12efbc2634089a97ed93974d38493a72b2de4691b35e63c451",
    "standardizer.json": "491f0b031ff9fb7570b864644925ad0ce2a48b3aef38c04af3397474177fcc23",
    "direct_cnn_seed1.pt": "a79a9fafaf74d275b684d9e2ca9c55b671751acb90d2d5f94ee575998e05c7e1",
}


def checked_path(name, models_dir=None):
    """Path of a published model file, after checking that it is the recorded one."""
    path = Path(models_dir or MODELS_DIR) / name
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found: the model files are in the models/ folder of the repository"
        )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256[name]:
        raise ValueError(f"{path} has SHA-256 {digest}, expected {SHA256[name]}")
    return path
