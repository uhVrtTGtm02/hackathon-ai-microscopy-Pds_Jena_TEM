"""Split loading, reflection augmentation and target scaling for the residual CNN.

Code of the pilot training run. Everything a model may see goes through model_inputs.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from tem_inverse.part_a.ctf_physics import band_grid

N_SECTORS, N_RADII, N_CHANNELS = 48, 89, 6
_ID = re.compile(r"[A-Za-z_]*(\d+)")


@dataclass
class Split:
    """One loaded npz. x is the interface's X."""

    x: torch.Tensor  # [N, 6, 48, 89] float32
    baseline: torch.Tensor  # [N, 3] calibrated f, u, v
    valid_mask: torch.Tensor  # [N, 48, 89] bool, True = valid
    layout_id: torch.Tensor  # [N] int64
    case_id: np.ndarray  # [N]
    y: torch.Tensor  # [N, 3] true minus baseline
    importance: torch.Tensor  # [N, 3, 48, 89]

    def __len__(self) -> int:
        return self.x.shape[0]

    def to(self, device) -> "Split":
        return Split(
            self.x.to(device),
            self.baseline.to(device),
            self.valid_mask.to(device),
            self.layout_id.to(device),
            self.case_id,
            self.y.to(device),
            self.importance.to(device),
        )

    def index(self, idx: slice | torch.Tensor) -> "Split":
        """Rows selected by a slice or a 1-D index tensor."""
        sel = lambda t: t[idx.to(t.device) if torch.is_tensor(idx) else idx]  # noqa: E731
        ids = self.case_id[idx.cpu().numpy() if torch.is_tensor(idx) else idx]
        return Split(
            sel(self.x), sel(self.baseline), sel(self.valid_mask), sel(self.layout_id), ids,
            sel(self.y), sel(self.importance),
        )  # fmt: skip


def parse_layout_ids(raw) -> np.ndarray:
    """Integer layout ids from ints or strings such as 'L204'; raises on anything else."""
    arr = np.asarray(raw)
    if arr.ndim != 1:
        raise ValueError(f"layout_id must be 1-D, got shape {arr.shape}")
    if arr.dtype.kind in "iu":
        return arr.astype(np.int64)
    if arr.dtype.kind not in "US":
        raise ValueError(f"layout_id dtype {arr.dtype} is neither integer nor string")
    ids = []
    for item in arr.tolist():
        text = item.decode() if isinstance(item, bytes) else item
        match = _ID.fullmatch(text.strip())
        if match is None:
            raise ValueError(f"unparsable layout id {text!r}")
        ids.append(int(match.group(1)))
    return np.asarray(ids, dtype=np.int64)


def _float_array(name: str, arr: np.ndarray, shape: tuple, dtype=None) -> np.ndarray:
    if arr.shape != shape:
        raise ValueError(f"{name} has shape {arr.shape}, expected {shape}")
    if arr.dtype.kind != "f" or (dtype is not None and arr.dtype != dtype):
        raise ValueError(f"{name} has dtype {arr.dtype}, expected {dtype or 'floating'}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} is not finite")
    return arr.astype(np.float32, copy=False)


def _mask(arr: np.ndarray, n: int) -> np.ndarray:
    if arr.shape not in ((N_SECTORS, N_RADII), (n, N_SECTORS, N_RADII)):
        raise ValueError(f"valid_mask has shape {arr.shape}, expected [48, 89] or [{n}, 48, 89]")
    if arr.dtype.kind not in "biu" or (arr.dtype.kind != "b" and not np.isin(arr, (0, 1)).all()):
        raise ValueError("valid_mask must be bool or integer 0/1 (True/1 = valid)")
    if not (arr.astype(bool) & (band_grid().counts > 0)).any(axis=(-2, -1)).all():
        raise ValueError("valid_mask has a row without valid cells")
    return np.broadcast_to(arr.astype(bool), (n, N_SECTORS, N_RADII))


def load_split(path) -> Split:
    """Load and validate one npz: X, baseline, layout_id, case_id, valid_mask, y and importance."""
    required = {"X", "baseline", "layout_id", "case_id", "valid_mask", "y", "importance"}
    with np.load(Path(path), allow_pickle=False) as npz:
        missing = required - set(npz.files)
        if missing:
            raise ValueError(f"{path}: missing keys {sorted(missing)}")
        layouts = parse_layout_ids(npz["layout_id"])
        n = len(layouts)
        case_id = npz["case_id"]
        if case_id.shape != (n,) or len(np.unique(case_id)) != n:
            raise ValueError(f"{path}: case_id must be {n} unique ids")
        x = _float_array("X", npz["X"], (n, N_CHANNELS, N_SECTORS, N_RADII), np.float32)
        baseline = _float_array("baseline", npz["baseline"], (n, 3))
        mask = _mask(npz["valid_mask"], n)
        y = _float_array("y", npz["y"], (n, 3))
        importance = _float_array("importance", npz["importance"], (n, 3, N_SECTORS, N_RADII))
    as_t = lambda a: torch.from_numpy(np.array(a))  # noqa: E731
    return Split(as_t(x), as_t(baseline), as_t(mask), as_t(layouts), case_id, as_t(y), as_t(importance))


def check_disjoint(splits: dict[str, Split]) -> None:
    """Raise if two named splits share a layout id."""
    names = list(splits)
    ids = {k: set(splits[k].layout_id.tolist()) for k in names}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            shared = sorted(ids[a] & ids[b])
            if shared:
                raise ValueError(f"{a} and {b} share layouts {shared}")


@dataclass(frozen=True)
class Standardizer:
    """Scales of the training targets (fit on epoch_000 only); mean is always zero (no centring)."""

    mean: torch.Tensor
    std: torch.Tensor

    @classmethod
    def fit(cls, y: torch.Tensor) -> "Standardizer":
        """RMS of y_f for f, one shared RMS over y_u and y_v together for u and v."""
        s_f = y[:, 0].pow(2).mean().sqrt()
        s_a = y[:, 1:].pow(2).mean().sqrt()
        std = torch.stack([s_f, s_a, s_a])
        if not (torch.isfinite(std).all() and (std > 0).all()):
            raise ValueError(f"target std must be positive and finite, got {std.tolist()}")
        return cls(torch.zeros(3), std)

    def apply(self, y: torch.Tensor) -> torch.Tensor:
        return (y - self.mean) / self.std

    def to(self, device) -> "Standardizer":
        return Standardizer(self.mean.to(device), self.std.to(device))

    def to_dict(self) -> dict[str, list[float]]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}


def model_inputs(batch: Split) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The only things a model may see: spectra, the raw-fit baseline and the validity mask."""
    return batch.x, batch.baseline, batch.valid_mask


def reflect(batch: Split, flip: torch.Tensor) -> Split:
    """Mirror the rows where flip [B] is True: sector s -> 47-s, so v -> -v in baseline and y.

    Channels 0-2, valid_mask and importance are flipped along sectors; channels 3-5 are kept.
    """
    flip = flip.to(batch.x.device)
    x, mask = batch.x.clone(), batch.valid_mask.clone()
    x[flip, :3] = x[flip, :3].flip(2)
    mask[flip] = mask[flip].flip(1)
    imp = batch.importance.clone()
    imp[flip] = imp[flip].flip(2)

    def neg(t):
        return torch.where(flip[:, None] & (torch.arange(3, device=t.device) == 2), -t, t)

    return Split(x, neg(batch.baseline), mask, batch.layout_id, batch.case_id, neg(batch.y), imp)


def shuffled_importance(split: Split, seed: int) -> torch.Tensor:
    """Control supervision: every setting gets the importance map of another setting of its layout.

    A random cyclic shift of the settings within each layout, so no setting keeps its own map. The
    noise draws of one setting (case ids equal up to '-K<draw>') share one map and move together.
    """
    layouts = split.layout_id.tolist()
    setting = [(k, str(c).rsplit("-K", 1)[0]) for k, c in zip(layouts, split.case_id, strict=True)]
    first: dict[tuple, int] = {}
    per_layout: dict[int, list[tuple]] = {}
    for row, name in enumerate(setting):
        if name not in first:
            first[name] = row
            per_layout.setdefault(name[0], []).append(name)
    rng, donor = np.random.default_rng(seed), {}
    for names in per_layout.values():
        if len(names) < 2:
            raise ValueError("a layout needs at least two settings to shuffle its importance maps")
        shift = int(rng.integers(1, len(names)))
        donor |= {n: first[names[(k + shift) % len(names)]] for k, n in enumerate(names)}
    rows = torch.tensor([donor[n] for n in setting], device=split.importance.device)
    return split.importance[rows]
