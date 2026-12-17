"""Lockstep trainer of the pilot run: several named models, one epoch file and batch order per epoch.

Usage: python train.py --config config.json --data-dir DIR --run-dir DIR

DIR for the data holds epoch_000.npz, epoch_001.npz, ... and val.npz in the format of data.py. The
pilot generated each epoch file with a specimen simulator that is not published. The loop, the
losses and the optimiser are the ones of the pilot; the epoch generation, prefetching, locking and
the extra equal-budget checkpoints are left out. Models that early stopping has stopped are not
trained further, which leaves their best checkpoint unchanged.
"""

import argparse
import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path

import torch
from data import Split, Standardizer, check_disjoint, load_split, model_inputs, reflect, shuffled_importance
from losses import lam, omega_scale, r2, task_loss, total_loss

from tem_inverse.ml.residual_cnn import build_model

# task loss alone, plus attention supervision, plus supervision by another setting's map (control)
LOSSES = ("task", "task_kl", "task_kl_shuffled")


@dataclass(frozen=True)
class TrainConfig:
    max_epochs: int = 40
    patience: int = 5
    min_epochs: int = 10  # patience counts only from this epoch index on
    batch_size: int = 32
    lr: float = 1e-3
    seed: int = 0


@dataclass(frozen=True)
class ModelSpec:
    name: str
    arch: str  # attention variant: 'uniform', 'full' or 'radial'
    data: str  # 'fixed' (epoch_000 every epoch) or 'refreshed' (epoch_NNN)
    loss: str  # one of LOSSES
    seed: int = 0

    def __post_init__(self) -> None:
        if self.loss not in LOSSES:
            raise ValueError(f"loss must be one of {LOSSES}, got {self.loss!r}")
        if self.data not in ("fixed", "refreshed"):
            raise ValueError(f"data must be 'fixed' or 'refreshed', got {self.data!r}")


@dataclass
class ModelResult:
    model: torch.nn.Module  # best weights loaded
    history: list[dict] = field(default_factory=list)
    best_epoch: int = -1
    best_val: float = float("inf")


def load_config(path) -> tuple[TrainConfig, list[ModelSpec]]:
    """Read a JSON file with the TrainConfig fields plus a 'models' list."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    specs = [ModelSpec(**m) for m in raw.pop("models")]
    return TrainConfig(**raw), specs


class EarlyStopper:
    """Stops after patience epochs without a strict improvement, counted from epoch min_epochs."""

    def __init__(self, patience: int, min_epochs: int = 0) -> None:
        self.patience, self.min_epochs = patience, min_epochs
        self.best, self.bad, self.best_epoch = float("inf"), 0, -1

    def update(self, val: float, epoch: int) -> bool:
        if val < self.best:
            self.best, self.bad, self.best_epoch = val, 0, epoch
            return True
        if epoch >= self.min_epochs:
            self.bad += 1
        return False

    @property
    def stopped(self) -> bool:
        return self.bad >= self.patience


@dataclass
class _State:
    spec: ModelSpec
    model: torch.nn.Module
    optimizer: torch.optim.Optimizer
    stopper: EarlyStopper
    result: ModelResult
    best_state: dict | None = None
    stop_epoch: int | None = None


@torch.no_grad()
def predict_z(model: torch.nn.Module, split: Split, chunk: int = 256) -> torch.Tensor:
    """Standardised model output for every row, in eval mode, through model_inputs only."""
    was_training = model.training
    model.eval()
    try:
        out = [model(*model_inputs(split.index(slice(i, i + chunk)))) for i in range(0, len(split), chunk)]
    finally:
        model.train(was_training)
    return torch.cat(out)


def _optimizer(model: torch.nn.Module, lr: float) -> torch.optim.Optimizer:
    """AdamW: weight decay 1e-2 on weights, none on biases."""
    weights = [p for p in model.parameters() if p.ndim > 1]
    biases = [p for p in model.parameters() if p.ndim <= 1]
    groups = [{"params": weights, "weight_decay": 1e-2}, {"params": biases, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr)


def _new_state(spec: ModelSpec, config: TrainConfig, device) -> _State:
    model = build_model(spec.arch, spec.seed).to(device)
    stopper = EarlyStopper(config.patience, config.min_epochs)
    return _State(spec, model, _optimizer(model, config.lr), stopper, ModelResult(model))


def _train_epoch(s: _State, data: Split, perm, flip, std, scale, lam_value, batch_size, shuffle_seed=0):
    """One pass over data in perm order with the sector-reflection flags; mean (total, task, kl)."""
    s.model.train()
    sums = torch.zeros(3, device=data.x.device)
    supervised = s.spec.loss != "task"
    if s.spec.loss == "task_kl_shuffled":
        data = dataclasses.replace(data, importance=shuffled_importance(data, shuffle_seed))
    n_c = s.model.n_c
    for i in range(0, len(perm), batch_size):
        idx = perm[i : i + batch_size]
        batch = reflect(data.index(idx), flip[idx])
        counts = torch.where(flip[idx.to(flip.device)][:, None, None], n_c.flip(0), n_c)
        parts = s.model.maps(*model_inputs(batch), counts)
        out = total_loss(parts, std.apply(batch.y), batch, scale, lam_value, supervised)
        s.optimizer.zero_grad(set_to_none=True)
        out[0].backward()
        torch.nn.utils.clip_grad_norm_(s.model.parameters(), 1.0)
        s.optimizer.step()
        sums += torch.stack([o.detach() for o in out]) * len(idx)
    return (sums / len(perm)).tolist()


def _val_task(model, val: Split, std, scale) -> tuple[float, list[float]]:
    z, t = predict_z(model, val), std.apply(val.y)
    return task_loss(z, t, val.baseline, scale).item(), r2(z, t)


def _save(s: _State, run_dir: Path, epoch: int, val_loss: float) -> None:
    s.best_state = {k: v.detach().clone() for k, v in s.model.state_dict().items()}
    torch.save(s.best_state, run_dir / f"best_{s.spec.name}.pt")
    s.result.best_epoch, s.result.best_val = epoch, val_loss


def _flips(config: TrainConfig, epoch: int, n: int) -> torch.Tensor:
    """Per-row reflection flags, the same for every model: p = 0.5, seeded by (seed, epoch)."""
    gen = torch.Generator().manual_seed(config.seed * 100_003 + epoch + 50_021)
    return torch.rand(n, generator=gen) < 0.5


def _run_model_epoch(s, data, perm, flip, std, scale, val, config, epoch, run_dir) -> None:
    lam_value = lam(epoch)
    total, task, kl = _train_epoch(
        s, data, perm, flip, std, scale, lam_value, config.batch_size, config.seed * 1000 + epoch
    )
    val_loss, val_r2 = _val_task(s.model, val, std, scale)
    train_r2 = r2(predict_z(s.model, data), std.apply(data.y))
    entry = {
        "epoch": epoch,
        "train_loss": total,
        "task_loss": task,
        "kl": kl,
        "lam": lam_value if s.spec.loss != "task" else 0.0,
        "val_loss": val_loss,
        "val_r2": val_r2,
        "train_r2": train_r2,
    }
    s.result.history.append(entry)
    if s.stopper.update(val_loss, epoch):
        _save(s, run_dir, epoch, val_loss)
    if s.stopper.stopped:
        s.stop_epoch = epoch
    (run_dir / f"history_{s.spec.name}.json").write_text(json.dumps(s.result.history, indent=1))
    print(
        f"{s.spec.name} epoch {epoch:2d} train {total:.4f} task {task:.4f} kl {kl:.4f} "
        f"val {val_loss:.4f} (best {s.result.best_val:.4f} @ {s.result.best_epoch})",
        flush=True,
    )


def run(config: TrainConfig, data_dir, run_dir, models: list[ModelSpec], device="cpu"):
    """Train all models epoch by epoch; returns best-weight models and histories by name."""
    torch.set_num_threads(2)
    dev = torch.device(device)
    data_dir, run_dir = Path(data_dir), Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if any(run_dir.iterdir()):
        raise FileExistsError(f"{run_dir} is not empty: training writes to a new folder")
    fixed, val = (load_split(data_dir / name).to(dev) for name in ("epoch_000.npz", "val.npz"))
    check_disjoint({"train": fixed, "val": val})
    std = Standardizer.fit(fixed.y).to(dev)
    scale = omega_scale(fixed.baseline)
    (run_dir / "standardizer.json").write_text(json.dumps(std.to_dict() | {"omega_scale": scale}))
    states = [_new_state(spec, config, dev) for spec in models]
    for s in states:  # the untrained network (the baseline) is a candidate: epoch -1
        _save(s, run_dir, -1, _val_task(s.model, val, std, scale)[0])
        s.stopper.update(s.result.best_val, -1)
    for epoch in range(config.max_epochs):
        active = [s for s in states if not s.stopper.stopped]
        if not active:
            break
        refreshed = None
        if any(s.spec.data == "refreshed" for s in active):
            refreshed = load_split(data_dir / f"epoch_{epoch:03d}.npz").to(dev)
            check_disjoint({"train": refreshed, "val": val})
            if len(refreshed) != len(fixed):
                raise ValueError(f"epoch {epoch} has {len(refreshed)} rows, epoch 0 has {len(fixed)}")
        gen = torch.Generator().manual_seed(config.seed * 100_003 + epoch)
        perm = torch.randperm(len(fixed), generator=gen)
        flip = _flips(config, epoch, len(fixed)).to(dev)
        for s in active:
            data = fixed if s.spec.data == "fixed" else refreshed
            _run_model_epoch(s, data, perm, flip, std, scale, val, config, epoch, run_dir)
    selection = {
        s.spec.name: {
            "best_epoch": s.result.best_epoch,
            "val_loss": s.result.best_val,
            "stop_epoch": s.stop_epoch,
        }
        for s in states
    }
    (run_dir / "selection.json").write_text(json.dumps(selection, indent=1))
    for s in states:
        s.model.load_state_dict(s.best_state)
    return {s.spec.name: s.result for s in states}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    config, specs = load_config(args.config)
    run(config, args.data_dir, args.run_dir, specs, args.device)


if __name__ == "__main__":
    main()
