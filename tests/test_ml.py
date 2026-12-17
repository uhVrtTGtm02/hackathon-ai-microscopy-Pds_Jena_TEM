"""Comparison models: parity with the frozen predictions, checkpoint checks and the training smoke test."""

import importlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tem_inverse import part_a  # noqa: E402
from tem_inverse.io import load_array, read_cases, read_predictions  # noqa: E402
from tem_inverse.ml import checkpoints, direct_cnn, residual_cnn  # noqa: E402
from tem_inverse.validation import largest_differences  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# float32 outputs of size up to 150 nm have a spacing of 1.5e-5. A few spacings of room cover other
# CPUs and batch sizes and stay far below the 3 nm and 10 degree score scales. The axis error is
# larger than the amplitude error by 1 / A radians, which is below 1e-3 degrees for A >= 0.1 nm.
NM, DEG = 1e-4, 1e-3


@pytest.fixture(scope="module")
def ctf_cases(data_dir):
    return [c for c in read_cases(data_dir) if c["part"] == "ctf"]


@pytest.fixture(scope="module")
def features(data_dir, ctf_cases):
    return [part_a.features(load_array(data_dir, c)) for c in ctf_cases]


def _rows(cases, lens):
    return [
        {"case": c["case"], "specimen": "", **e._asdict(), "a_A": ""}
        for c, e in zip(cases, lens, strict=True)
    ]


def _assert_close(rows, frozen_dir, name):
    worst = largest_differences(rows, read_predictions(frozen_dir / name))
    assert worst["defocus_nm"] <= NM and worst["astigmatism_nm"] <= NM, worst
    assert worst["astigmatism_deg"] <= DEG, worst
    return worst


def test_residual_cnn_reproduces_the_frozen_predictions(ctf_cases, features, frozen_dir):
    x, baseline = zip(*features, strict=True)
    lens = [p.lens for p in residual_cnn.predict_batch(np.stack(x), np.stack(baseline))]
    _assert_close(_rows(ctf_cases, lens), frozen_dir, "part_a_M6.csv")


def test_residual_cnn_one_image_at_a_time_gives_the_same(ctf_cases, features, frozen_dir):
    lens = [residual_cnn.predict(*f).lens for f in features[:6]]
    frozen = read_predictions(frozen_dir / "part_a_M6.csv")[:6]
    worst = largest_differences(_rows(ctf_cases[:6], lens), frozen)
    assert worst["defocus_nm"] <= NM and worst["astigmatism_nm"] <= NM and worst["astigmatism_deg"] <= DEG


def test_attention_maps_are_distributions_over_the_valid_cells(features):
    prediction = residual_cnn.predict(*features[0])
    assert prediction.attention.shape == (2, 48, 89)
    assert np.allclose(prediction.attention.sum((1, 2)), 1, atol=1e-5)
    assert (prediction.attention[:, ~part_a.estimator.valid_mask()] == 0).all()


def test_residual_cnn_reads_three_of_the_six_channels_and_the_angles_only_in_pooling(features):
    """The first convolution takes 5 maps: residual, template, radius, sin psi, cos psi."""
    net, _ = residual_cnn._load(None)
    assert net.c1.conv.in_channels == 5
    assert sum(p.numel() for p in net.parameters()) == 8996
    x, baseline = (np.stack(v) for v in zip(*features[:2], strict=True))
    base = residual_cnn.predict_batch(x, baseline)
    unused = x.copy()
    unused[:, [0, 4, 5]] = 123.0  # observed amplitude, cos 2phi, sin 2phi of the stored input
    same = residual_cnn.predict_batch(unused, baseline)
    assert [p.lens for p in same] == [p.lens for p in base]
    used = x.copy()
    used[:, 2] += 0.5  # the residual
    assert [p.lens for p in residual_cnn.predict_batch(used, baseline)] != [p.lens for p in base]


def test_direct_cnn_reproduces_the_frozen_predictions(data_dir, ctf_cases, frozen_dir):
    images = np.stack([load_array(data_dir, c) for c in ctf_cases])
    _assert_close(_rows(ctf_cases, direct_cnn.predict(images)), frozen_dir, "part_a_direct_cnn.csv")


def test_direct_cnn_size_and_input_check():
    net, mean, std = direct_cnn._load(None)
    assert sum(p.numel() for p in net.parameters()) == 1_642_659
    assert mean.shape == std.shape == (224, 112)
    with pytest.raises(ValueError, match="images must be"):
        direct_cnn.predict_raw(np.zeros((1, 10, 10)))


def test_a_changed_model_file_is_refused(tmp_path):
    for name in checkpoints.SHA256:
        shutil.copy(checkpoints.MODELS_DIR / name, tmp_path / name)
    assert checkpoints.checked_path("standardizer.json", tmp_path).is_file()
    (tmp_path / "standardizer.json").write_text('{"mean": [0, 0, 0], "std": [1, 1, 1]}')
    with pytest.raises(ValueError, match="SHA-256"):
        checkpoints.checked_path("standardizer.json", tmp_path)
    (tmp_path / "best_M6.pt").unlink()
    with pytest.raises(FileNotFoundError):
        checkpoints.checked_path("best_M6.pt", tmp_path)


def test_script_writes_the_same_rows(data_dir, frozen_dir, tmp_path):
    spec = importlib.util.spec_from_file_location(
        "predict_research", ROOT / "scripts" / "predict_research.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    out = tmp_path / "direct.csv"
    assert script.main(["--method", "direct-cnn", "--data", str(data_dir), "--output", str(out)]) == 0
    worst = largest_differences(read_predictions(out), read_predictions(frozen_dir / "part_a_direct_cnn.csv"))
    assert max(worst["defocus_nm"], worst["astigmatism_nm"]) <= NM and worst["astigmatism_deg"] <= DEG
    assert "none of these methods is the submission" in " ".join(script.__doc__.split()).lower()


# Training code of the pilot run: a smoke test on random arrays, one epoch of two steps.


@pytest.fixture
def training(monkeypatch):
    folder = ROOT / "experiments" / "residual_cnn"
    monkeypatch.syspath_prepend(str(folder))
    names = ("data", "losses", "train")
    saved = {n: sys.modules.pop(n, None) for n in names}
    yield importlib.import_module("train")
    for n in names:
        sys.modules.pop(n, None)
        if saved[n] is not None:
            sys.modules[n] = saved[n]


def _write_split(path, rng, layouts, rows):
    n = len(layouts) * rows
    np.savez(
        path,
        X=rng.normal(size=(n, 6, 48, 89)).astype(np.float32),
        baseline=np.c_[rng.uniform(-120, -40, n), rng.normal(0, 5, (n, 2))].astype(np.float32),
        layout_id=np.repeat(layouts, rows).astype(np.int64),
        case_id=np.array([f"c{layouts[0]}-{i}-K0" for i in range(n)]),
        valid_mask=part_a.estimator.valid_mask(),
        y=rng.normal(0, 1, (n, 3)).astype(np.float32),
        importance=rng.uniform(0, 1, (n, 3, 48, 89)).astype(np.float32),
    )


def test_published_training_loop_runs_on_random_arrays(training, tmp_path):
    rng = np.random.default_rng(0)
    _write_split(tmp_path / "epoch_000.npz", rng, [1, 2], 4)
    _write_split(tmp_path / "val.npz", rng, [3], 4)
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "max_epochs": 1,
                "batch_size": 4,
                "models": [
                    {"name": "A", "arch": "full", "data": "fixed", "loss": "task_kl"},
                ],
            }
        )
    )
    cfg, specs = training.load_config(config)
    results = training.run(cfg, tmp_path, tmp_path / "run", specs)
    history = results["A"].history
    assert len(history) == 1 and np.isfinite(history[0]["train_loss"]) and np.isfinite(history[0]["val_loss"])
    best = torch.load(tmp_path / "run" / "best_A.pt", weights_only=True)
    residual_cnn.ResidualCNN("full").load_state_dict(best)
    assert set(json.loads((tmp_path / "run" / "selection.json").read_text())) == {"A"}


def test_the_network_removes_the_same_focus_offset():
    assert residual_cnn.FOCUS_CALIBRATION_NM == part_a.PART_A["focus_offset_nm"]


def test_shuffled_supervision_stays_inside_one_specimen(training):
    n = 4
    data = sys.modules["data"]
    rows = torch.arange(n, dtype=torch.float32)[:, None, None, None].expand(n, 3, 48, 89)
    split = data.Split(
        x=torch.zeros(n, 6, 48, 89),
        baseline=torch.zeros(n, 3),
        valid_mask=torch.ones(n, 48, 89, dtype=torch.bool),
        layout_id=torch.tensor([1, 1, 2, 2]),
        case_id=np.array(["A-K0", "B-K0", "A-K1", "B-K1"]),
        y=torch.zeros(n, 3),
        importance=rows,
    )
    assert data.shuffled_importance(split, 0)[:, 0, 0, 0].tolist() == [1, 0, 3, 2]


@pytest.mark.parametrize("cells", [[], [(5, 0)]])
def test_a_mask_without_usable_cells_is_rejected(training, cells):
    """Cell (5, 0) holds no Fourier pixel, so it carries no weight."""
    mask = np.zeros((1, 48, 89), bool)
    for cell in cells:
        mask[0][cell] = True
    with pytest.raises(ValueError, match="valid cells"):
        sys.modules["data"]._mask(mask, 1)


def test_training_refuses_a_folder_that_holds_files(training, tmp_path):
    with pytest.raises(FileExistsError):
        training.run(training.TrainConfig(), tmp_path, ROOT / "models", [])


def test_direct_cnn_loss_is_zero_at_the_truth_and_grows_with_error():
    folder = ROOT / "experiments" / "direct_cnn"
    spec = importlib.util.spec_from_file_location("direct_loss", folder / "loss.py")
    loss = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loss)
    truth = torch.tensor([[-80.0, 6.0, 0.0], [-60.0, 0.0, 12.0]])
    assert loss.tolerance_loss(truth, truth).item() == 0
    shifted = truth + torch.tensor([5.0, 0.0, 0.0])
    assert loss.tolerance_loss(shifted, truth).item() > 0
