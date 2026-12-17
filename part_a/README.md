# Part A: defocus and astigmatism from one image

We fit the contrast transfer function to the power spectrum of each image. A robust fit (M1) gives a first answer,
and a joint fit of optics, background and ring contrast (P*) refines it. P* is what we submitted. It needs no training.

## Reproduce our predictions

The file to run is `run.py`. After the installation and `prepare_data.py` steps of the [main README](../README.md),
from the root of the repository:

```bash
DATA=external/kit/challenges/03-analysis-ground-truth/data
python part_a/run.py --data $DATA --output runs/part_a.csv && \
python scripts/validate_predictions.py runs/part_a.csv --part a --data $DATA \
    --reference results/frozen/predictions.csv
```

The first command writes the 60 lens rows in about 20 seconds. The second compares them with the submitted values. The
largest differences should be below 10⁻⁶ nm and 10⁻⁶ degrees.

## Read the method

The code is in [`src/tem_inverse/part_a`](../src/tem_inverse/part_a), because the combined run, the tests and the
neural networks use the same files. In reading order:

| File | Content |
|---|---|
| [`__init__.py`](../src/tem_inverse/part_a/__init__.py) | `estimate(image)`: input checks, then M1, P* and the conversion to defocus, astigmatism and axis |
| [`ctf_physics.py`](../src/tem_inverse/part_a/ctf_physics.py) | phase of the lens, sampled frequencies, log spectrum, averaging over sectors and radii |
| [`ctf_fit.py`](../src/tem_inverse/part_a/ctf_fit.py) | grid search and local refinement of the ring pattern |
| [`weighting.py`](../src/tem_inverse/part_a/weighting.py) | lower weight for outliers and for the two gold reflections |
| [`estimator.py`](../src/tem_inverse/part_a/estimator.py) | M1: the two passes of the fit and the input array of P* |
| [`refinement.py`](../src/tem_inverse/part_a/refinement.py) | P*: joint fit with background and ring contrast |

The equations are in [docs/methodology.md](../docs/methodology.md), the settings in
[`part_a.json`](../src/tem_inverse/configs/part_a.json).

## Methods we compared

None of these is part of the submission.

| Method | Run | Needs |
|---|---|---|
| Robust CTF fit (M1) | `python scripts/predict_research.py --method robust` | |
| Residual CNN (M6) | `python scripts/predict_research.py --method residual-cnn` | PyTorch |
| Direct CNN | `python scripts/predict_research.py --method direct-cnn` | PyTorch |
| Organizer reference fit (M0) | `python experiments/reference_ctf/run.py` | Node.js, `scripts/prepare_assets.py` |
| Exit-wave fit | `python experiments/exit_wave/run.py` | Node.js, `scripts/prepare_assets.py` |

All of them take the data folder with `--data`. [docs/reproduction.md](../docs/reproduction.md) has the full commands. The
scores of all methods on our own simulations are in the [main README](../README.md#results-on-our-own-simulations).
