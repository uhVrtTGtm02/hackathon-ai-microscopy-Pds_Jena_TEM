# Residual CNN: training code

Training code of the pilot study of residual CNNs (M3 to M6 and two controls). It documents how
`models/best_M6.pt` was trained. The published checkpoint is used by `src/tem_inverse/ml/residual_cnn.py`.
The network itself lives there too, so training and inference share one definition.

## What is published, and what is not

| File | Content |
|---|---|
| `data.py` | loading and checks of the arrays, sector reflection (augmentation), target scaling, shuffled-map control |
| `losses.py` | task loss, attention KL loss, its schedule, R2 |
| `train.py` | training loop with early stopping, for several models in lockstep |
| `config.json` | the pilot settings: six models, 40 epochs at most, batch 32, learning rate 1e-3, seed 0 |

**Not published: the specimen generator.** The simulator that produced the training and validation
arrays also defines the evaluation specimens that are kept apart from this repository. Publishing it
would allow those to be rebuilt. To train, you need your own arrays in the format below. The pilot
data are not published either.

## Data format

Folder `DIR` with `epoch_000.npz`, `epoch_001.npz`, ... (as many as `max_epochs`, all with the same number of rows) and `val.npz`. Each file holds:

| Key | Type and shape | Meaning |
|---|---|---|
| `X` | float32 [N, 6, 48, 89] | the features of `tem_inverse.part_a.features` (observed log amplitude, template, residual, scaled radius, cos 2phi, sin 2phi) |
| `baseline` | float32 [N, 3] | the robust fit (f, u, v) in nm, with the focus calibration already inside |
| `y` | float32 [N, 3] | true (f, u, v) minus `baseline`, in nm |
| `importance` | float32 [N, 3, 48, 89] | sensitivity map for f, u and v, used only as a training target for the attention |
| `layout_id` | int [N] | specimen of each row. Training and validation must not share one |
| `case_id` | str [N] | unique name. For the shuffled control, rows of one setting end in `-K<draw>` |
| `valid_mask` | bool [N, 48, 89] or [48, 89] | True where a polar cell holds at least one Fourier pixel |

The pilot's `importance` was, per cell, the root of the mean over pixels of the squared shot-noise-normalised change of the expected log amplitude for a 1 nm change of the parameter, computed from noise-free renders at plus and minus 1 nm. It measures shot noise only.

## Run

```
pip install -e .[ml]
python experiments/residual_cnn/train.py --config experiments/residual_cnn/config.json --data-dir DIR --run-dir RUNS
```

It writes `best_<name>.pt` (best validation checkpoint), `history_<name>.json`, `standardizer.json`
and `selection.json`. The standardizer is fitted on the targets of epoch 0 only.

## What the loop does

- Models in `config.json`: M3 (uniform attention, fixed data), M4 (uniform, refreshed data), M5 (learned attention), M5_radial (attention that depends on radius only), M6 (learned attention plus KL supervision) and M6_shufsup (KL supervision with the maps of other settings of the same specimen).
- Every epoch has one random batch order and one set of reflection flags, shared by all models. Reflection mirrors the sectors, so v changes sign (probability 0.5 per row).
- Loss: 0.5 Huber on the standardised defocus error plus a weight times Huber on the astigmatism error. The weight is larger when the baseline amplitude is small. M6 adds a KL term with weight 0.1 until epoch index 4, falling linearly to zero at index 15.
- AdamW, learning rate 1e-3, weight decay 1e-2 on weights only, gradient clipping at 1.0.
- The untrained network is a candidate (epoch -1). Early stopping on the validation task loss: patience 5, counted from epoch index 10.

## Differences from the pilot script

The numerical code (losses, reflection, optimiser, batch order, early stopping) is the pilot's.
Three checks are new. A validity mask without a usable cell is rejected, training needs an empty run
folder, and the shuffled control groups settings by specimen number as well as by name. The pilot's
names already contained the specimen number, so the last change would not have altered its control.
The orchestration is simplified. The pilot generated epoch files on demand in a background process
with file locks, read a YAML config, kept an extra checkpoint at an equal number of epochs for
every model, and ran a positive-control fit. None of that is here. Models that have stopped are
not trained further, which leaves their best checkpoint as it was. The role `eval` and the guard
against reserved specimen numbers were removed from `data.py`.

`tests/test_ml.py` runs this code on random arrays for one epoch of two steps on a CPU. That test
checks that the code runs and writes loadable checkpoints. It reproduces no result.
