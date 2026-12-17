# Reproduction

## Requirements

- Git, and Python 3.11 or later. The recorded results used Python 3.12.3.
- No GPU.
- Node.js 20 or later, only for two optional steps: generating the Part B templates again, and the comparison methods
  that use TEM-view. The recorded templates used 24.15.0.

## Steps

```bash
git clone https://github.com/uhVrtTGtm02/hackathon-ai-microscopy-Pds_Jena_TEM.git tem-inverse-modeling
cd tem-inverse-modeling
python3 -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt -e .

python scripts/prepare_data.py                     # organizer kit, checked against 93 hashes

DATA=external/kit/challenges/03-analysis-ground-truth/data
python scripts/predict_all.py --data $DATA --output results/predictions.csv && \
python scripts/validate_predictions.py results/predictions.csv --data $DATA \
    --reference results/frozen/predictions.csv
```

Add `--diagnostics runs/part_b_diagnostics.csv` to `predict_all.py` to keep every Part B diagnostic field. If you
already have the kit on disk, pass `--kit PATH` to `prepare_data.py`.

### One part alone

The commands are in the two guides: [part_a/README.md](../part_a/README.md) and [part_b/README.md](../part_b/README.md).
`part_b/run.py` writes three columns and about 75 MB of figures. Its packages are pinned in
`part_b/requirements.txt` for use without this repository. It gave the same 32 values with those versions and with ours.
To run the submitted Part B module alone, in the six-column format and without figures:

```bash
python -m tem_inverse.predict --part b --data $DATA --output runs/part_b.csv
```

### Generate the templates again

The combined run and `part_b/run.py` read the 15 reference patterns from `part_b/templates.npz`. The combined run
checks their hashes. To generate them from the simulator and use the result:

```bash
python scripts/prepare_assets.py                   # TEM-view at the pinned commit, needs Node.js
python scripts/predict_all.py --data $DATA --output runs/predictions.csv --templates assets/templates
```

`prepare_assets.py` stops if a pattern differs from the recorded hash. Pass `--temview PATH` to use an
existing checkout.

## What to expect

With the versions in `requirements.txt` the output file was byte-identical to the frozen one in every
run we made, all on one Linux x86-64 machine. Other versions of NumPy or SciPy, or another processor, can change the last
digits. `validate_predictions.py` accepts differences up to 1e-6 nm, 1e-6 degrees and 1e-9 Å. The
scoring tolerances are 5 nm (defocus), 3 nm (astigmatism), 10 degrees and 0.02 Å, so differences of that
size cannot change a score. Larger differences need an explanation.

The submission commands exit with an error and write no file if an estimate is missing, not finite or outside
the ranges stated by the organizers. They do not replace such a value.

Two parts of the frozen methods do replace an intermediate result. P* limits defocus to the stated range
of -150 to -20 nm, so a value exactly at either end means that the limit was reached. None of the 60 challenge
cases is at the limit. Part B switches from the template fit to the reflection geometry if the template
fit fails its checks, and then always flags the pattern. This did not happen for the 32 challenge patterns.

The organizer reference fit is written as it comes. Four of its 60 results lie outside the stated ranges.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

Tests that need the organizer data, PyTorch or the exit-wave inputs are skipped with a message if those are absent.

## Optional comparisons

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build, enough for inference
pip install -e ".[ml]"
python scripts/predict_research.py --method residual-cnn --data $DATA --output runs/residual_cnn.csv
python scripts/predict_research.py --method direct-cnn --data $DATA --output runs/direct_cnn.csv
python scripts/predict_research.py --method robust --data $DATA --output runs/robust.csv

python scripts/prepare_assets.py                   # inputs of the next two, needs Node.js
python experiments/reference_ctf/run.py --help     # organizer reference fit, needs Node.js
python experiments/exit_wave/run.py --help         # known-specimen fit

OPENBLAS_NUM_THREADS=1 python part_b/train_optional.py    # Part B ring classifiers, needs part_b/data

python scripts/summarize_results.py                # recomputes the result tables from results/metrics
python scripts/make_figures.py --data $DATA         # redraws results/figures, needs .[dev]
```
