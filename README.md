# Physics-Guided Inverse Modeling and Measurement Reliability in TEM

Given one simulated electron microscope image, what were the lens settings? Given one diffraction
pattern, which crystal is it and how large is its unit cell? This repository holds our entry for
[Challenge 3](https://github.com/Advanced-EM/TEM-view-hackathon-2026/tree/main/challenges/03-analysis-ground-truth)
of the TEM-view track at the Machine Learning for Microscopy Hackathon 3 (December 2026). It contains
the two estimators behind our predictions, the methods we compared them with, and the checks we
used to decide when a result should not be trusted.

The submission uses no trained network. Part A is a joint fit of the contrast transfer function that we
call P*. Part B compares the pattern with simulated references and checks the answer against the
geometry of the reflections. We also trained two neural networks for Part A and a small graph network for
Part B. They are included as comparisons.

All scores below come from images and patterns that we simulated ourselves. The organizers hold the
answers for the 92 challenge cases, so we do not know our score on them.

## Which file to run

| To reproduce | Run | Guide |
|---|---|---|
| Part A: defocus and astigmatism of the 60 images | `part_a/run.py` | [part_a/README.md](part_a/README.md) |
| Part B: material and lattice parameter of the 32 diffraction patterns | `part_b/run.py` | [part_b/README.md](part_b/README.md) |
| Both parts in one file, as submitted | `scripts/predict_all.py` | [docs/reproduction.md](docs/reproduction.md) |

We also have a [report (PDF, 4 pages)](report/Report_combined.pdf) and a [video (4 minutes)](video/Combined.mp4). Their folders,
[report](report/README.md) and [video](video/README.md), explain how the method names there match the code.

## Quick start

You need Git and Python 3.11 or later. A GPU is not needed. The commands are for a Linux, macOS or WSL shell. We
have only run them on Linux under WSL2.

```bash
git clone https://github.com/uhVrtTGtm02/hackathon-ai-microscopy-Pds_Jena_TEM.git tem-inverse-modeling
cd tem-inverse-modeling
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt -e .
python scripts/prepare_data.py      # downloads the organizer kit and checks 93 files
DATA=external/kit/challenges/03-analysis-ground-truth/data
```

Part A writes the 60 lens rows to `runs/part_a.csv`:

```bash
python part_a/run.py --data $DATA --output runs/part_a.csv
```

Part B reads the data from its own folder. It writes the 32 materials and lattice parameters, with figures for every
pattern, to a new folder under `part_b/results`:

```bash
mkdir -p part_b/data && cp -R external/kit/challenges/03-analysis-ground-truth/data/. part_b/data/ && \
python part_b/run.py
```

Both parts together give the 92 rows that we submitted. The second command checks the format and compares the
file with the predictions we froze earlier. The differences should be zero or close to it:

```bash
python scripts/predict_all.py --data $DATA --output results/predictions.csv && \
python scripts/validate_predictions.py results/predictions.csv --data $DATA \
    --reference results/frozen/predictions.csv
```

The repository already contains our `results/predictions.csv`, so look for the line "wrote 92 rows" to be sure that
yours replaced it. The same check for one part alone is in the two guides.

## The two tasks

Part A has 60 images of gold particles on carbon, at 50, 200 and 1000 electrons per pixel and without
noise. The rings in the power spectrum depend on defocus. Astigmatism makes them elliptical or, close to
focus, splits them. The task is to report the mean defocus, the astigmatism and its axis.

![Image, power spectrum and fitted rings](results/figures/task_part_a.png)

*Challenge image ctf-045, its log power spectrum, and the same spectrum with the minima predicted by P\*
in cyan. The bright spots are gold lattice reflections. They are not part of the ring pattern.*

Part B has 32 diffraction patterns of gold, silicon or strontium titanate at five camera lengths. The
task is to name the material and report its cubic lattice parameter.

![Diffraction patterns](results/figures/task_part_b.png)

*Three noise-free challenge patterns on a log scale. The material names are our predictions.*

## Part A: joint CTF refinement (P*)

Twice the phase shift of the lens at spatial frequency *q* and azimuth *φ* is

$$\psi = 20\pi\lambda q^2\,(f + u\cos 2\varphi + v\sin 2\varphi) + \pi C_s\lambda^3 q^4,
\qquad u = A\cos 2\theta,\; v = A\sin 2\theta,$$

with defocus *f* and astigmatism *A* in nm, lengths otherwise in Å, and negative *f* for underfocus.
Turning the axis *θ* by 180° changes nothing, so we fit *u* and *v* and convert to an angle at the end.

1. A robust fit (M1) matches −cos *ψ* to the log amplitude of the spectrum. It starts from 6,698 grid
   points, refines up to three of them, then repeats the fit with weights that reduce outliers and the
   two frequency bands where gold reflects.
2. P* starts from M1 and averages the spectrum over 48 angular sectors and 89 radii. It then fits *f*, *u*
   and *v* together with a smooth background (12 coefficients) and a ring contrast that varies with
   frequency (7 coefficients), under a loss that limits the influence of outliers.

The angle *θ* is the direction in which the defocus is *f* + *A*, the least underfocused one.

The fitted defocus has a nearly constant bias on this simulator, so 1.15 nm is added once at the end and the
result is limited to the challenge range of −150 to −20 nm. We chose 1.15 nm on two simulated scenes, one of them
the gold specimen that the challenge images show, and kept it after four other specimens gave 1.10 to 1.12 nm. Those four
are not among the eight validation specimens below. The correction matters: without it P* would score 94.32 instead
of 99.41 in that validation. It should not be carried over to another microscope.

## Part B: guarded diffraction estimator

The pattern is centred and compared with one reference per material at the same camera length. The best
match gives the material. Scaling the reference until it fits gives the lattice parameter. This answer is accepted
only if the correlation exceeds 0.78, the lead over the second material exceeds 0.09, and the lattice
parameter lies within 0.025 Å of the reference value.

Two other measurements run on every pattern. One matches the radii of the diffraction rings and the angles
between their spots to the allowed reflections. The other measures the distance between opposite
spots, which does not depend on the exact beam centre. They replace the first answer if it is rejected, and a pattern is flagged
for review if the three disagree or if too few reflections are visible.

All 32 challenge patterns passed the gate, and 7 were flagged. Five of those are the ones
at the longest camera length, where few reflections reach the detector. Equations and thresholds for both parts are in
[docs/methodology.md](docs/methodology.md).

## Neural networks we compared

The residual CNN (M6) corrects the M1 result. Its feature array has six channels on the polar grid: log
amplitude, fitted template, residual, scaled radius, cos 2*φ* and sin 2*φ*. The first convolution reads
five maps: residual, template, radius, and the sine and cosine of *ψ*, which the network computes from the M1
result. Convolutions wrap around in angle. Two attention maps, one for defocus and one for
astigmatism, weight the local corrections, and the astigmatism correction is projected on cos 2*φ* and
sin 2*φ*. The network has 8,996 parameters and was trained on images with 50 counts per pixel. An extra loss pulled
its attention toward the frequencies that respond most to each parameter. In a separate pilot
with 256 images at 50 counts, a control trained with the maps of other settings scored 99.09 and so did M6, so we saw no
benefit from that loss. The control is not part of the result files here.

The direct CNN has 1.6 million parameters. It maps the log Fourier amplitude of an image to *f*, *u* and
*v* without any fit, and was trained for 40 passes over 20,000 simulated images with fresh noise in each pass.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build, much smaller on Linux
pip install -e ".[ml]"
python scripts/predict_research.py --method residual-cnn --data $DATA --output runs/residual_cnn.csv
```

Both checkpoints are in [models](models/README.md). The training code and settings are in
[experiments](experiments/README.md). Training the networks again needs new simulated data, because we did
not publish the specimen generator. It also defines specimens reserved for a later blind test.

For Part B we tested whether the angles between spots on different rings help to name the material. Three small classifiers saw the
ring radii alone, then the angular correlations within each ring, then also those between rings. They
tied, with 360 of 360 correct on simulated images and 299 of 300 on generated profiles, so this test showed no benefit from the extra
connections. `part_b/train_optional.py` repeats it in about a minute.

## Results on our own simulations

Scores follow the [published formula](https://github.com/Advanced-EM/TEM-view-hackathon-2026/blob/main/challenges/03-analysis-ground-truth/score_analysis.py),
with 100 for a perfect answer. `python scripts/summarize_results.py` recomputes the tables in this section
from the files in `results/metrics`.

### Part A

256 images: 8 specimens with 8 optical settings each, at 4 dose conditions.

| Method | Score | Defocus MAE (nm) | Astigmatism MAE (nm) | Axis MAE (°) |
|---|---:|---:|---:|---:|
| Organizer reference fit (M0) | 78.54 | 5.089 | 1.400 | 4.519 |
| Organizer reference fit, defocus + 1.15 nm | 82.95 | 4.129 | 1.400 | 4.519 |
| Direct CNN | 95.37 | 0.387 | 0.392 | 0.745 |
| Robust CTF fit (M1) | 98.90 | 0.128 | 0.192 | 0.362 |
| Residual CNN (M6) | 99.29 | 0.104 | 0.126 | 0.340 |
| Joint CTF refinement (P*) | 99.41 | 0.104 | 0.140 | 0.266 |

The second row gives the organizer fit the same defocus correction that M1, M6 and P* use. It was not designed
for that, but the comparison is fairer.

P* scores 0.51 points above M1 (95% interval 0.31 to 0.77, from resampling the eight specimens). Its lead
over the residual CNN is 0.12 points with an interval of −0.10 to 0.30, so these data do not
separate the two. We submitted P* because it needs no training.

![Score by dose](results/figures/part_a_scores.png)

*Mean score by dose. The right panel enlarges the three best methods on a range of one
point. The gap between P\* and M6 there is within the uncertainty given above.*

A second physics method, the exit-wave fit in `experiments/exit_wave`, scored 97.92 on the same images. It
assumes the exact simulated specimen. Its own check accepts that assumption for all 60 challenge images and for none
of these 256, so the score reflects its fallback, a ring fit with its own defocus correction of 1.12 nm (93.10 without it).

### Part B

240 patterns: 3 materials, 4 stage positions, 5 camera lengths, 4 dose conditions.

| Quantity | Result |
|---|---:|
| Correct material | 240 of 240 |
| Lattice parameter MAE | 0.00716 Å |
| Mean score | 94.02 |
| Errors of 0.02 Å or more | 12 |
| Of these, flagged for review | 12 |
| Patterns flagged in total | 136 of 240 |

The flags look better in this table than they are. The template answer was rejected for 102 patterns, and
every such pattern is flagged automatically. All 12 large errors are among those 102. They come from one stage position and three
combinations of material and camera length (1500 or 2000 mm), each repeated at four doses. Only 12 of the 136 flags
point to a large error, so a flag means weak evidence and does not say which answer is wrong. On this set the crystals have
their nominal lattice parameters, so quoting the textbook value for the recognized material would score 100. The
fit is only worth having when the lattice differs. In a small check with heated crystals the textbook value scored
75.80 and the fit 93.85 (12 noise-free patterns at one of the four stage positions).

![Error by camera length](results/figures/part_b_camera_length.png)

*Absolute lattice error. The red line marks 0.02 Å. Errors below 10⁻⁵ Å are drawn at 10⁻⁵ Å.*

## Sensitivity and uncertainty

`tem_inverse.uncertainty` estimates how strongly one image constrains each parameter at the P* solution, after allowing for
the background and contrast terms. Ranking the 256 images by this scale works
for the astigmatism axis: the mean error is 0.266° for all images and 0.105° for the half ranked most
certain. Ranking by the fitted astigmatism alone does as well (0.104°), because the axis is poorly
defined when the astigmatism is small. The ranking was weak for defocus and inconclusive for the
astigmatism amplitude. The scale is a ranking and not an error bar.

![Axis error against retained fraction](results/figures/uncertainty_retention.png)

*Mean axis error of the images that remain when the least certain ones are left out.*

## Limitations

- Everything here is simulated. We have not tested real micrographs.
- The eight Part A specimens were also used while we developed the methods, so this is not a blind test.
- Part A expects gold on carbon at 200 kV with the challenge's aberration and pixel size. Part B expects
  the three challenge crystals in their native orientation at 200 kV. Other calibrations are rejected, except that
  `part_b/run.py` does not check the voltage.
- The public diffraction patterns look like our references, because both come from the same simulated
  scenes. The eight noise-free patterns match a reference exactly. Good agreement on them says little about new specimens.

The full list is in [docs/limitations.md](docs/limitations.md).

## Repository structure

```text
report/                the report
video/                 the video presentation
part_a/                Part A: run.py and a reading guide to the method
part_b/                Part B: run.py, the estimator, its figures, reference patterns
src/tem_inverse/       installable package behind part_a/run.py and the combined run
  part_a/              robust fit and P*
  part_b/              guarded diffraction estimator as submitted, template loading
  ml/                  residual and direct CNN (optional, needs PyTorch)
  configs/             frozen settings, pinned commits and file hashes
  predict.py           submission pipeline
scripts/               data download, combined run, checks, tables, figures
experiments/           comparison methods and training code
models/                network checkpoints
results/               predictions, frozen references, per-case metrics, figures
docs/                  methods, reproduction, provenance, limitations
tests/                 regression and contract tests
```

The Part B estimator is here twice. `src/tem_inverse/part_b/diffraction.py` is the code that made the submission, and
`part_b/diffraction.py` is the version its author edited for reading and for use without the rest of the repository. A
test checks that both give the submitted values for all 32 patterns.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The suite compares all 92 predictions with the frozen file. It also covers units, sign and angle conventions, input
checks, file format and independence of file names and case order. Tests that need the downloaded data
or PyTorch are skipped if those are missing.

## Computing requirements

We measured these numbers in a fresh clone on an Intel Core i7-13700H laptop (Linux under WSL2, Python 3.12.3). The
prediction run used one thread.

| Step | Time | Size |
|---|---:|---:|
| Installing the packages, with `uv` and a fast connection | 5 s | 0.4 GB with the test tools |
| `scripts/prepare_data.py` | 1 s | 36 MB |
| `part_a/run.py`, 60 images | 25 s | 199 MB of memory |
| `part_b/run.py`, 32 patterns with figures | 50 s | 399 MB of memory, 75 MB of figures |
| `scripts/predict_all.py`, all 92 cases | 29 s | 229 MB of memory |
| Test suite without PyTorch | 1 min | |

Nearly all of the prediction time goes to Part A. The default PyTorch package on Linux includes CUDA and needs
about 6 GB. The CPU build is enough here.

## Provenance

[docs/data_provenance.md](docs/data_provenance.md) lists the pinned upstream versions and
`docs/provenance.json` the SHA-256 of every frozen source, checkpoint and output. The estimators see the image or pattern and its
published calibration. They never see case names, doses or earlier predictions.

## Team and acknowledgments

Part A (P*, the robust fit, the CNN comparisons and the uncertainty analysis) and Part B (the guarded
diffraction estimator, and the exit-wave fit for Part A) were developed by different team members. This repository
combines them without changing either method.

TEM-view, the hackathon kit, the challenge data and the reference fit are by Roberto dos Reis. We thank the organizers of
the Machine Learning for Microscopy Hackathon.

## References

- R. dos Reis, *Seeing with Electrons (TEM-view)*, [doi:10.5281/zenodo.24124292](https://doi.org/10.5281/zenodo.24124292).
- F. Thon, Zur Defokussierungsabhängigkeit des Phasenkontrastes bei der elektronenmikroskopischen Abbildung, *Z. Naturforsch. A* 21, 476 (1966).
- A. Rohou and N. Grigorieff, CTFFIND4: Fast and accurate defocus estimation from electron micrographs, *J. Struct. Biol.* 192, 216 (2015).
- D. B. Williams and C. B. Carter, *Transmission Electron Microscopy*, 2nd ed., Springer (2009).

## License

Team code is under the [MIT License](LICENSE), except the files named in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), which include the Part B estimator. TEM-view and the kit keep their own licenses, which
exclude commercial use. The simulator, the kit and the challenge data are downloaded from their original repositories and are
not included here. `part_b/templates.npz` holds patterns that we generated with TEM-view, and the kit license applies to it.
