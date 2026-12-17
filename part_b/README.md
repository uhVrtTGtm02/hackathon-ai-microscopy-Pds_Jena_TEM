# Part B: electron diffraction

We identify Au, Si or SrTiO₃ by comparing each diffraction pattern with
reference images at the same camera length. We fit the scale of the best
match to estimate the cubic lattice parameter *a* in Å. If the match is
weak, we use the ring geometry and opposite spots.

## Reproduce our predictions

The file to run is `run.py`. After the installation and
`prepare_data.py` steps of the [main README](../README.md), from the root
of the repository:

```bash
mkdir -p part_b/data && cp -R external/kit/challenges/03-analysis-ground-truth/data/. part_b/data/ && \
python part_b/run.py && \
python scripts/validate_predictions.py "$(ls -t part_b/results/*/predictions.csv | head -1)" \
    --part b --data part_b/data --reference results/frozen/predictions.csv
```

`run.py` takes about a minute. Each run creates a folder named after the date
and time under `part_b/results/` and prints its path. `predictions.csv` has
the material and lattice parameter of each pattern. The figures and tables
next to it take about 75 MB. The last command compares the newest run with
the submitted values. The largest difference should be below 10⁻⁹ Å.

### Use this folder alone, for example in Spyder

1. Install the packages in a Python 3.12 environment with
   `python -m pip install -r requirements.txt`.
2. Open `run.py` and change `DATA_DIR` at the top to the challenge data
   folder with `cases.csv` and `diffraction/`, for example
   `DATA_DIR = Path(r"C:\TEM\data")`. If you put `data` beside the scripts,
   the default works.
3. Run `run.py`. It takes no arguments.

## Files

| File | Content |
|---|---|
| `run.py` | reads the data, writes the predictions, then calls the analysis |
| `diffraction.py` | the estimator |
| `analysis.py` | comparison tables and figures, called by `run.py` |
| `train_optional.py` | separate experiment with a graph network |
| `templates.npz` | reference images, and the fields used by the experiment. SHA-256 in [docs/provenance.json](../docs/provenance.json) |
| `presented_predictions.csv` | our public run, never read by the scripts |

`diffraction.py` is an edited version of the code that made the submission,
`src/tem_inverse/part_b/diffraction.py`. The two gave the same numbers on
the 32 public patterns and on 240 patterns that we simulated, which are
not included here. `tests/test_part_b_package.py` repeats the check on the
public ones and on 15 fields from `templates.npz`, where some template
fits are rejected and the geometry gives the answer.

## Run on a new test set

Change only `DATA_DIR` and run `run.py` again. Use the same 200 kV
setup, camera lengths and calibrations as the kit. The script stops at a
different camera length or calibration, but it does not check the voltage. Each NPZ file should
contain a 256 × 256 intensity array named `pattern`. Use a unique case
ID and a file path relative to the data folder for each row in
`cases.csv`.

```csv
case,part,file,kV,counts_per_px,camera_length_mm,k_per_px_invA
sample-01,diffraction,diffraction/sample-01.npz,200,50,600,0.01142205
```

## Check predictions against ground truth

Place `TRUTH.csv` beside `cases.csv` before running `run.py`. The script
reads it only after saving predictions. Both CSVs use the same case IDs.
The ground-truth file needs three columns.

| Column | Contents |
|---|---|
| `case` | Case ID from `cases.csv` |
| `specimen` | Material code, one of `au`, `si` or `sto` |
| `a_A` | True lattice parameter in Å |

The full challenge truth file also works. Rows with an empty specimen
are skipped. The public dataset has no answer key, so these two files
appear only when diffraction labels are available.

- `scores.csv` shows each labelled case, its prediction, signed and
  absolute errors and points.
- `score_summary.csv` shows the Part B mean out of 100, material
  accuracy as a fraction and mean absolute lattice error in Å, overall
  and by dose. Check that the matched count equals the number of
  labelled rows. Missing predictions score zero and have no lattice
  error. Only cases listed in the truth file enter the score.

The kit awards 50 points for the correct material plus 50 × exp(−(error
/ 0.02 Å)²) for the lattice estimate.

## Public results and figures

On the public set all 32 patterns passed the fixed template criteria. We
predicted 10 Au (median 4.0778 Å), 10 Si (5.4317 Å) and 12 SrTiO₃
(3.9050 Å). Check `diagnostics.csv` for the method and alternative fits
per image.

`analysis.py` saves the comparison tables and one folder per pattern under
`analysis/`. The rings and angular correlations show how the graph check
works. The primary template fit uses the image directly.

Start with `analysis/summary.png`. The orange circles highlight
seven patterns. Five at 2000 mm had only one matched ring. In two at
1500 mm, removing one reflection family changed the graph estimate by
more than 0.005 Å. All seven retained their template predictions.

Open `rings.png` in the example folders to see why the number of rings
matters.

- diff-002 has seven matched rings and 21 possible pairs. Shifting
  the (220) profile by 35° raises its correlation with (111) from −0.15
  to 0.57. Inspect `profiles.csv` for all 720 shifts. The six maps in
  `covariance.png` show which radii vary together as the angle changes.
- diff-005 has one matched ring. We can compare it with a rotated
  copy of itself, but there is no second ring to check its angular
  relationship against.

Use `statistics.csv` for the overall comparison and `differences.csv`
for individual cases. Signed differences are primary minus alternative,
in Å. For example, on diff-015 the opposite-spot estimate differed
from the primary fit by 0.0421 Å, while the graph estimate differed by
only 0.0037 Å.

The median absolute gap of 0.00114 Å compares the primary fit with
the per-case median of the rotation-aware template, graph and
opposite-spot fits. The rotation search selected 0° in every public
case, so the primary value also entered that median. This measures
internal agreement. Accuracy requires the private answers.

## Optional experiment: do graph connections help classification?

```bash
OPENBLAS_NUM_THREADS=1 python part_b/train_optional.py
```

This repeats both experiments in about a minute with NumPy. Keep the thread
setting: without it the run took eight minutes on a busy computer. It uses the same
data folder for prediction. The simulator fields are already in
`templates.npz`.

We trained three classifiers on the same splits to isolate what the
angular information adds.

| Model | Information available |
|---|---|
| `nodes` | Ring radii and strengths |
| `self` | Also includes angular correlations within each ring |
| `gnn` | Also includes angular correlations between rings |

The image experiment tests the full ring extraction process. It uses
separate TEM-view fields for training, validation and testing, with
changes in dose, rotation, scale and visibility. The profile
experiment generates noisy angular profiles directly, so it tests
classification without having to detect rings in an image first.

Open `metrics.csv` under `results/training_images/` or
`results/training_profiles/` to compare accuracy and macro F1 across the
three materials. All three models tied in our full runs, with 360/360
correct on simulated images and 299/300 on generated profiles. These
tests showed no measurable benefit from adding graph connections. They
do not establish accuracy on the challenge cases.

Use `test.csv` to inspect mistakes and `history.csv` to compare learning
curves. `classifications.csv` has the material that each model gives for the
public patterns. The models trained on images agree with our submitted
materials for all 32, those trained on profiles for 30. The models only
predict material, and training leaves the submission unchanged.

## License

The fields in `templates.npz` were generated with TEM-view, the simulator by
Roberto dos Reis, and are covered by [HACKATHON_LICENSE.md](HACKATHON_LICENSE.md).
It lets hackathon participants publish their results, with attribution, for
the hackathon and for follow-up work until 31 December 2027. It excludes
commercial use and does not cover the scripts in this folder. See [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
