# Data and code provenance

## Inputs

| Input | Source | Pinned commit | Check |
|---|---|---|---|
| 60 TEM images, 32 diffraction patterns, `cases.csv` | [TEM-view hackathon kit](https://github.com/Advanced-EM/TEM-view-hackathon-2026), `challenges/03-analysis-ground-truth/data` | `8cc3755640e0c2b881a4c56113390a2a989ed2cc` | SHA-256 of all 93 files in `src/tem_inverse/configs/upstream.json` |
| 15 diffraction templates, stored in `part_b/templates.npz` | generated with [TEM-view](https://github.com/Advanced-EM/TEM-view). `scripts/build_templates.mjs` generates them again | `54f8bba11a448ea0872020695580ede2923d27b8` | SHA-256 in `src/tem_inverse/configs/part_b.json` |
| 45 further diffraction fields in `part_b/templates.npz` | generated with TEM-view by the author of Part B | not recorded | SHA-256 of the archive in `docs/provenance.json` |

The images and patterns of the challenge are not stored here. `scripts/prepare_data.py` downloads them and stops if a
hash differs. The 15 templates are the arrays whose names end in `_0`. The combined run checks them
against the recorded hashes every time. The other 45 arrays are used only by `part_b/train_optional.py`, and we have no script
here that generates them.

The organizers hold the answers for the 92 cases. We have not seen them, and no file here contains them.
The case ID is used to find an input file and to label its output row. The estimators receive the array
and its published calibration, nothing else.

## Frozen code

`docs/provenance.json` lists every numerical source, checkpoint and reference output with the SHA-256 of
the file used in the research runs, the SHA-256 of the copy in this repository and the change made, if
any. The changes are limited to imports, file locations and the removal of helpers that inference does
not call.

| Method | Files here | Role |
|---|---|---|
| Joint CTF refinement (P*) | `part_a/{ctf_physics,ctf_fit,weighting,estimator,refinement}.py` | submission, Part A |
| Guarded diffraction estimator | `part_b/diffraction.py` | submission, Part B |
| Robust CTF fit (M1) | `part_a/estimator.py` | starting point of P*, comparison |
| Residual CNN (M6) | `ml/residual_cnn.py`, `models/best_M6.pt`, `models/standardizer.json` | comparison |
| Direct CNN | `ml/direct_cnn.py`, `models/direct_cnn_seed1.pt` | comparison |
| Exit-wave fit | `experiments/exit_wave/` | comparison |
| Organizer reference fit (M0) | `experiments/reference_ctf/run.py` calls the kit | comparison |

The file names in this table are relative to `src/tem_inverse` unless they start with `models` or `experiments`.

## The `part_b` folder

`part_b/` is the stand-alone package that the author of Part B prepared after the submission was frozen. The scripts, the archive,
`requirements.txt`, the license copy and `presented_predictions.csv` are unchanged. We edited only its README: the run commands
for this repository, a table of files, the corrected name of `train_optional.py` and the result of our own rerun.

Its `diffraction.py` differs from the frozen file in layout, names and a few extra output fields. On the 32 public and 240
simulated validation patterns the two returned the same material, lattice parameter and flags. The 240 patterns are not
included, so the test suite repeats the comparison on the public patterns and on 15 fields of the archive. The values in
`presented_predictions.csv` come from the author's own run and differ from the frozen ones by at most 2·10⁻¹¹ Å.

## Frozen outputs

`results/frozen/` holds the predictions made before this repository was assembled. They are there to
check the port, and no inference code reads them. `results/predictions.csv` was written by
`scripts/predict_all.py` in this repository and is identical to `results/frozen/predictions.csv`
(SHA-256 `9c018d5fcbe509fdc2e287942ac37fc1a21e87eb27f336e1605caa7d3bd0f763`).

## Validation records

Method names in `part_a_local_validation.csv`: `M0` organizer reference fit, `C` direct CNN, `M1` robust fit, `M6`
residual CNN, `Pstar` P*, `Guard` the exit-wave method with its fallback, `RawRing` that fallback without its 1.12 nm
defocus correction.

`results/metrics/` holds per-case results on images and patterns that we simulated ourselves with
TEM-view. Their true settings are known because we set them. The 256 Part A images come from eight
specimen layouts, 64 optical settings and four doses. The 240 Part B patterns show the three
crystals at four stage positions away from the default one. The images and patterns are not included.
The scripts that generate Part A specimens are not published because they also define specimens
reserved for a later blind test.
