# Third-party notices

## TEM-view

TEM-view (Seeing with Electrons), copyright © 2026 Roberto dos Reis, <https://github.com/Advanced-EM/TEM-view>,
DOI [10.5281/zenodo.24124292](https://doi.org/10.5281/zenodo.24124292).

Required Notice: Copyright © 2026 Roberto dos Reis (https://github.com/Advanced-EM/TEM-view)

Its software is under the [PolyForm Noncommercial License 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0).
This repository does not contain the simulator. `part_b/templates.npz` contains 60 diffraction patterns that were
generated with it. Part B needs 15 of them, and the other 45 are for the optional experiment. They are published under
section 1 of the [hackathon license](part_b/HACKATHON_LICENSE.md), which lets hackathon participants publish their own
results with attribution, for the hackathon and for follow-up work until 31 December 2027. Section 2 excludes commercial use. Optionally,
`scripts/prepare_assets.py` downloads the pinned commit `54f8bba11a448ea0872020695580ede2923d27b8` from the original
repository and generates the 15 reference patterns again.

## TEM-view hackathon kit and data

Copyright © 2026 Roberto dos Reis, <https://github.com/Advanced-EM/TEM-view-hackathon-2026>, commit
`8cc3755640e0c2b881a4c56113390a2a989ed2cc`, under the
[TEM-view hackathon license](https://github.com/Advanced-EM/TEM-view-hackathon-2026/blob/8cc3755640e0c2b881a4c56113390a2a989ed2cc/LICENSE.md).
That license lets hackathon participants, for the hackathon and for follow-up work until 31 December 2027, run the
kit and TEM-view and publish their own code, results and figures with attribution. If you are not a participant, read
both upstream licenses before you run the preparation scripts. The license excludes commercial use and redistribution of TEM-view as a whole.
`scripts/prepare_data.py` downloads the kit from the original repository. The figures of challenge
images, the result tables and the network weights in this repository were produced with TEM-view and the kit.

`src/tem_inverse/scoring.py` implements the scoring formula published in
`challenges/03-analysis-ground-truth/score_analysis.py` of the kit.

## Files not covered by the MIT license

These files were written by another member of the team. Their author has not yet chosen a license, so
no reuse license is granted for them. They are included so that the hackathon entry can be reviewed
and reproduced.

- `part_b/run.py`, `part_b/diffraction.py`, `part_b/analysis.py`, `part_b/train_optional.py`
- `part_b/README.md`, `part_b/requirements.txt` and `part_b/presented_predictions.csv`
- `src/tem_inverse/part_b/diffraction.py`
- `experiments/exit_wave/exit_wave.py`

The report in `report/` and the video in `video/` belong to their authors and are not covered by the MIT license either. The
logos they show belong to the institutions.

## Python packages

NumPy, SciPy and pandas are used under their BSD licenses, PyTorch (optional) under its BSD-style
license, Matplotlib under its own license. None of them is redistributed here.
