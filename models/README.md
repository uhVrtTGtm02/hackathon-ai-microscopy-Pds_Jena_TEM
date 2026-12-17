# Model files

Three files are used by the comparison methods in `src/tem_inverse/ml/`. None of them is part of the
submission, which uses no learned weights (P*, see the top-level README). Every file is checked against
the SHA-256 below before it is loaded (`tem_inverse.ml.checkpoints`). Checkpoints are loaded with
`torch.load(..., weights_only=True, map_location="cpu")`, so no pickled code is run.

| File | SHA-256 |
|---|---|
| `best_M6.pt` | `e0a99c9cc9ebbc12efbc2634089a97ed93974d38493a72b2de4691b35e63c451` |
| `standardizer.json` | `491f0b031ff9fb7570b864644925ad0ce2a48b3aef38c04af3397474177fcc23` |
| `direct_cnn_seed1.pt` | `a79a9fafaf74d275b684d9e2ca9c55b671751acb90d2d5f94ee575998e05c7e1` |

## Residual CNN (M6): `best_M6.pt` and `standardizer.json`

- **Origin:** the pilot study of residual CNNs on top of the robust CTF fit. Code in `experiments/residual_cnn/`, network in `src/tem_inverse/ml/residual_cnn.py`.
- **Training data:** simulated gold on carbon at 50 counts per pixel only, from ten training specimens. Each epoch has 80 settings with four noise draws each. From epoch 1 on, 60 settings are kept and 20 are new, with fresh noise everywhere. Two other specimens were used for validation. The specimen generator is not published (see `experiments/residual_cnn/README.md`).
- **Training seed:** 0.
- **Selection rule:** lowest validation task loss, with early stopping (patience 5, counted from epoch index 10). M6 never met the stopping rule. It trained for the 40 epochs of the budget and the best epoch was 36 (validation loss 0.5946).
- **Parameters:** 8,996 (the buffer `n_c`, the pixel count of each polar cell, is stored in the file but is not a parameter).
- **Input:** the six-channel feature array `X` [6, 48, 89] and the robust fit `baseline` (f, u, v) [3] from `tem_inverse.part_a.features`, plus the fixed validity mask. Of the six channels, the network reads the residual, the template and the scaled radius. See the next section.
- **Output:** a correction (f, u, v) in standardised units. `standardizer.json` holds the scale (the mean is zero). The correction is added to the baseline, then focus is clipped to [-150, -20] nm and the astigmatism amplitude to 40 nm. The code also returns the two attention maps (one for defocus, one shared by u and v).
- **Recorded score:** 99.0850 on the 256 repeated 50-count evaluation rows (64 settings, four noise draws, eight specimens), scored with the organisers' `case_score`. The robust fit alone scored 98.7 on the same rows. The recorded predictions for the 60 official images are `results/frozen/part_a_M6.csv`. They were not scored here.
- **Supervision:** M6 was trained at 50 counts only, and with a KL term that pulls the attention maps toward sensitivity maps of the correct setting. This is a separate pilot panel whose per-case results are not included here. The same network supervised with the maps of other settings of the same specimen scored 99.0932 on the same 256 rows. The two scores are equal within what one seed can resolve, so no benefit of sensitivity supervision was shown. Only one seed was trained.
- **Intended use:** comparison and attention inspection. It was trained at 50 counts only and tested on simulated images of one material (99.29 over four doses, see the top-level README). It scored below the training-free P* refit and is not the submission.

### What the input channels do

The stored input `X` has six channels: (0) observed log amplitude, (1) fitted template, (2) residual, (3) scaled radius q / 0.52, (4) cos 2phi, (5) sin 2phi. The code reads them as follows.

- The first convolution takes **five** maps: the residual (channel 2, divided by 0.5), the template (channel 1, divided by 0.5), the scaled radius (channel 3, shifted by 0.55 and divided by 0.25), and sin psi and cos psi. The first three are multiplied by the validity mask.
- psi is the CTF phase at each cell centre. It is recomputed inside the network from the baseline (f, u, v) with the 1.15 nm focus calibration removed, not read from `X`.
- Channels 0, 4 and 5 are never read by the convolutions. A test sets them to a constant and the output does not change.
- The angles enter again when the second attention head is pooled. u and v are the attention-weighted sums of the second value map times 2 cos 2phi and 2 sin 2phi. These cos 2phi and sin 2phi are constants of the network (the cell-centre angles), not the stored channels 4 and 5.

## Direct CNN: `direct_cnn_seed1.pt`

- **Origin:** direct machine-learning study. Code for inference in `src/tem_inverse/ml/direct_cnn.py`, loss and hyperparameters in `experiments/direct_cnn/`.
- **Training data:** 200 simulated specimens, 100 settings each, rendered clean (20,000 images, gold on carbon). Noise is drawn fresh in every pass at 50, 200 and 1000 counts per pixel and noise-free, in equal parts. 40 passes: 800,000 noisy images seen.
- **Seed:** 1 (seeds 2 and 3 were also trained and are not published).
- **Selection rule:** the checkpoint with the lowest validation loss among 20 candidates, one every two passes. The last one (pass 40) was selected. The file also holds the per-frequency mean and standard deviation of the spectrum and of the target.
- **Parameters:** 1,642,659.
- **Input:** one 224 x 224 image. Its log Fourier magnitude [224, 112] is standardised per frequency bin inside the model code. It sees no template, mask, fit or dose.
- **Output:** raw (f, u, v) in nm, never clipped.
- **Recorded score:** validation score 95.33 for seed 1 (95.00 and 95.69 for seeds 2 and 3) on 1,600 validation images from 20 other specimens. On the 256 evaluation images (four doses) it scored 95.37, with 94.03 at 50 counts, in a single scoring run. The robust fit scored 98.90 on the same images. Recorded predictions for the 60 official images are `results/frozen/part_a_direct_cnn.csv`. They were not scored here, and the spectra of those images differ from the training spectra at low frequency, so 95 should not be assumed for them.
- **Intended use:** comparison with the physics fits. It is not the submission.

## Reproducing the recorded predictions

`python scripts/predict_research.py --method residual-cnn --data DATA --output out.csv` (or `direct-cnn`) writes the 60 CTF rows. On a CPU with PyTorch 2.16 they equal the frozen files exactly, for a batch of 60 and for single images (largest difference 0.0 for the residual CNN, below 3e-5 for the direct CNN). `tests/test_ml.py` allows 1e-4 nm and 1e-3 degrees, a few float32 steps, to leave room for other CPUs.
