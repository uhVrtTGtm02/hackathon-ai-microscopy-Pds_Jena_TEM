# Direct CNN: loss and recorded settings

The direct CNN predicts (f, u, v) from the log Fourier magnitude of one image, with no physics fit
in front of it. Its inference code is `src/tem_inverse/ml/direct_cnn.py` and the weights are
`models/direct_cnn_seed1.pt`. This folder records how they were trained. The training is not
rerun and not runnable from this repository.

## Published

- `loss.py`: the tolerance-scaled Huber loss. The focus error is divided by 5 nm, the error along the true astigmatism direction by 3 nm, and the error across it by the amplitude-dependent tolerance for a 10 degree axis error. Weights are bounded, and a true amplitude below 0.1 nm uses fixed axes.
- `hyperparameters.json`: the recorded settings of seed 1.

## Data

- Training: 200 simulated specimens (gold on carbon), 100 settings each, 20,000 clean renders. Focus -150 to -20 nm and axis 0 to 180 degrees spread evenly. Astigmatism 0 to 40 nm, with 30 extra settings of every 100 in 0 to 10 nm.
- Noise is drawn fresh in every pass, at 50, 200 and 1000 counts per pixel and noise-free, in equal parts. 40 passes of 20,000 images: 800,000 noisy images seen.
- The recorded training also used flips and transposes of the images with the matching change of the labels.
- Validation: 20 other specimens, 20 settings each, at the four doses (1,600 images). Training and validation share no specimen, seed or random stream.
- Seeds 1 to 3 were trained. Seed 1 is published.

## Not published

The renderer and the specimen and setting design, the training script and its data stream, the validation set, the evaluation code, and the seed 2 and 3 weights. The renderer and design also define the evaluation specimens that are kept apart from this repository.
