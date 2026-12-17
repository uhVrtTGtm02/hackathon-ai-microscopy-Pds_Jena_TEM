# Comparison methods

Nothing in this folder is needed for the submission, which uses P* for Part A and the guarded
diffraction estimator for Part B.

| Folder | Content |
|---|---|
| `reference_ctf/` | Runs the organizers' own CTF fitter (M0) from the kit on the 60 images. |
| `exit_wave/` | A second Part A method. It fits the known simulated specimen pixel by pixel. |
| `residual_cnn/` | Training code and configuration of the residual CNN (M6). |
| `direct_cnn/` | Training loss and recorded settings of the direct CNN. |

We did not include the scripts that generate training specimens. They also define specimens that are
reserved for a later blind test.
