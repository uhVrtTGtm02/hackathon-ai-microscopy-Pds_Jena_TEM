# Limitations

Read the numbers in this repository with these points in mind.

1. **Local simulated validation only.** All scores in `results/metrics` come from simulated images made for this
   project. The official answers are not available to the authors, so the score on the official cases is unknown.
2. **Specimens were reused.** The eight Part A specimens (64 optical settings, four doses) were
   also used while the methods were developed. They are not a blind test. Doses of one setting are repeated
   measurements of the same specimen, so there are eight independent layouts.
3. **P* and M6 are not separable.** P* minus M6 is +0.119 points with a 95% layout bootstrap of [-0.096, 0.303].
   One of the 64 optical settings accounts for 71% of that small lead. P* beats M1 by +0.506 [0.309, 0.774]. A control with shuffled supervision scored the same as the trained network
   (99.085 against 99.093 on one training seed), so the data do not show a benefit from the physics supervision.
4. **Part B templates equal the clean public patterns.** The reference patterns come from the same generator as the
   public cases. The 8 clean public patterns match template arrays exactly (six distinct arrays), so the public cases
   resemble the references and a good fit on them does not show generalization.
5. **2000 mm is always flagged and fails most.** All 48 changed-field patterns at 2000 mm carry a warning, and that
   camera length holds 8 of the 12 large errors (absolute error of at least 0.02 Å). The other 4 are at 1500 mm. The
   12 large errors are three material and camera combinations (Au at 2000 mm, Si at 1500 mm, Si at 2000 mm) at one
   stage position, each repeated at four doses. All are among the 102 patterns where the template fit was rejected,
   and every rejected pattern is flagged by construction. All 12 are flagged, but 136 of 240 patterns are flagged, so a flag does not identify a
   failure. The flag gives no ranking inside one camera length.
6. **Nominal lookup beats the fit on nominal lattices.** On the changed-field panel the truth is the nominal edge,
   so returning the nominal value of the predicted material scores 100 against 94.02 for the estimator. The fit
   is useful only where the lattice differs from nominal. In the paired heated check the lookup predicts no change
   and scored 75.80 on 12 heated patterns against 93.85 for the estimator. These
   patterns are noise-free, at one stage position and two camera lengths, and the six room-temperature controls are
   patterns of the changed-field panel. Au and Si motion could not be confirmed
   independently, and there is one field per material.
7. **Narrow scope.** Part A covers gold on carbon at one voltage, spherical aberration and pixel size. Part B covers
   three cubic crystals (Au, Si, SrTiO$_3$) in one orientation each. Other materials, tilts and calibrations are
   rejected or untested.
8. **Focus offset calibrated on this simulator.** The +1.15 nm correction was fit on simulator scenes. It may not
   transfer to other simulators or to real microscopes.
9. **Uncertainty scale is not calibrated.** The information scale ranks axis errors (axis MAE 0.266 degrees overall,
   0.105 in the more confident half, 0.104 when ranking by inverse amplitude, which needs no extra computation). It is
   not a confidence interval. Layout-level coverage of the nominal 90% intervals was close to 90% overall and failed
   on single layouts.
10. **Public evidence for Part B is diagnostic.** Material labels in the figures are the predicted labels of the
    frozen candidate, not known truth.
