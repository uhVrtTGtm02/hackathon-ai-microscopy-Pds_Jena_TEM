# Methods

Both estimators are frozen. This page describes what the code in `src/tem_inverse` does. Numbers in the
tables come from `scripts/summarize_results.py`.

## Part A: defocus and astigmatism (P*)

Setup: 200 kV, spherical aberration $C_s = 1.2$ mm, pixel 0.892857 Å, images of 224 x 224 pixels, gold on carbon.
Anything else is rejected. The wavelength is $\lambda = 12.2643 / \sqrt{V (1 + 0.978476\cdot 10^{-6} V)}$ Å.

**Parameters.** Mean defocus $f$ (nm, negative is underfocus) and astigmatism written as
$u = A\cos 2\theta$, $v = A\sin 2\theta$. The axis is $\theta = \tfrac12 \operatorname{atan2}(v, u) \bmod 180^\circ$.
With $q$ in 1/Å and $\varphi$ the azimuth of $\mathbf q$ (rows are the $y$ direction), twice the phase shift is

$$\psi(\mathbf q) = 20\pi\lambda q^2 \left(f + u\cos 2\varphi + v\sin 2\varphi\right) + \pi C_s \lambda^3 q^4 .$$

The factor 10 converts nm to Å. Power minima of the thickness-independent amplitude model sit at $\psi = 2\pi k$.

**Spectrum.** The image is divided by its mean, reduced by 1 and tapered with a Tukey window (0.18). The log of the
Fourier amplitude is read on a half-plane band of 16,620 points, $0.075 \le q < 0.52$ Å$^{-1}$ (15 to 103 frequency
bins).

### Step 1: robust fit (M1)

1. Remove a cubic polynomial in $q$ from the log amplitude and clip it at $\pm 2.5$.
2. Maximize the correlation $\rho$ between this spectrum and the template $-\cos\psi$ (the same polynomial removed
   from the template). The grid has 6,698 starting triples $(f, u, v)$. Up to three starts more than 12 nm apart are
   refined with SLSQP, with $f \in [-150, -20]$ nm and $A \le 40$ nm.
3. Second pass. Residual $r$ gives Cauchy weights $w = 1 / (1 + (r / 2.385 s)^2)$ with $s = 1.4826\,\mathrm{MAD}(r)$.
   Pixels within 0.01 Å$^{-1}$ of the gold rings at $q = 0.4246$ and $0.4904$ Å$^{-1}$ (Au 111 and 200 of a 4.078 Å
   lattice) are multiplied by 0.3, because the gold crystal lines are not CTF signal. The weights are divided by their
   median, clipped to $[0.2, 2]$, and weak sectors are lifted to half the mean. The fit is repeated with these weights.
4. The calibrated focus offset $+1.15$ nm (two scenes, then checked on four others, see the README) is added to $f$ and the result is limited to $[-150, -20]$ nm.

### Step 2: joint refinement (P*)

The 16,620 pixels fall into 48 sectors of 3.75 degrees and 89 radial cells of width 0.005 Å$^{-1}$. For a populated cell
$c$ with $n_c$ pixels the model of the cell-mean log amplitude is the cell average of the pixel model:

$$\mu_c = \sum_{k=1}^{12} B_{ck}\, b_k + \Big\langle \tfrac12 \ln\big(1 - m \cos\psi\big) \Big\rangle_c ,
\qquad m = 0.98\,\sigma\Big(\sum_{j=1}^{7} G_j\, c_j\Big).$$

$B$ holds 12 cubic B-spline columns (background) and $G$ holds 7 (contrast), both in $q$ over the band, so there are
$3 + 12 + 7 = 22$ free parameters. The data are the cell means of the second-pass M1 log amplitude. With residual
$e_c$, the loss is a count-scaled Cauchy loss:

$$L = \sum_c w_c\, n_c\, \frac{\sigma_c^2}{2} \ln\!\left(1 + \frac{e_c^2}{\sigma_c^2}\right),
\qquad \sigma_c^2 = \frac{2.385^2 \cdot 0.41}{n_c}.$$

$w_c = 0.3$ for cells whose centre lies within 0.0125 Å$^{-1}$ of the two gold rings and 1 elsewhere (the M1 pass uses
a half-width of 0.01). Optimization is L-BFGS-B with analytic gradients, at most 300 iterations, bounds
$f \in [-152, -18]$, $u, v \in [-41, 41]$, background $\pm 12$, contrast $\pm 5$.

The frozen method uses the optimizer's last point whether or not it reports convergence. On 13 of the 60 challenge images it
stopped at the limit of 300 iterations. Continuing those 13 fits until they converged changed defocus by at most
0.01 nm, the astigmatism by 0.006 nm and the axis by 0.05 degrees.

**Offset.** The model is written in raw focus. The start is the M1 value with 1.15 nm removed, with background 0 and
contrast coefficients 1. After the fit 1.15 nm is added once and $f$ is limited to $[-150, -20]$ nm. The output is
$(f, A = \sqrt{u^2 + v^2}, \theta)$.

## Part B: material and cubic lattice parameter

Input: a 256 x 256 pattern, 200 kV, one of five camera lengths (600, 800, 1000, 1500, 2000 mm) with its pixel
calibration $k$ in 1/Å. Nominal lattices are $a_0 = 4.078$ (Au), 5.431 (Si) and 3.905 Å (SrTiO$_3$). The reference
set is 15 simulated patterns, one per material and camera length. Calibrations other than the five tabulated ones
are rejected.

**1. Recentring.** The beam centre is the intensity centroid within 6 pixels of the detector centre. The pattern is
shifted to the centre with bilinear interpolation and zero fill.

**2. Template correlation.** For pixels with $r k > 0.22$ Å$^{-1}$ take $\sqrt{I}$, subtract the mean and scale to
unit length. The similarity to each template at that camera length is the dot product of these vectors. The best
material $m$ has similarity $\rho_1$ and margin $\rho_1 - \rho_2$ over the second.

**3. Scale fit.** The reference is sampled at $s$ times the observed offsets from the centre, over $g > 0.21$ Å$^{-1}$,
$r < 122$ pixels, on a 4-pixel grid plus the brightest 6% of pixels. The scale $s \in [0.967, 1.033]$ maximizes the
correlation of $\sqrt{I}$. With $K$ the calibration of the template,

$$a_\mathrm{fixed} = a_0\, s^*\, K / k .$$

**4. Gate.** The template result is accepted if

$$\rho_1 > 0.78, \qquad \rho_1 - \rho_2 > 0.09, \qquad |a_\mathrm{fixed} - a_0| < 0.025\ \text{Å}.$$

**5. Angular graph.** Circles of radius $g = 0.10$ Å$^{-1}$ upward in steps of 0.002 are sampled at 720 angles.
The signal is a smoothed sum of 0.8 times the positive covariance between opposite directions and 0.2 times the
variance. Up to 14 peaks become nodes. Nodes are matched, in order of increasing radius and allowing skips, to the
reflection families of each material (within 3.5% of nominal) by a beam search of width 96. The score combines the
radial fit with the similarity of the angular curves of the nodes. Then $a$ is fit with a soft-L1 loss to
$\sqrt{h^2 + k^2 + l^2} / a = g$. The result is unresolved if the best score is at most 0.04 or has no margin.

**6. Opposite spots.** Peaks of a difference of Gaussians of $\sqrt{I}$ at least 5 robust units high (at most 48) are
refined with a Gaussian on an inclined plane. A spot and its mutual nearest neighbour through the centre (within
3 pixels) form a pair. Half their separation gives $g$, which does not depend on the centre. A scan of $\pm 3\%$
around each nominal lattice picks the material and a robust $a$.

**7. Fallback.** If the gate fails, the label is the graph label, or the spot label if the graph is unresolved. The
value is the graph $a$, or the spot $a$. When both agree on the label, at least two spot families exist and the two
values differ by less than 0.012 Å, their median (mean of two) is used.

The scale range in step 3, the 3.5% limit in step 5 and the scan in step 6 keep every result within a few percent of one of the
three nominal lattices. The method measures small changes and cannot find an unknown lattice.

A rotation-aligned estimate serves only as a check. It correlates polar maps of the pattern and of each reference over all
angles, takes the material and angle with the highest value, and repeats step 3 with the reference turned by that angle. The angular graph also allows a second SrTiO$_3$ domain turned by 36.87 degrees.

**8. Review flag.** A pattern is flagged if the graph reports a weakness (small margin, one family, edge truncation,
sensitivity to removing one family), if the gate failed, if the template, rotation-aligned, graph and spot labels
disagree, or if the rotation-aligned, graph and spot values spread by 0.02 Å or more. A flag marks weak support.
It does not rank errors.

**Smaller fallbacks.** A spot whose Gaussian fit fails keeps its pixel position and a quarter of the weight. A ring
whose radius cannot be refined keeps the radius of its peak. The graph fit of $a$ is limited to 2 to 8 Å. If no
opposite pair is found, the spot method returns "Au" without a lattice value, which should be read as no answer. A pattern whose
final lattice value is missing stops the program.

## Score

For a lens case the score is $100\, g(\Delta f, 5)\, g(\Delta A, 3)\,[(1 - w) + w\, g(\Delta\theta, 10)]$ with
$g(e, t) = e^{-(e/t)^2}$ and $w = \min(1, A_\mathrm{true} / 3)$. For a diffraction case it is
$50\,[\text{right material}] + 50\, g(\Delta a, 0.02)$. `tem_inverse.scoring` implements both and is tested against
every stored score and against the organizer script.
