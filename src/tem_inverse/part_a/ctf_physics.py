"""CTF physics for Part A: phase template, ring gain, shot floor and polar pooling.

Pixel arrays are [..., 16620] in band-mask order and maps are [48, 89] (sector, radius).
Parameters are (f, u, v) in nm; q is in 1/Angstrom.
"""

from dataclasses import dataclass
from functools import cache

import numpy as np

SIZE = 224
PIXEL = 200.0 / SIZE  # Angstrom
CS = 1.2e7  # Angstrom
VOLTS = 200e3
LAMBDA = 12.2643 / np.sqrt(VOLTS * (1 + 0.978476e-6 * VOLTS))  # Angstrom
N_SECTORS, N_RADII, FIRST_RADIUS, SECTOR_DEG = 48, 89, 15, 3.75
Q_STEP = 1.0 / (SIZE * PIXEL)  # 1/Angstrom per frequency bin
PHASE_PER_NM = 20 * np.pi * LAMBDA  # d(psi)/d(defocus) per q^2, rad nm^-1 A^2
TAPER = 0.18  # tapered fraction of the Tukey window
XI_CAP = 1000.0  # also the value used for noise-free data
HALF_SECTORS, MAX_HALF_RADII = 2, 8  # trimmed-mean window: +-2 sectors, up to +-8 radii
TRIM, TRIM_BIAS = 0.05, 0.842  # top fraction dropped; its mean bias on exponential speckle


@dataclass(frozen=True, eq=False)
class BandGrid:
    """Band mask in ascending (i, j) order plus its polar-cell bookkeeping."""

    i: np.ndarray
    j: np.ndarray
    q: np.ndarray
    phi: np.ndarray  # radians in [0, pi)
    sector: np.ndarray
    radius: np.ndarray
    cell: np.ndarray  # sector * N_RADII + radius
    counts: np.ndarray  # [48, 89] pixels per cell
    sector_pos: np.ndarray  # fractional cell coordinates, cell centres at integers
    radius_pos: np.ndarray
    members: np.ndarray  # [48, 89, M] pixel indices per cell, -1 padded


@cache
def band_grid() -> BandGrid:
    """The 16,620-point band 225 <= i^2 + j^2 < 10816 on the half plane, cached and read-only."""
    ii, jj = np.meshgrid(np.arange(104), np.arange(-103, 104), indexing="ij")
    r2 = ii**2 + jj**2
    keep = (r2 >= 225) & (r2 < 10816) & ((ii > 0) | ((ii == 0) & (jj > 0)))
    i, j = ii[keep], jj[keep]
    rad = np.sqrt((i**2 + j**2).astype(float))
    phi = np.arctan2(i, j)
    # the epsilon keeps exact 45 and 90 degree directions out of the cell below
    sector = np.floor(np.degrees(phi) / SECTOR_DEG + 1e-9).astype(int)
    radius = np.floor(rad).astype(int) - FIRST_RADIUS
    cell = sector * N_RADII + radius
    counts = np.bincount(cell, minlength=N_SECTORS * N_RADII)
    order = np.argsort(cell, kind="stable")
    rank = np.arange(cell.size) - (np.cumsum(counts) - counts)[cell[order]]
    members = np.full((N_SECTORS * N_RADII, counts.max()), -1)
    members[cell[order], rank] = order
    arrays = dict(
        i=i,
        j=j,
        q=Q_STEP * rad,
        phi=phi,
        sector=sector,
        radius=radius,
        cell=cell,
        counts=counts.reshape(N_SECTORS, N_RADII).astype(float),
        sector_pos=np.degrees(phi) / SECTOR_DEG - 0.5,
        radius_pos=rad - FIRST_RADIUS - 0.5,
        members=members.reshape(N_SECTORS, N_RADII, -1),
    )
    for array in arrays.values():
        array.setflags(write=False)
    return BandGrid(**arrays)


def _params(params) -> np.ndarray:
    params = np.asarray(params, dtype=float)
    if params.shape != (3,):
        raise ValueError(f"params must be (f, u, v), got shape {params.shape}")
    return params


def _pixels(values, name: str = "values") -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.shape[-1:] != band_grid().q.shape:
        raise ValueError(f"{name} must end in {band_grid().q.size} pixels, got {values.shape}")
    return values


def _defocus(params, phi) -> np.ndarray:
    f, u, v = _params(params)
    return f + u * np.cos(2 * phi) + v * np.sin(2 * phi)


def psi(params, q=None, phi=None) -> np.ndarray:
    """Phase 2*chi in radians; defaults to the band pixels, else q (1/A) and phi (rad) arrays."""
    if q is None:
        q, phi = band_grid().q, band_grid().phi
    return PHASE_PER_NM * q**2 * _defocus(params, phi) + np.pi * CS * LAMBDA**3 * q**4


@cache
def _detrend_basis() -> tuple[np.ndarray, np.ndarray]:
    """Monomial basis {1, q, q^2, q^3} on the band and its orthonormalisation (built once)."""
    basis = np.vander(band_grid().q / 0.52, 4, increasing=True)
    return basis, np.linalg.qr(basis)[0]


def detrend(values, weights=None, clip: float | None = 2.5) -> np.ndarray:
    """Project out {1, q, q^2, q^3}; with clip, clip the residual and project again.

    Weights (one pixel array, shared by every row of values) enter only the second projection.
    clip=None is the plain single projection.
    """
    values = _pixels(values)
    if weights is not None and (clip is None or np.ndim(weights) != 1):
        raise ValueError("weights must be one pixel array and need the clipped two-pass detrend")
    basis, ortho = _detrend_basis()
    out = values - (values @ ortho) @ ortho.T
    if clip is None:
        return out
    out = np.clip(out, -clip, clip)
    if weights is None:
        return out - (out @ ortho) @ ortho.T
    weights = _pixels(weights, "weights")
    gram = basis.T @ (weights[:, None] * basis)
    coef = np.linalg.solve(gram, ((out * weights) @ basis)[..., None])[..., 0]
    return out - coef @ basis.T


def template(params) -> np.ndarray:
    """Unit-amplitude template h = -cos(psi) on the band."""
    return -np.cos(psi(params))


def template_derivatives(params) -> np.ndarray:
    """[3, n] analytic derivatives of h = -cos(psi) with respect to f, u and v (per nm)."""
    grid = band_grid()
    d_f = PHASE_PER_NM * grid.q**2
    d_psi = d_f * np.stack([np.ones_like(grid.phi), np.cos(2 * grid.phi), np.sin(2 * grid.phi)])
    return np.sin(psi(params)) * d_psi


def tukey_window() -> np.ndarray:
    """Symmetric Tukey window over one image side (scipy.signal.windows.tukey(224, 0.18))."""
    edge = np.minimum(np.arange(SIZE), np.arange(SIZE)[::-1]) / (SIZE - 1)
    ramp = 0.5 * (1 + np.cos(2 * np.pi / TAPER * (edge - TAPER / 2)))
    return np.where(edge < TAPER / 2, ramp, 1.0)


def shot_floor(dose: float | None) -> float:
    """Expected power sum(W^2) / D of the windowed x = y / mean(y) - 1; 0 for noise-free."""
    if dose is None:
        return 0.0
    if dose <= 0:
        raise ValueError("dose must be positive")
    return float(np.sum(tukey_window() ** 2) ** 2 / dose)


def log_spectrum(image) -> tuple[np.ndarray, np.ndarray]:
    """Detrended natural-log amplitude L (not unit-normalised) and raw power |FFT|^2, per pixel."""
    image = np.asarray(image, dtype=float)
    if image.shape != (SIZE, SIZE):
        raise ValueError(f"image must be {SIZE} x {SIZE}, got {image.shape}")
    mean = image.mean()
    if not (np.isfinite(mean) and mean > 0):
        raise ValueError("image mean must be finite and positive")
    window = tukey_window()
    spectrum = np.fft.fft2((image / mean - 1) * np.outer(window, window))
    amp = np.abs(spectrum[band_grid().i, band_grid().j])
    eps = max(1e-8 * amp.mean(), 1e-14)
    return detrend(np.log(amp + eps)), amp**2


def window_half_radii(params) -> np.ndarray:
    """Half-width in radii of the averaging window per cell: half the local ring period, 1 to 8.

    The period is 2 pi / |dpsi/dr| at the cell centre, infinite at a stationary point.
    """
    phi = np.radians((np.arange(N_SECTORS)[:, None] + 0.5) * SECTOR_DEG)
    q = Q_STEP * (np.arange(N_RADII)[None] + FIRST_RADIUS + 0.5)
    slope = PHASE_PER_NM * _defocus(params, phi)
    dpsi_dr = Q_STEP * np.abs(2 * slope * q + 4 * np.pi * CS * LAMBDA**3 * q**3)
    with np.errstate(divide="ignore"):
        half_period = np.pi / dpsi_dr
    return np.clip(np.rint(half_period), 1, MAX_HALF_RADII).astype(int)


def pool_sum(values, half_sectors: int, half_radii: int) -> np.ndarray:
    """Sum of per-pixel values in a window around every cell.

    The window is periodic in sector and truncated in radius.
    """
    values = _pixels(values)
    if values.ndim != 1:
        raise ValueError("pool takes one pixel array")
    grid = band_grid()
    radius = np.arange(N_RADII)
    hi, lo = np.minimum(radius + half_radii, N_RADII - 1) + 1, np.maximum(radius - half_radii, 0)
    cells = np.bincount(grid.cell, weights=values, minlength=N_SECTORS * N_RADII)
    cells = cells.reshape(N_SECTORS, N_RADII)
    cells = sum(np.roll(cells, k, axis=0) for k in range(-half_sectors, half_sectors + 1))
    cum = np.pad(np.cumsum(cells, axis=1), ((0, 0), (1, 0)))
    return cum[:, hi] - cum[:, lo]


def pool(values, half_sectors: int, half_radii: int) -> np.ndarray:
    """Pixel-count-weighted window mean: pool_sum of the values over pool_sum of the counts."""
    total = pool_sum(values, half_sectors, half_radii)
    count = pool_sum(np.ones(band_grid().q.size), half_sectors, half_radii)
    mean = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    return _fill_empty(mean, count)


def _fill_empty(cell_map: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Replace cells without pixels by the mean of their two sector neighbours."""
    neighbours = 0.5 * (np.roll(cell_map, 1, axis=0) + np.roll(cell_map, -1, axis=0))
    return np.where(counts > 0, cell_map, neighbours)


def _trimmed_mean(power: np.ndarray, half_radii: np.ndarray) -> np.ndarray:
    """Mean over each cell's window after removing exactly TRIM of its pixels from the top."""
    grid = band_grid()
    dsec = np.arange(-HALF_SECTORS, HALF_SECTORS + 1)
    drad = np.arange(-MAX_HALF_RADII, MAX_HALF_RADII + 1)
    sector = (np.arange(N_SECTORS)[:, None, None, None] + dsec[None, None, :, None]) % N_SECTORS
    radius = np.arange(N_RADII)[None, :, None, None] + drad[None, None, None, :]
    in_window = (radius >= 0) & (radius < N_RADII) & (np.abs(drad) <= half_radii[:, :, None, None])
    index = grid.members[sector, np.clip(radius, 0, N_RADII - 1)]
    valid = in_window[..., None] & (index >= 0)
    vals = np.where(valid, power[index], -np.inf).reshape(N_SECTORS * N_RADII, -1)
    vals = -np.sort(-vals, axis=1)  # descending, padding last
    count = valid.reshape(vals.shape).sum(axis=1, keepdims=True)
    rank = np.arange(vals.shape[1])
    keep = np.clip(rank + 1 - TRIM * count, 0, 1) * (rank < count)  # boundary pixel counts partly
    mean = (np.where(keep > 0, vals, 0.0) * keep).sum(axis=1) / keep.sum(axis=1)
    return mean.reshape(N_SECTORS, N_RADII)


def excess_ratio(power, floor: float, params, *, clean: bool = False) -> np.ndarray:
    """Map of xi = signal power / shot floor, capped at 1000 (the value for floor == 0).

    P-bar is the trimmed local mean power divided by 0.842. A measured spectrum contains the
    floor, so xi = max(P-bar / F - 1, 0); a clean one does not, so xi = P-bar / F.
    Known limit: where the 8-radius cap cuts a ring short, xi follows the local ring phase. With
    planted xi = 1 the band mean is 3% low at f = -100 nm but 23% low at f = -20 nm.
    """
    power = _pixels(power)
    if power.ndim != 1:
        raise ValueError("excess_ratio takes one pixel array")
    if floor < 0:
        raise ValueError("floor must be non-negative")
    if floor == 0:
        return np.full((N_SECTORS, N_RADII), XI_CAP)
    ratio = _trimmed_mean(power, window_half_radii(params)) / TRIM_BIAS / floor
    return np.minimum(ratio if clean else np.maximum(ratio - 1, 0), XI_CAP)


def ring_gain(xi) -> np.ndarray:
    """gamma = (1 + xi - sqrt(1 + 2 xi)) / xi, written as (s - 1) / (s + 1) to be stable at small xi."""
    root = np.sqrt(1 + 2 * np.asarray(xi, dtype=float))
    return (root - 1) / (root + 1)


def tau2_stat(log_amp, gamma_map, params) -> np.ndarray:
    """Pooled 3 x 5 error variance of e = L - R[gamma h], shrunk toward pi^2/24 with weight n.

    tau2 = (sum e^2 + n pi^2/24) / (2 n); R is the plain linear detrend.
    """
    fitted = detrend(map_to_pixels(gamma_map) * template(params), clip=None)
    return 0.5 * (pool((_pixels(log_amp) - fitted) ** 2, 1, 2) + np.pi**2 / 24)


def compress_weights(weights) -> np.ndarray:
    """Soft compression C: divide by the median, clip to [0.2, 2], lift weak sectors.

    One pass raises every sector whose mean is below half the pre-scaling overall mean to
    exactly that level. Undefined (ValueError) for a zero median, negative or non-finite weights.
    """
    weights = _pixels(weights, "weights")
    if weights.ndim != 1 or not np.all(np.isfinite(weights)) or weights.min() < 0:
        raise ValueError("weights must be one finite, non-negative pixel array")
    median = np.median(weights)
    if median <= 0:
        raise ValueError("in-band median weight must be positive")
    clipped = np.clip(weights / median, 0.2, 2.0)
    sector = band_grid().sector
    sector_mean = np.bincount(sector, clipped) / np.bincount(sector)
    return clipped * np.maximum(1.0, 0.5 * clipped.mean() / sector_mean)[sector]


def map_to_pixels(cell_map) -> np.ndarray:
    """Bilinear cell-to-pixel map, periodic in sector, constant beyond the end radius centres.

    The 14 empty cells are first filled with the mean of their two sector neighbours.
    """
    cell_map = np.asarray(cell_map, dtype=float)
    if cell_map.shape != (N_SECTORS, N_RADII):
        raise ValueError(f"map must be [{N_SECTORS}, {N_RADII}], got {cell_map.shape}")
    grid = band_grid()
    cell_map = _fill_empty(cell_map, grid.counts)
    s0 = np.floor(grid.sector_pos)
    ds = grid.sector_pos - s0
    s0 = s0.astype(int) % N_SECTORS
    s1 = (s0 + 1) % N_SECTORS
    pos = np.clip(grid.radius_pos, 0, N_RADII - 1)
    r0 = np.minimum(np.floor(pos).astype(int), N_RADII - 2)
    dr = pos - r0
    return (1 - ds) * ((1 - dr) * cell_map[s0, r0] + dr * cell_map[s0, r0 + 1]) + ds * (
        (1 - dr) * cell_map[s1, r0] + dr * cell_map[s1, r0 + 1]
    )
