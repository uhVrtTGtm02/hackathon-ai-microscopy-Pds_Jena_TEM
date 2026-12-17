from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates, maximum_filter
from scipy.optimize import least_squares, minimize_scalar
from scipy.signal import find_peaks, peak_widths
from scipy.spatial.distance import cdist

REFS = Path(__file__).resolve().parent / "templates.npz"
N = 720
G_MIN = 0.10
DG = 0.002
MAX_NODES = 14
MIN_PROM = 0.035  # minimum prominence relative to the strongest signal
MAX_REL_SHIFT = 0.035  # allow 3.5% either way
BEAM = 96  # keep the best 96 matches at each step
STO_ROTATION = 36.87  # second STO domain in degrees
LAG = np.arange(N) * 360.0 / N
LAG_MASK = (LAG >= 12) & (LAG <= 168)
# Au, Si and STO reflections for these views
# a in Å, then (hkl, weight)
REF = {
    "au": (
        4.078,
        [
            ("111", 1),
            ("200", 0.85),
            ("220", 1),
            ("311", 0.7),
            ("222", 0.6),
            ("400", 0.45),
            ("331", 0.25),
            ("420", 0.25),
        ],
    ),
    "si": (
        5.431,
        [
            ("111", 1),
            ("220", 1),
            ("311", 0.9),
            ("400", 0.55),
            ("331", 0.6),
            ("422", 0.45),
            ("333", 0.25),
            ("440", 0.25),
        ],
    ),
    "sto": (
        3.905,
        [
            ("110", 1),
            ("200", 1),
            ("100", 0.1),
            ("210", 0.2),
            ("220", 0.25),
            ("300", 0.1),
            ("310", 0.2),
            ("400", 0.2),
        ],
    ),
}


def read_pattern(folder, row):
    with np.load(folder / row["file"]) as data:
        return data["pattern"].astype(float)


def norm_hkl(h):
    return np.linalg.norm([int(i) for i in h])


def center(im):
    y, x = np.indices(im.shape)
    cx, cy = (np.array(im.shape[::-1]) - 1) / 2
    w = im * (np.hypot(x - cx, y - cy) <= 6)
    if w.sum() <= 0:
        raise ValueError("Central beam missing")
    return np.array([(w * x).sum(), (w * y).sum()]) / w.sum()


def angles(m, hkl):
    target = sorted(map(int, hkl))
    phi = []
    for h in range(-4, 5):
        for l in range(-4, 5):
            if m == "sto":
                if sorted([abs(h), abs(l), 0]) == target:
                    u = np.degrees(np.arctan2(l, h))
                    phi.append(u)
                    if STO_ROTATION is not None:
                        phi.append(u + STO_ROTATION)
            elif sorted([abs(h), abs(h), abs(l)]) == target:
                phi.append(np.degrees(np.arctan2(l, np.sqrt(2) * h)))
    return np.array(phi) % 360


def template(m, hkl, k, r):
    a = angles(m, hkl)
    spikes = np.zeros(N)
    np.add.at(spikes, np.rint(a * N / 360).astype(int) % N, 1)
    width = np.clip(np.degrees(1.6 * k / r), 1.2, 6)
    return gaussian_filter1d(spikes, width * N / 360, mode="wrap")


# %% Shifting a profile is the same as rotating the ring
def covariance(F, i, j):
    # last axis is the shift, 0 to 359.5 degrees
    return np.fft.irfft(F[i].conj() * F[j], n=N, axis=-1) / (N - 1)


def tensor(x):
    # one row per ring
    y = x - x.mean(1, keepdims=True)
    F = np.fft.rfft(y, axis=1)
    ids = np.arange(len(y))
    C = covariance(F, ids[:, None], ids[None, :])
    sd = np.sqrt(np.maximum(C[ids, ids, 0], 0))
    return C, C / np.maximum(sd[:, None, None] * sd[None, :, None], 1e-14)


# %% Unwrap the image and find the rings
def discover(im, k, c):
    x, y = c
    g = np.arange(G_MIN, min(x, y, im.shape[1] - 1 - x, im.shape[0] - 1 - y) * k, DG)
    if len(g) < 10:
        raise ValueError("Insufficient radial coverage")
    t = np.deg2rad(LAG)
    raw = map_coordinates(
        im, [y + g[:, None] / k * np.sin(t), x + g[:, None] / k * np.cos(t)], order=1
    )
    X = np.log1p(raw)
    X -= X.mean(1, keepdims=True)
    var = (X * X).sum(1) / (N - 1)
    opp = (X * np.roll(X, N // 2, axis=1)).sum(1) / (N - 1)
    # Most spots have a partner at 180 degrees.
    # Keep some variance in case one spot is weak.
    signal = gaussian_filter1d(0.8 * np.maximum(opp, 0) + 0.2 * var, max(0.75, 0.35 * k / DG))
    ids, props = find_peaks(
        signal,
        distance=max(2, round(1.7 * k / DG)),
        prominence=max(1e-10, MIN_PROM * signal.max()),
    )
    widths = peak_widths(signal, ids)[0] * DG if len(ids) else []
    nodes = []
    profiles = []
    for ix in sorted(np.argsort(-props["prominences"])[:MAX_NODES]):
        j = ids[ix]
        prominence = props["prominences"][ix]
        # Refine the peak using both sides of the beam
        # Subtract the median on each circle first
        half = np.clip(0.75 * widths[ix], max(0.006, 1.1 * k), max(0.023, 2 * k))
        if len(ids) > 1:
            half = min(half, 0.45 * DG * min(abs(ids[ids != j] - j)))
        band = np.flatnonzero(abs(g - g[j]) <= max(half, 1.01 * DG))
        P = raw[band]
        E = np.maximum(P - np.median(P, axis=1, keepdims=True), 0)
        mass = np.sqrt(E * np.roll(E, N // 2, axis=1)).sum(1)
        mass = np.maximum(mass - np.min(mass), 0)
        r = float(mass @ g[band] / mass.sum()) if mass.sum() > 0 else g[j]
        w = np.exp(-0.5 * ((g - r) / max(0.0025, 0.65 * k)) ** 2)
        w /= w.sum()
        profile = np.einsum("i,ij->j", w, X)
        profiles.append(profile)
        nodes.append(
            dict(
                id=len(nodes),
                g=r,
                bin_g=g[j],
                width=widths[ix],
                prominence=prominence,
                intensity=raw[j].mean(),
                variance=var[j],
                opposite_cov=opp[j],
                strength=np.sqrt(prominence / max(signal.max(), 1e-12)),
                edge_truncated=bool(g[-1] - g[j] < half),
            )
        )
    C, R = tensor(np.array(profiles).reshape(-1, N))
    return g, nodes, R, raw, signal, np.asarray(profiles), X


def curve_features(R):
    # Average clockwise and anticlockwise shifts
    A = 0.5 * (R[..., LAG_MASK] + R[..., (-np.flatnonzero(LAG_MASK)) % N])
    A = A - A.mean(-1, keepdims=True)
    return A / np.maximum(np.linalg.norm(A, axis=-1, keepdims=True), 1e-12)


# %% Match the rings in order of increasing radius
# We can skip a peak if it does not fit
def reference(m, k, limit):
    a, fam = REF[m]
    # Au and Si [1,-1,0], STO [001]
    refs = sorted(
        [
            (norm_hkl(h), h, w)
            for h, w in fam
            if G_MIN <= norm_hkl(h) / a <= limit and len(angles(m, h))
        ]
    )
    if not refs:
        return [], np.empty((0, 0, N))
    T = np.array([template(m, h, k, q / a) for q, h, w in refs])
    return refs, tensor(T)[1]


def fit_a(nodes, refs, pairs, k):
    if not pairs:
        return np.nan
    roots = np.array([refs[j][0] for i, j in pairs])
    g = np.array([nodes[i]["g"] for i, j in pairs])
    w = np.sqrt([nodes[i]["strength"] for i, j in pairs])
    return float(
        least_squares(
            lambda a: w * (roots / a[0] - g),
            [np.median(roots / g)],
            loss="soft_l1",
            f_scale=max(0.0015, 0.25 * k),
            bounds=(2, 8),
        ).x[0]
    )


def match(nodes, R, m, k, limit):
    a0 = REF[m][0]
    refs, T = reference(m, k, limit)
    # Compare the curves only for plausible ring pairs
    O = curve_features(R)
    H = curve_features(T)
    denom = sum(x["strength"] for x in nodes) or 1.0
    total = sum(x[2] for x in refs) or 1.0
    eligible = []
    for i, x in enumerate(nodes):
        eligible.append(
            [
                j
                for j, (root, h, w) in enumerate(refs)
                if abs(root / x["g"] / a0 - 1) <= MAX_REL_SHIFT
            ]
        )
    memo = {}

    def similarity(i, j, u, v):
        key = (i, j, u, v)
        if key not in memo:
            memo[key] = float(np.clip(O[i, u] @ H[j, v], -1, 1))
        return memo[key]

    def objective(pairs):
        if not pairs:
            return (0.0, 0.0, np.nan, np.nan)
        root = np.array([refs[j][0] for i, j in pairs])
        q = np.array([nodes[i]["g"] for i, j in pairs])
        weight = np.array(
            [0.62 * nodes[i]["strength"] / denom + 0.38 * refs[j][2] / total for i, j in pairs]
        )
        inv_a = np.sum(root * q * weight) / np.sum(root**2 * weight)
        sigma = max(0.003, 0.55 * k)
        # Prefer rings that give a similar value of a
        quality = np.exp(
            -0.5 * ((root * inv_a - q) / sigma) ** 2 - 0.5 * ((1 / inv_a / a0 - 1) / 0.024) ** 2
        )
        wt = quality * weight
        radial = wt.sum()
        auto = sum(w * max(0.0, similarity(i, j, i, j)) for (i, j), w in zip(pairs, wt)) / max(
            radial, 1e-12
        )
        cross = mass = 0.0
        for s, (i, j) in enumerate(pairs):
            for t, (u, v) in enumerate(pairs[:s]):
                if abs(q[s] - q[t]) < max(0.012, 2 * k):
                    continue
                z = np.sqrt(wt[s] * wt[t])
                cross += z * max(0.0, similarity(i, j, u, v))
                mass += z
        cross = cross / mass if mass > 1e-12 else np.nan
        score = radial * (0.65 + 0.35 * auto)
        if np.isfinite(cross):
            score = radial * (0.50 + 0.20 * auto + 0.30 * cross)
        return score, radial, auto, cross

    states = [()]
    for i, options in enumerate(eligible):
        if not options:
            continue
        nxt = states + [p + ((i, j),) for p in states for j in options if not p or j > p[-1][1]]
        states = sorted(nxt, key=lambda p: objective(p)[0], reverse=True)[:BEAM]
    pairs = states[0]
    score, radial, auto, cross = objective(pairs)
    est = fit_a(nodes, refs, pairs, k)
    loo = (
        max(
            (
                abs(fit_a(nodes, refs, pairs[:i] + pairs[i + 1 :], k) - est)
                for i in range(len(pairs))
            ),
            default=np.nan,
        )
        if len(pairs) > 1
        else np.nan
    )
    return dict(
        material=m,
        score=score,
        a_A=est,
        n_match=len(pairs),
        loo_A=loo,
        assignment=" ".join(f"{i}:{refs[j][1]}" for i, j in pairs),
        pairs=pairs,
        cross_sim=cross,
    )


def summarise(results, nodes):
    ranked = sorted(results, key=lambda z: -z["score"])
    z = ranked[0]
    gap = z["score"] - ranked[1]["score"]
    ok = gap > 1e-8 and z["score"] > 0.04
    flags = []
    if not ok:
        flags.append("unresolved")
    if gap < 0.10:
        flags.append("small margin")
    if z["n_match"] < 2:
        flags.append("single or no family")
    if z["loo_A"] > 0.005:
        flags.append("sensitive to family removal")
    if any(nodes[i]["edge_truncated"] for i, j in z["pairs"]):
        flags.append("edge truncation")
    if not np.isfinite(z["cross_sim"]):
        flags.append("no usable cross edge")
    return dict(
        specimen=z["material"] if ok else "",
        a_A=z["a_A"] if ok else np.nan,
        review=" / ".join(flags),
        n_match=z["n_match"],
        loo_A=z["loo_A"],
        assignment=z["assignment"],
    )


# %% Second check using opposite spots
MAX_SPOTS = 48
Z_MIN = 5.0


def refine(im, x, y):
    # Fit a Gaussian plus a tilted background in this patch
    patch = im[y - 4 : y + 5, x - 4 : x + 5]
    patch = patch / max(patch.max(), 1e-12)
    v, u = np.mgrid[-4:5, -4:5]
    b = np.median(patch)

    def residual(t):
        dx, dy, sx, sy, amp, b0, bx, by = t
        return (
            b0
            + bx * u
            + by * v
            + amp * np.exp(-0.5 * (((u - dx) / sx) ** 2 + ((v - dy) / sy) ** 2))
            - patch
        ).ravel()

    fit = least_squares(
        residual,
        [0, 0, 1.4, 1.4, max(0.02, 1 - b), b, 0, 0],
        bounds=([-2, -2, 0.45, 0.45, 0, -1, -1, -1], [2, 2, 4, 4, 3, 2, 1, 1]),
        loss="soft_l1",
        f_scale=0.08,
        max_nfev=70,
    )
    dx, dy, sx, sy, amp = fit.x[:5]
    err = np.sqrt(np.mean(fit.fun**2)) / max(amp, 1e-8)
    ok = fit.success and max(abs(dx), abs(dy)) < 1.98 and err < 0.45
    return (x + dx if ok else x, y + dy if ok else y, float(err), ok)


def detect(im, c, k):
    y, x = np.indices(im.shape)
    r = np.hypot(x - c[0], y - c[1])
    # Square root so the bright spots dominate less
    a = np.sqrt(im)
    blur = np.clip(0.009 / k, 0.85, 2.4)
    d = gaussian_filter(a, blur) - gaussian_filter(a, 4 * blur)
    valid = (r * k >= G_MIN) & (x >= 4) & (y >= 4) & (x < im.shape[1] - 4) & (y < im.shape[0] - 4)
    noise = np.median(abs(d[valid] - np.median(d[valid]))) * 1.4826
    floor = max(noise * 0.45, np.percentile(abs(d[valid]), 99.9) * 0.018, 1e-12)
    z = np.zeros_like(d)
    rings = (r // 8).astype(int)
    for i in np.unique(rings[valid]):
        m = valid & (rings == i)
        v = d[m]
        med = np.median(v)
        z[m] = (v - med) / max(floor, 1.4826 * np.median(abs(v - med)))
    yy, xx = np.where(valid & (d == maximum_filter(d, 9)) & (z >= Z_MIN) & (d > 0))
    rows = []
    for j in np.argsort(-d[yy, xx])[:MAX_SPOTS]:
        X, Y, err, ok = refine(im, xx[j], yy[j])
        rows.append([X, Y, z[yy[j], xx[j]], d[yy[j], xx[j]], err, ok])
    df = pd.DataFrame(rows, columns=["x", "y", "contrast_z", "response", "fit_error", "fit_ok"])
    pts = df[["x", "y"]].to_numpy(float)
    if len(pts):
        dist = cdist(pts, 2 * c - pts)
        near = dist.argmin(axis=1)
        ids = np.arange(len(pts))
        paired = (near[near] == ids) & (dist[ids, near] < 3.0) & (near != ids)
        df["opposite_id"] = np.where(paired, near, -1)
        df["paired"] = paired
        # Half the distance between spots is less sensitive to the beam centre
        radii = np.linalg.norm(pts - c, axis=1)
        radii[paired] = 0.5 * np.linalg.norm((pts - pts[near])[paired], axis=1)
        df["g_invA"] = radii * k
        df["angle_deg"] = np.degrees(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])) % 360
        df["d_A"] = 1 / df.g_invA
    else:
        for name in ["opposite_id", "paired", "g_invA", "angle_deg", "d_A"]:
            df[name] = []
    return df, d


# %% Template fit at the same camera length
MATS = list(REF)
A0 = {m: REF[m][0] for m in MATS}
CAM = [600, 800, 1000, 1500, 2000]
K = dict(zip(CAM, [0.01142205, 0.00856654, 0.00685323, 0.00456882, 0.00342661]))
Y, X = np.indices((256, 256), dtype=float) - 127.5
R = np.hypot(X, Y)


def norm(x):
    return x / max(np.linalg.norm(x), 1e-14)


@lru_cache(60)
def tmpl(m, cam, field=0):
    with np.load(REFS, allow_pickle=False) as data:
        return data[f"{m}_{cam}_{field}"].astype(float)


def feature(im, cam):
    # Skip the central beam and halo, keep the corners
    idx = R * K[cam] > 0.22
    a = np.sqrt(np.maximum(im[idx], 0))
    return norm(a - a.mean())


def centered(im, c):
    return map_coordinates(im, [Y + c[1], X + c[0]], order=1, mode="constant")


def ps(im, k):
    # Remove the mean on each ring before checking rotations
    g = np.arange(0.20, 127 * k, k)
    t = np.arange(360) * np.pi / 180.0
    z = map_coordinates(
        np.sqrt(im),
        [127.5 + g[:, None] / k * np.sin(t), 127.5 + g[:, None] / k * np.cos(t)],
        order=1,
    )
    z -= z.mean(1, keepdims=True)
    return np.fft.rfft(norm(z), axis=1)


def scale_fit(obs, cam, mat, angle=0):
    # Sample the bright regions plus a sparse grid
    # Larger radius means smaller a, so sample the reference at r * a / a0
    ref = np.sqrt(tmpl(mat, cam))
    good = (R * K[cam] > 0.21) & (R < 122)
    idx = good & (
        (np.indices(R.shape)[0] % 4 == 0) & (np.indices(R.shape)[1] % 4 == 0)
        | (obs > np.percentile(obs[good], 94))
    )
    u = np.sqrt(obs[idx])
    u = norm(u - u.mean())
    t = np.deg2rad(angle)
    x = X[idx] * np.cos(t) + Y[idx] * np.sin(t)
    y = -X[idx] * np.sin(t) + Y[idx] * np.cos(t)

    def loss(s):
        z = map_coordinates(ref, [127.5 + s * y, 127.5 + s * x], order=1)
        return -u @ norm(z - z.mean())

    fit = minimize_scalar(
        loss, bounds=(0.967, 1.033), method="bounded", options={"xatol": 1.0e-6}
    )
    return A0[mat] * fit.x, -fit.fun


def spot_index(df, k):
    # Count each pair once
    take = df[(df.opposite_id > df.index) & (df.g_invA > 0.20)]
    g = take.g_invA.to_numpy()
    scores = {}
    fits = {}
    counts = {}
    for m in MATS:
        roots = np.array([norm_hkl(h) for h, _ in REF[m][1]])
        aa = np.linspace(0.97, 1.03, 121) * A0[m]
        if not len(g):
            scores[m] = 0
            fits[m] = np.nan
            counts[m] = 0
            continue
        w = take.response.to_numpy() ** 0.5 * np.where(take.fit_ok, 1, 0.25)
        diff = abs(g[None, :, None] - roots[None, None, :] / aa[:, None, None])
        sigma = max(0.003, k * 0.45)
        kernel = np.exp(-0.5 * (diff.min(2) / sigma) ** 2)
        sc = (kernel @ w) / w.sum() * np.exp(-0.5 * ((aa / A0[m] - 1) / 0.022) ** 2)
        j = sc.argmax()
        scores[m] = sc[j]
        obs = roots[diff[j].argmin(1)] / g
        keep = kernel[j] > 0.1
        counts[m] = len(set(roots[diff[j].argmin(1)][keep]))
        if keep.any():
            r = obs[keep]
            wt = w[keep]
            fit = np.median(r)
            for _ in range(5):
                fit = np.average(r, weights=wt / np.hypot(0.008, r - fit))
            fits[m] = fit
        else:
            fits[m] = np.nan
    m = max(scores, key=scores.get)
    return m, fits[m], counts[m], scores


# %% Put the fits together
def analyse(im, row):
    cam = float(row["camera_length_mm"])
    k = float(row["k_per_px_invA"])
    if cam not in K or not np.isfinite(k) or abs(k - K[cam]) > 1e-7:
        raise ValueError("Unexpected calibration")
    cam = int(cam)
    c = center(im)
    g, nodes, Q, *_ = discover(im, k, c)
    cand = [match(nodes, Q, m, k, g[-1]) for m in MATS]
    graph = summarise(cand, nodes)
    gm, ga = graph["specimen"], graph["a_A"]
    obs = np.maximum(centered(im, c), 0)
    f = feature(obs, cam)
    z = ps(obs, K[cam])
    sims, rot, angle = {}, {}, {}
    for m in MATS:
        ref = tmpl(m, cam)
        sims[m] = f @ feature(ref, cam)
        corr = np.fft.irfft(np.sum(z * np.conj(ps(ref, K[cam])), axis=0), n=360)
        rot[m] = corr.max()
        angle[m] = int(corr.argmax())
    m = max(sims, key=sims.get)
    rm = max(rot, key=rot.get)
    fixed = scale_fit(obs, cam, m)[0] * K[cam] / k
    rotated = scale_fit(obs, cam, rm, angle[rm])[0] * K[cam] / k
    spots, _ = detect(im, c, k)
    sm, sa, nfam, _ = spot_index(spots, k)
    mat = gm or sm
    geom = ga if gm and np.isfinite(ga) else (sa if mat == sm else np.nan)
    if (
        mat == sm
        and np.isfinite(sa)
        and np.isfinite(geom)
        and nfam >= 2
        and abs(sa - geom) < 0.012
    ):
        geom = np.median([geom, sa])
    # Fall back on geometry if the template match is weak
    gap = sims[m] - sorted(sims.values())[-2]
    gate = sims[m] > 0.78 and gap > 0.09 and abs(fixed - A0[m]) < 0.025
    label, value = (m, fixed) if gate else (mat, geom)
    # Only take the median over fits for the same material
    vals = [rotated] + [x for lab, x in [(gm, ga), (sm, sa)] if lab == rm and np.isfinite(x)]
    median = float(np.median(vals))
    review = bool(
        graph["review"] or not gate or len({label, rm, gm, sm}) > 1 or np.ptp(vals) >= 0.02
    )
    ids = [int(p.split(":")[0]) for p in graph["assignment"].split()]
    radii = " ".join(str(nodes[i]["g"]) for i in ids)
    return dict(
        radii=radii,
        possible_pairs=len(ids) * (len(ids) - 1) // 2,
        max_change_A=graph["loo_A"],
        median_inputs=len(vals),
        specimen=label,
        a_A=value,
        method="fixed_scale" if gate else "geometry",
        aligned_material=rm,
        median_a=median,
        rotation_deg=angle[rm],
        rotated_a=rotated,
        camera_mm=cam,
        calibration=k,
        template_corr=sims[m],
        margin=gap,
        graph_material=gm,
        graph_a=ga,
        spot_material=sm,
        spot_a=sa,
        families=graph["n_match"],
        assignment=graph["assignment"],
        graph_note=graph["review"],
        review=review,
    )
