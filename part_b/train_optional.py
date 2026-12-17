# %% Extra test. Can we tell the material from the rings alone?
from diffraction import read_pattern
from scipy.ndimage import affine_transform, gaussian_filter, gaussian_filter1d
from scipy.signal import find_peaks
from diffraction import REF, A0, CAM, K, X, Y, R, tmpl, discover, center, norm_hkl, tensor

import numpy as np
import pandas as pd

DEVICE = "auto"  # 'cpu', 'cuda:0' etc.
SEED = 42
EPOCHS, PATIENCE, BATCH, LR = 45, 8, 64, 0.003
HIDDEN = 48
METHODS = ["nodes", "self", "gnn"]  # no angular edges, self only, all edges
MATS = ["au", "si", "sto"]
N = 720
LAG = np.arange(N) * 360.0 / N
GRID = np.arange(0.10, 1.481, 0.02)
AG = np.arange(0.0, 91.0, 5.0)


def angles(m, hkl, STO_ROTATION):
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


def strongest(curve):
    ids, info = find_peaks(curve[: N // 2 + 1], prominence=0.05)
    ids = [int(i) for i in ids if 6 <= LAG[i] <= 174 and curve[i] > 0.05]
    return sorted(ids, key=lambda i: -curve[i])[:8]


def graph_data(nodes, R):
    edges = []
    for i in range(len(nodes)):
        for j in range(i, len(nodes)):
            a = R[i, j]
            q = strongest(a)
            edges.append(
                dict(
                    source=i,
                    target=j,
                    kind="auto" if i == j else "cross",
                    peak_lags_deg=",".join(f"{LAG[l]:g}" for l in q),
                    peak_heights=",".join(f"{a[l]:.4f}" for l in q),
                    peak_strength=float(a[q[0]]) if q else 0.0,
                )
            )
    return edges


def graph(g, strength, edges):
    g = np.asarray(g, float)
    strength = np.clip(np.asarray(strength, float), 0.001, 1.0)
    if not len(g) or not np.isfinite(g + strength).all() or min(g) <= 0:
        raise ValueError("Invalid nodes")
    # Use the radius itself and a few neighbouring bins.
    x = np.c_[g, strength, np.exp(-0.5 * ((g[:, None] - GRID) / 0.014) ** 2)]
    pairs = []
    feat = []
    for e in edges:
        i, j = int(e["source"]), int(e["target"])
        if not (0 <= i < len(g) and 0 <= j < len(g)):
            raise ValueError("Bad node index")

        def vals(key):
            v = str(e[key]).strip()
            return np.array([float(w) for w in v.split(",")]) if v else np.empty(0)

        theta = vals("peak_lags_deg")
        h = vals("peak_heights")
        if len(theta) != len(h):
            raise ValueError("Unpaired angular peaks")
        # Fold the angles into 0 to 90 degrees.
        theta = np.minimum(theta, 180 - theta)
        bins = np.max(
            h[:, None] * np.exp(-0.5 * ((theta[:, None] - AG) / 3.0) ** 2), axis=0, initial=0.0
        )
        feature = np.r_[float(i == j), abs(g[i] - g[j]), min(g[i], g[j]) / max(g[i], g[j]), bins]
        pairs.append((i, j))
        feat.append(feature)
        if i != j:
            pairs.append((j, i))
            feat.append(feature)
    idx = np.asarray(pairs, dtype=np.int64).reshape(-1, 2).T
    if len(set(pairs)) != len(g) ** 2 or len(pairs) != len(g) ** 2:
        raise ValueError("Missing ring pairs or self correlations")
    ed = np.array(feat, dtype=np.float32)
    if not np.isfinite(ed).all():
        raise ValueError("Nonfinite edge")
    return dict(x=x.astype("f4"), edge_index=idx, edge_attr=ed)


def batch(graphs, mode):
    x = np.concatenate([q["x"] for q in graphs])
    sizes = np.array([len(q["x"]) for q in graphs])
    owner = np.repeat(np.arange(len(graphs)), sizes)
    pool = x[:, 1] ** 2
    pool = pool / np.bincount(owner, pool)[owner]
    links = np.concatenate(
        [q["edge_index"] + o for q, o in zip(graphs, np.cumsum(sizes) - sizes)], 1
    )
    i, j = links
    select = (i == j) if mode == "self" else np.ones(i.size, bool)
    if mode == "nodes":
        select[:] = False
    e = np.concatenate([q["edge_attr"] for q in graphs])[select]
    i = i[select]
    j = j[select]
    w = x[j, 1] * (1 + 2 * e[:, 0])
    w = w / np.maximum(np.bincount(i, w, minlength=len(x))[i], 1e-10)
    z = np.concatenate((x[j], e), axis=1)
    return (x, z, i, w[:, None].astype("f4"), owner, pool[:, None].astype("f4"), len(graphs))


def init(sample, seed):
    rng = np.random.default_rng(seed)
    nx = sample["x"].shape[1]
    ne = sample["edge_attr"].shape[1]

    def layer(a, b):
        return [rng.normal(0, np.sqrt(2 / a), (a, b)).astype("f4"), np.zeros(b, "f4")]

    return layer(nx + ne, HIDDEN) + layer(nx + HIDDEN, HIDDEN) + layer(HIDDEN, 3)


def softmax(z):
    p = np.exp(z - z.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


# Same network in NumPy so it runs without torch.
def numpy_net(P, b, y=None):
    x, z, i, w, owner, pool, n = b
    M, bm, U, bu, V, bv = P
    msg = np.maximum(0, z @ M + bm)
    ag = np.zeros((len(x), M.shape[1]), "f4")
    np.add.at(ag, i, msg * w)
    full = np.c_[x, ag]
    h = np.maximum(0, full @ U + bu)
    glob = np.zeros((n, h.shape[1]), "f4")
    np.add.at(glob, owner, h * pool)
    p = softmax(glob @ V + bv)
    if y is None:
        return p
    dz = p.copy()
    dz[np.arange(n), y] -= 1
    dz /= n
    dh = (dz @ V.T)[owner] * pool * (h > 0)
    dm = (dh @ U[len(x[0]) :].T)[i] * w * (msg > 0)
    return [z.T @ dm, dm.sum(0), full.T @ dh, dh.sum(0), glob.T @ dz, dz.sum(0)]


def torch_net(P, b):
    import torch

    x, z, i, w, owner, pool, n = b
    M, bm, U, bu, V, bv = P
    msg = torch.relu(z @ M + bm)
    ag = x.new_zeros((len(x), M.shape[1])).index_add(0, i, msg * w)
    h = torch.relu(torch.cat([x, ag], dim=1) @ U + bu)
    glob = x.new_zeros((n, h.shape[1])).index_add(0, owner, h * pool)
    return glob @ V + bv


def predict(P, data, mode):
    return np.concatenate(
        [numpy_net(P, batch(data[i : i + BATCH], mode)) for i in range(0, len(data), BATCH)]
    )


def fit(train, val, mode, backend):
    g, y, _ = train
    vg, vy, _ = val
    P = init(g[0], SEED)
    rng = np.random.default_rng(SEED)
    if backend == "torch":
        import torch

        torch.manual_seed(SEED)
        device = ("cuda" if torch.cuda.is_available() else "cpu") if DEVICE == "auto" else DEVICE
        Q = [torch.nn.Parameter(torch.tensor(w, device=device)) for w in P]
        opt = torch.optim.Adam(Q, lr=LR)
        print("PyTorch device", device)
        # Check the first batch against NumPy.
        b = batch(g[:4], mode)

        def tb(b):
            return tuple(torch.as_tensor(u, device=device) for u in b[:-1]) + (b[-1],)

        with torch.no_grad():
            check = torch.softmax(torch_net(Q, tb(b)), dim=1).cpu().numpy()
        np.testing.assert_allclose(check, numpy_net(P, b), atol=2e-5)
    else:
        first = [np.zeros_like(u) for u in P]
        second = [np.zeros_like(u) for u in P]
        step = 0
    best = float("inf")
    history = []
    saved = None
    when = 0
    for epoch in range(1, EPOCHS + 1):
        order = rng.permutation(len(g))
        for start in range(0, len(g), BATCH):
            idx = order[start : start + BATCH]
            b = batch([g[q] for q in idx], mode)
            if backend == "torch":
                opt.zero_grad()
                loss = torch.nn.functional.cross_entropy(
                    torch_net(Q, tb(b)), torch.as_tensor(y[idx], device=device)
                )
                loss.backward()
                opt.step()
            else:
                grads = numpy_net(P, b, y[idx])
                step += 1
                for a, d, m, v in zip(P, grads, first, second):
                    m *= 0.9
                    m += 0.1 * d
                    v *= 0.999
                    v += 0.001 * d * d
                    a -= LR * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1.0e-8)
        if backend == "torch":
            P = [q.detach().cpu().numpy().copy() for q in Q]
        prob = predict(P, vg, mode)
        err = -np.log(prob[np.arange(len(vy)), vy].clip(1e-9)).mean()
        acc = (prob.argmax(1) == vy).mean()
        history.append(dict(method=mode, epoch=epoch, val_loss=err, val_accuracy=acc))
        if err < best - 1.0e-5:
            best = err
            saved = [u.copy() for u in P]
            when = epoch
        if epoch == 1 or epoch % 5 == 0:
            print(mode, epoch, "validation loss %.4f, accuracy %.3f" % (err, acc))
        if epoch - when >= PATIENCE:
            break
    if saved is None:
        raise RuntimeError("No finite model")
    return saved, history


# %% Make the profiles directly, skipping spot detection.
def synthetic(m, rng):
    a0, fam = REF[m]
    a = a0 * rng.uniform(0.978, 1.022)
    cam = int(rng.choice([600, 800, 1000, 1500, 2000]))
    limit = 1.456 * 600 / cam
    rot = rng.uniform(0, 360)
    domain = rng.uniform(18, 45)
    noise = rng.uniform(0.03, 0.38)
    rings = []

    def profile(phi):
        spikes = np.zeros(N)
        np.add.at(
            spikes, np.rint((phi + rot) * N / 360).astype(int) % N, rng.uniform(0.5, 1.4, len(phi))
        )
        p = gaussian_filter1d(spikes, rng.uniform(1.6, 6), mode="wrap")
        return p / max(p.max(), 1e-8) + rng.normal(0, noise, N)

    for h, w in fam:
        r = norm_hkl(h) / a
        if r > limit or rng.random() > 0.62 + 0.37 * w:
            continue
        phi = angles(m, h, domain)
        if not len(phi):
            continue
        keep = rng.random(len(phi)) > 0.1
        if keep.any():
            phi = phi[keep]
        q = r + rng.normal(0, rng.uniform(0.0005, 0.004))
        if q < limit:
            rings.append((q, np.sqrt(w) * rng.uniform(0.52, 1.2), profile(phi)))
    if not rings:
        return synthetic(m, rng)
    for _ in range(int(rng.integers(0, 9))):
        q = rng.uniform(0.105, limit)
        if min(abs(q - b[0]) for b in rings) < 0.015:
            continue
        y = gaussian_filter1d(rng.normal(size=N), rng.uniform(1, 4), mode="wrap")
        if rng.random() < 0.5:
            y = y + np.roll(y, N // 2)
        rings.append((q, rng.uniform(0.15, 0.55), y))
    rings = sorted(sorted(rings, key=lambda b: -b[1])[:14], key=lambda b: b[0])
    g, s, x = map(np.asarray, zip(*rings))
    R = tensor(x)[1]
    return graph(g, s / s.max(), graph_data(g, R)), dict(
        material=m, simulated_a=a, camera=cam, noise=noise
    )


def dataset(per_class, seed):
    rng = np.random.default_rng(seed)
    graphs = []
    labels = []
    info = []
    for j, m in enumerate(MATS):
        for _ in range(per_class):
            g, row = synthetic(m, rng)
            graphs.append(g)
            labels.append(j)
            info.append(row)
    return graphs, np.array(labels, dtype=np.int64), pd.DataFrame(info)


# %% Start from TEM-view images. Use a different field for each split.
GROUPS = [
    "default",
    "different_field",
    "scale",
    "rotation",
    "shift_blur",
    "calibration",
    "missing_sector",
    "combined",
]


def generate(group, idx, dose, cam, m, field=None, seed=8675309):
    rng = np.random.default_rng(seed + idx * 31 + GROUPS.index(group))
    if field is None:
        field = 3 if group in ["different_field", "combined"] else 0
    im = tmpl(m, cam, field).copy()
    f = rng.uniform(0.984, 1.016) if group in ["scale", "combined"] else 1.0
    t = rng.uniform(0, np.pi) if group in ["rotation", "combined"] else 0.0
    k = K[cam]
    if group == "calibration":
        k *= rng.uniform(0.994, 1.006)
    shift = rng.uniform(-1.3, 1.3, 2) if group in ["shift_blur", "combined"] else np.zeros(2)
    if f != 1 or t or shift.any():
        M = f * np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        im = affine_transform(im, M, offset=127.5 - M @ (127.5 + shift), order=1, mode="constant")
    if shift.any():
        im = gaussian_filter(im, rng.uniform(0.25, 0.85))
    if group in ["missing_sector", "combined"]:
        ang = rng.uniform(0, np.pi)
        im[(abs(np.sin(np.arctan2(Y, X) - ang)) < 0.32) & (R * k > 0.17)] = 0
    im = im / im.mean()
    im = rng.poisson(im * dose) if dose else im * tmpl(m, cam, field).mean()
    return im, (m, A0[m] * f), k, field


def extract(im, k):
    _, nodes, R, *_ = discover(im, k, center(im))
    if not nodes:
        return graph([0.1], [0.001], [dict(source=0, target=0, peak_lags_deg="", peak_heights="")])
    return graph([n["g"] for n in nodes], [n["strength"] for n in nodes], graph_data(nodes, R))


def image_data(field, repeat, quick):
    graphs = []
    labels = []
    info = []
    for i in range(repeat * 60):
        cam = CAM[(i // 12) % 5]
        dose = [50, 200, 1000, 0][i % 4]
        m = MATS[(i // 4) % 3]
        group = ["combined", "scale", "rotation", "shift_blur", "missing_sector", "combined"][
            (i // 60 + i % 4 + field) % 6
        ]
        im, _, k, _ = generate(
            group, i, dose, cam, m, field, seed=(41600 if quick else 8541600) + field * 200000
        )
        graphs.append(extract(im, k))
        labels.append(MATS.index(m))
        info.append(
            dict(field=field, camera_mm=cam, dose=dose or "noise-free", specimen=m, group=group)
        )
    return graphs, np.array(labels, dtype=np.int64), pd.DataFrame(info)


# %% Compare nodes alone, self correlations and the full graph
def train_models(folder, results, source, backend="numpy", quick=False):
    global SEED, EPOCHS
    if source not in ("images","profiles") or backend not in ("numpy","torch"):
        raise ValueError("Check source and backend in train.py")
    EPOCHS = 3 if quick else 45
    out = results / ("training_" + source + ("_quick" if quick else ""))
    out.mkdir(parents=True, exist_ok=True)
    print("Training on", source, "using", backend)
    seeds = [42]
    if source == "images":
        repeats = (1, 1, 1) if quick else (20, 5, 6)
        if not quick:
            seeds = [42, 73, 109]
        train, val, test = [image_data(i, r, quick) for i, r in enumerate(repeats, 1)]
    else:
        sizes = (20, 10, 10) if quick else (500, 100, 100)
        train, val, test = [dataset(n, 43 + i) for i, n in enumerate(sizes)]
    challenge = []
    names = []
    # Use the challenge cases for prediction only
    cases = pd.read_csv(folder / "cases.csv",dtype=str,keep_default_na=False)
    if "part" in cases:
        cases = cases[cases.part == "diffraction"]
    for row in cases.to_dict("records"):
        challenge.append(extract(read_pattern(folder,row),float(row["k_per_px_invA"])))
        names.append(row["case"])
    public = pd.DataFrame({"case": names})
    history = []
    metrics = []
    graphs, y, bench = test
    for SEED in seeds:
        for method in METHODS:
            weights, hist = fit(train, val, method, backend)
            key = f"{method}_{SEED}"
            np.savez(out / (key + ".npz"), *weights)
            history.extend(dict(seed=SEED, **r) for r in hist)
            predicted = predict(weights, graphs, method).argmax(1)
            bench[key] = np.array(MATS)[predicted]
            cm = np.zeros((3, 3), int)
            np.add.at(cm, (y, predicted), 1)
            f1 = 2 * cm.diagonal() / np.maximum(1, cm.sum(0) + cm.sum(1))
            metrics.append(
                dict(
                    method=method,
                    seed=SEED,
                    n=len(y),
                    accuracy=(y == predicted).mean(),
                    macro_f1=f1.mean(),
                )
            )
            if challenge:
                public[key] = np.array(MATS)[predict(weights, challenge, method).argmax(1)]
    print("Synthetic test only")
    print(pd.DataFrame(metrics).to_string(index=False))
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    bench.to_csv(out / "test.csv", index=False)
    if challenge:
        public.to_csv(out / "classifications.csv", index=False)


if __name__ == "__main__":
    from run import DATA_DIR, OUTPUT_DIR
    for source in ["images", "profiles"]:
        train_models(DATA_DIR, OUTPUT_DIR, source)
