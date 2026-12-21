import numpy as np, pandas as pd
from .p2 import km, T, loss, ipcw, antolini, auc
from src.data.p2 import cfg


def calibration(t, e, s, m):
    p = 1 - s[:, m - 1]
    codes = np.unique(np.quantile(p, np.linspace(0, 1, 11)))
    bins = np.searchsorted(codes[1:-1], p, side="left")
    rows = []
    for b in np.unique(bins):
        use = bins == b
        rows.append(
            (int(b + 1), int(use.sum()), p[use].mean(), 1 - km(t[use], e[use])[m - 1])
        )
    x = np.array(rows)
    smooth = np.interp(p, x[:, 2], x[:, 3])
    return rows, abs(smooth - p).mean(), abs(x[:, 2] - x[:, 3]) @ x[:, 1] / len(p)


def pair_weights(t, e, s, group, w):
    # Exact within-fold bootstrap of Antolini pairs, with multiplicities for both members.
    n = w.shape[1]
    pair = np.zeros((n, n))
    wins = pair.copy()
    for m in T:
        a = np.flatnonzero((t == m) & e)
        b = np.flatnonzero(t > m)
        if len(a) == 0 or len(b) == 0:
            continue
        g = (group[a, None] * n + group[b]).ravel()
        sa = s[a, None, m - 1]
        sb = s[b, m - 1]
        np.add.at(pair.ravel(), g, 1)
        np.add.at(wins.ravel(), g, ((sa < sb) + 0.5 * (sa == sb)).ravel())

    def total(a):
        return ((w @ a) * w).sum(1)

    return total(wins) / total(pair)


def bootstrap_auc(s, ip, j, multiplicity):
    w1, w2 = ip[0][:, j], ip[1][:, j]
    order = np.argsort(s[:, j])
    starts = np.r_[0, np.flatnonzero(np.diff(s[order, j]) > 1e-8) + 1]
    vals = []
    for sub in np.array_split(multiplicity, 10):
        weights = sub[:, order]
        a, b = [np.add.reduceat(weights * v[order], starts, axis=1) for v in (w1, w2)]
        vals.append(((a.cumsum(axis=1) - 0.5 * a) * b).sum(1) / (a.sum(1) * b.sum(1)))
    return np.concatenate(vals)


def evaluate(train, test, s, boot=False):
    t = test.tau.values
    e = test.recovered.values
    ip = ipcw(train, t, e)
    l = loss(s, ip)
    data = {"C": antolini(t, e, s), "IBS": np.trapezoid(l.mean(0)) / 35}
    for m in cfg["months"]:
        data[f"BS{m}"] = l[:, m - 1].mean()
        data[f"AUC{m}"] = auc(s, ip, m - 1)
    curves = []
    for m in cfg["calibration"]:
        points, ici, ece = calibration(t, e, s, m)
        data[f"ICI{m}"] = ici
        data[f"ECE{m}"] = ece
        curves.extend([[m, *row] for row in points])
    obs = km(t, e)
    data["bias12"] = obs[11] - s[:, 11].mean()

    def med(a):
        x = np.flatnonzero(a <= 0.5)
        return x[0] + 1 if len(x) else np.nan

    data["pred_median"] = med(s.mean(0))
    data["obs_median"] = med(obs)
    data["median_bias"] = data["pred_median"] - data["obs_median"]
    samples = {}
    if boot:
        g, ids = pd.factorize(test.event_id)
        rng = np.random.default_rng(cfg["seed"] + int(test.fold.iloc[0]))
        w = rng.multinomial(
            len(ids), np.ones(len(ids)) / len(ids), size=cfg["bootstrap"]
        ).astype(float)
        samples["C"] = pair_weights(t, e, s, g, w)
        mult = w[:, g]
        bl = (mult @ l) / mult.sum(1, keepdims=True)
        samples["IBS"] = np.trapezoid(bl, axis=1) / 35
        for m in cfg["months"]:
            samples[f"BS{m}"] = bl[:, m - 1]
            samples[f"AUC{m}"] = bootstrap_auc(s, ip, m - 1, mult)
        for m in cfg["calibration"]:
            samples[f"ICI{m}"] = resampled_ici(t, e, 1 - s[:, m - 1], m, mult)
    return data, curves, samples


def resampled_ici(t, e, p, m, weights):
    # Fixed original quantile bins. Refit bin KM and mean prediction per resample.
    edges = np.unique(np.quantile(p, np.linspace(0, 1, 11)))
    bins = np.searchsorted(edges[1:-1], p, side="left")
    centers = []
    observed = []
    for b in np.unique(bins):
        idx = np.flatnonzero(bins == b)
        records = np.zeros((len(idx), 2 * m))
        records[:, :m] = t[idx, None] >= T[:m]
        records[:, m:] = (t[idx, None] == T[:m]) & e[idx, None]
        sub = weights[:, idx]
        counts = sub @ records
        centers.append((sub @ p[idx]) / np.where(sub.sum(1) > 0, sub.sum(1), np.nan))
        observed.append(
            1 - np.prod(1 - counts[:, m:] / np.maximum(counts[:, :m], 1), 1)
        )
    out = []
    for x, y, w in zip(np.array(centers).T, np.array(observed).T, weights):
        good = np.isfinite(x)
        out.append(np.average(abs(np.interp(p, x[good], y[good]) - p), weights=w))
    return np.array(out)
