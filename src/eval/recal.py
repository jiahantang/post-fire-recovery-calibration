from pathlib import Path
import numpy as np, pandas as pd, yaml
from scipy.optimize import brentq
from scipy.special import logit
from src.eval.p2 import km, antolini, ibs, auc
from src.eval.inference import calibration

cfg = yaml.safe_load(Path("configs/phase5.yaml").read_text())
base = Path("data/processed")


def labels(region):
    d = pd.read_parquet(base / f"selection_{region}.parquet")
    if region == "R0":
        fold = pd.read_csv(base / "folds_R0.csv")
        assert d.pixel_id.equals(fold.pixel_id)
        d["temporal"] = fold.temporal
    return d


def splits(d, seed, pct):
    ids = np.sort(d.event_id.unique())
    n = round(len(ids) * pct / 100)
    return np.random.default_rng(seed).permutation(ids)[:n]


def risk(s):
    return logit(np.clip(1 - s[:, 11].astype(float), cfg["clip"], 1 - cfg["clip"]))


def fit(t, e, r, offset=False):
    # Breslow score on monthly risk sets with a single continuous predictor.
    t = t.astype(int)
    if not e.any():
        raise ValueError("no events")
    cen = r.mean()
    x = r - cen
    events = np.bincount(t, weights=e, minlength=61)

    def totals(b):
        h = np.exp(b * x - np.max(b * x))

        def rev(v):
            return np.bincount(t, v, minlength=61)[::-1].cumsum()[::-1]

        return rev(h), rev(h * x)

    def score(b):
        a, c = totals(b)
        return (
            x[e].sum()
            - (events * np.divide(c, a, out=np.zeros_like(a), where=a > 0)).sum()
        )

    if offset:
        b = 1.0
    else:
        if np.ptp(x) < 1e-10:
            raise ValueError("constant")
        # A finite optimum needs comparisons in both directions.
        at = np.unique(t[e])
        if not (
            any(x[(t == j) & e].min() < x[t >= j].max() for j in at)
            and any(x[(t == j) & e].max() > x[t >= j].min() for j in at)
        ):
            raise ValueError("unidentified slope")
        bound = 600 / np.ptp(x)
        if not score(-bound) > 0 > score(bound):
            raise ValueError("unidentified slope")
        b = brentq(score, -bound, bound)
    a, _ = totals(b)
    scale = np.max(b * x)
    H = np.cumsum(np.divide(events, a, out=np.zeros_like(a), where=a > 0))[1:37]
    return b, cen, scale, H


def predict(model, r):
    b, c, s, H = model
    with np.errstate(divide="ignore"):
        return np.exp(-np.exp(np.minimum(20, (b * (r - c) - s)[:, None] + np.log(H))))


def metrics(t, e, s, w):
    v = {
        "AUC12": auc(s, w, 11),
        "IBS": ibs(s, w),
        "C": antolini(t, e, s),
        "bias12_pp": 100 * (km(t, e)[11] - s[:, 11].mean()),
    }
    for j in (6, 12, 24):
        v["ICI" + str(j)] = calibration(t, e, s, j)[1]
    return v


def prediction(region, m, d, local=False):
    def get(k):
        return pd.read_parquet(f"runs/{k}/oof_surv.parquet")

    if local:
        q = pd.concat([get(f"p4_au_{m}_P0_{k}") for k in range(5)])
    else:
        q = get(f"p4_{'zero' if region == 'R4' else 'time'}_{m}_P0_0")
    assert q.index.is_unique and len(q) == len(d)
    return q.loc[d.pixel_id].values.astype(float)
