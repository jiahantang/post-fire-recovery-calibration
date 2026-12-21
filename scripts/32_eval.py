"""Audit held-out predictions and reproduce paired spatial results."""

from pathlib import Path
import json, sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from src.data.p3 import cfg, dataset, indices, transform
from src.eval.inference import evaluate, calibration
from functools import lru_cache

dataset = lru_cache(3)(dataset)
root = Path("runs")
reports = Path("reports")
metrics = ["IBS", "C", "AUC12", "ICI12"]
models = [f"B{i}" for i in range(8)] + ["DDH"] + [f"A{i}" for i in range(1, 9)]
specs = (
    [(m, 6, "P0") for m in models]
    + [(m, l, "P0") for l in (3, 12) for m in ("B1", "B7", "A2", "DDH")]
    + [(m, 6, p) for m in ("B4", "A2") for p in ("P1", "P2")]
)


def ci(x):
    assert len(x) == 1000 and np.isfinite(x).all()
    return np.quantile(x, [0.025, 0.975])


def bias_samples(test, s):
    t = test.tau.values[:, None]
    e = test.recovered.values[:, None]
    j = np.arange(1, 13)
    g, u = pd.factorize(test.event_id)
    w = (
        np.random.default_rng(42 + int(test.fold.iloc[0]))
        .multinomial(len(u), np.ones(len(u)) / len(u), size=1000)[:, g]
        .astype(float)
    )
    r = w @ (t >= j)
    d = w @ ((t == j) & e)
    return np.prod(1 - d / np.maximum(1, r), axis=1) - (w @ s[:, 11]) / w.sum(1)


def calibrate(name, lab, s):
    pts, _, _ = calibration(lab.tau.values, lab.recovered.values, s, 12)
    fig, ax = plt.subplots(figsize=(5, 5), layout="constrained")
    ax.plot([0, 1], [0, 1], ls="--", color="0.6")
    ax.plot(*np.array(pts)[:, 2:].T, "o-", color="#06776c")
    ax.set(
        xlim=(0, 1),
        ylim=(0, 1),
        aspect="equal",
        xlabel="Predicted recovery probability",
        ylabel="Observed recovery (1 − KM)",
        title=("DeepRecover" if name == "deeprecover" else "Dynamic-DeepHit")
        + "  |  12 months",
    )
    fig.savefig(f"figures/cal_{name}.png", dpi=180)
    plt.close(fig)


def process(m, l, p):
    lab, f, _ = dataset(l)
    old = m.startswith("B") and l == 6
    key = f"p2_{m}_{p}" if old else f"p3_{m}_L{l}_{p}"
    out = root / key
    pred = []
    scores = []
    sam = []
    bias = []
    runs = []
    for k in range(5):
        folder = root / f"{key}_{k}"
        info = json.loads((folder / "meta.json").read_text())
        assert info["status"] == "ok"
        tr, te, _, _ = indices(lab, k, p)
        test = lab.iloc[te]
        train = lab[lab.fold != k]
        x = pd.read_parquet(folder / "oof_surv.parquet")
        assert x.index.is_unique and len(x) == len(te) == info["n_test"]
        x = x.loc[test.pixel_id]
        assert (
            x.shape == (len(te), 36)
            and np.isfinite(x.values).all()
            and (np.diff(x.values, axis=1) < 1e-5).all()
        )
        pred.append(x)
        h = info["params"]
        count = info.get("count")
        if old:
            a = f[["R6"]] if m == "B1" else f
            d = transform(a.iloc[tr], a.iloc[te])[0].shape[1]
            if m in ["B1", "B2"]:
                count = d
            if m in ["B5", "B6", "B7"]:
                w = h["width"]
                count = (
                    (d + 1) * w
                    + (h["layers"] - 1) * (w + 1) * w
                    + (w + 1) * (1 if m == "B5" else 60)
                )
        else:
            assert info["n_train"] == len(tr)
            trials = pd.read_csv(folder / "trials.csv")
            assert len(trials) == 30 and (trials.state == "COMPLETE").all()
            seeds = np.load(folder / "seeds.npy")
            assert len(seeds) == (1 if m == "B1" else 5)
            np.testing.assert_allclose(seeds.mean(0), x.values)
        runs.append(
            dict(
                model=m,
                L=l,
                policy=p,
                fold=k,
                parameters=count,
                trees=h.get("n_estimators"),
                seconds=info["seconds"],
                fit_seconds=info["fit_seconds"],
                n_train=info["n_train"],
                n_test=len(te),
                epoch=info.get("epoch", h.get("epochs")),
            )
        )
        if not old:
            data, _, sample = evaluate(train, test, x.values, boot=l == 6 and p == "P0")
            scores.append(dict(fold=k, **data))
            if sample:
                sam.append(pd.DataFrame(sample))
        if l == 6 and m in ["B4", "A2"]:
            bias.append(bias_samples(test, x.values))
    full = pd.concat(pred).loc[lab.pixel_id]
    if old:
        data = pd.read_csv(out / "scores.csv", dtype={"fold": str})
        data = data[data.fold != "time"]
        boot = pd.read_parquet(out / "bootstrap.parquet") if p == "P0" else None
        if m == "B7":
            # Confirm Phase 2 stored replicates use identical event ordering and weights.
            bs = []
            for k in range(5):
                test = lab[lab.fold == k]
                bs.append(
                    pd.DataFrame(
                        evaluate(
                            lab[lab.fold != k],
                            test,
                            full.loc[test.pixel_id].values,
                            True,
                        )[2]
                    )
                )
            np.testing.assert_allclose((sum(bs) / 5)[metrics], boot[metrics])
    else:
        out.mkdir(exist_ok=True)
        full.to_parquet(out / "oof_surv.parquet")
        data = pd.DataFrame(scores)
        data.to_csv(out / "scores.csv", index=False)
        boot = sum(sam) / 5 if sam else None
        if sam:
            boot.to_parquet(out / "bootstrap.parquet")
        if l == 6 and p == "P0" and m in ["A2", "DDH"]:
            calibrate("ddh" if m == "DDH" else "deeprecover", lab, full.values)
    assert len(data) == 5
    print(key, "checked", flush=True)
    return data, boot, np.mean(bias, 0) if bias else None, runs


def compare(r):
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.axhline(0, ls="--", color="0.6")
    for i, (m, label, color) in enumerate(
        [("B4", "Gradient boosting", "#c05e18"), ("A2", "DeepRecover", "#126577")]
    ):
        v = r[r.model == m].sort_values("policy")
        ax.errorbar(
            np.arange(3) + 0.12 * (2 * i - 1),
            v.bias12_pp,
            yerr=[v.bias12_pp - v.low_pp, v.high_pp - v.bias12_pp],
            fmt="o-",
            capsize=5,
            color=color,
            label=label,
        )
    ax.set_xticks(range(3), ["P0 · Full", "P1 · No reburn", "P2 · Recovered only"])
    ax.set(
        ylabel="Predicted − KM (percentage points)",
        title="12-month recovery bias on complete test folds",
    )
    ax.legend(frameon=False)
    fig.savefig("figures/rq3_models_compare.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    if "--check" in sys.argv:
        for spec in specs:
            m, l, p = spec
            if (l == 6 and m.startswith("B")) or (
                root / f"p3_{m}_L{l}_{p}_4/meta.json"
            ).exists():
                process(*spec)
        sys.exit()
    results = {s: process(*s) for s in specs}
    main = []
    paired = []
    land = []
    rq = []
    runs = []
    ref, refb, *_ = results["B7", 6, "P0"]
    for (m, l, p), (a, b, c, rows) in results.items():
        runs += rows
        if l == 6 and p == "P0":
            for metric in metrics:
                v = a[metric]
                lo, hi = ci(b[metric])
                main.append(
                    dict(
                        model=m,
                        metric=metric,
                        mean=v.mean(),
                        sd=v.std(),
                        low=lo,
                        high=hi,
                    )
                )
                lo, hi = ci(b[metric] - refb[metric])
                paired.append(
                    dict(
                        model=m,
                        reference="B7",
                        metric=metric,
                        delta=v.mean() - ref[metric].mean(),
                        low=lo,
                        high=hi,
                    )
                )
        if p == "P0" and m in ["B1", "B7", "A2", "DDH"]:
            z = results["B1", l, "P0"][0]
            lab = dataset(l)[0]
            land.append(
                dict(
                    L=l,
                    N=len(lab),
                    events=lab.event_id.nunique(),
                    model=m,
                    IBS=a.IBS.mean(),
                    C=a.C.mean(),
                    gain_IBS=z.IBS.mean() - a.IBS.mean(),
                    gain_C=a.C.mean() - z.C.mean(),
                )
            )
        if c is not None:
            lo, hi = ci(100 * c)
            rq.append(
                dict(
                    model=m,
                    policy=p,
                    C=a.C.mean(),
                    IBS=a.IBS.mean(),
                    ICI12=a.ICI12.mean(),
                    bias12_pp=100 * a.bias12.mean(),
                    low_pp=lo,
                    high_pp=hi,
                    median_bias=a.median_bias.mean(),
                    median_folds=a.median_bias.count(),
                )
            )
    compare(pd.DataFrame(rq))
    for name, rows in dict(
        main=main, paired=paired, landmark=land, rq3=rq, training=runs
    ).items():
        pd.DataFrame(rows).to_csv(reports / f"phase3_{name}.csv", index=False)
