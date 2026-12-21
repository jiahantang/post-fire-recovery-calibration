"""Paired fire bootstrap, locked comparisons and R4 selection analyses."""

import importlib, sys, json, hashlib
from pathlib import Path
import pandas as pd, numpy as np
from src.eval.inference import evaluate
from src.eval.p2 import km, ipcw, loss
from src.data.p3 import base

fit = importlib.import_module("41_train")
panel = fit.cfg["panel"]
r = Path("runs")
rep = Path("reports")
metrics = ["IBS", "C", "AUC12", "ICI12"]
sw = fit.data("sw")[0]
au = fit.data("au")[0]


def read(mode, m, k, test, policy="P0"):
    path = r / f"p4_{mode}_{m}_{policy}_{k}"
    meta = json.loads((path / "meta.json").read_text())
    assert (
        meta["status"] == "ok"
        and meta["config_sha256"]
        == hashlib.sha256(Path("configs/phase4.yaml").read_bytes()).hexdigest()
    )
    if mode not in ["zero", "weather"]:
        trials = pd.read_csv(path / "trials.csv")
        assert (
            len(trials) == 30
            and (trials.state == "COMPLETE").all()
            and abs(trials.value.min() - meta["valid_ibs"]) < 1e-9
        )
    a = pd.read_parquet(path / "oof_surv.parquet")
    assert np.array_equal(a.index, test.pixel_id) and a.index.is_unique
    assert (
        a.shape == (len(test), 36)
        and np.isfinite(a.values).all()
        and a.values.min() >= 0
        and a.values.max() <= 1
    )
    assert (np.diff(a.values, axis=1) < 1e-5).all()
    pred = np.load(path / "seeds.npy", mmap_mode="r")
    assert len(pred) == (1 if m == "B4" and mode != "zero" else 5)
    np.testing.assert_allclose(a.values, pred.mean(0))
    return a.values


def clustered(test, stats, seed):
    g, u = pd.factorize(test.event_id)
    w = (
        np.random.default_rng(seed)
        .multinomial(len(u), np.ones(len(u)) / len(u), size=1000)
        .astype(float)
    )
    a = np.zeros((len(u), stats.shape[1]))
    np.add.at(a, g, stats)
    return w @ a


def bias(test, s, k):
    t = test.tau.values[:, None]
    e = test.recovered.values[:, None]
    j = np.arange(1, 13)
    a = clustered(test, np.c_[t >= j, (t == j) & e, s[:, 11]], 42 + k)
    return 100 * (
        np.prod(1 - a[:, 12:24] / np.maximum(a[:, :12], 1), 1) - a[:, 24] / a[:, 0]
    )


def ci(x):
    assert len(x) == 1000 and np.isfinite(x).all()
    return np.quantile(x, [0.025, 0.975])


def paired(scores, boots, ref, tag):
    rows = []
    for m, v in scores.items():
        for q in v.index:
            a = boots[m][q]
            lo, hi = ci(a)
            l, h = ci(a - boots[ref][q])
            rows.append(
                dict(
                    protocol=tag,
                    model=m,
                    metric=q,
                    estimate=v[q],
                    low=lo,
                    high=hi,
                    reference=ref,
                    delta=v[q] - scores[ref][q],
                    delta_low=l,
                    delta_high=h,
                )
            )
    return rows


def fix():
    vals = {}
    boots = {}
    for m, key in [("B7-60", "p2_B7_P0"), ("B6-60", "p2_B6_P0"), ("A2", "p3_A2_L6_P0")]:
        a = pd.read_csv(r / key / "scores.csv", dtype={"fold": str})
        vals[m] = a[a.fold != "time"][metrics].mean()
        boots[m] = pd.read_parquet(r / key / "bootstrap.parquet")[metrics]
    old = paired(vals, boots, "B7-60", "original")
    orig = pd.read_csv(rep / "phase3_paired.csv")
    for row in old:
        if row["model"] == "A2":
            rec = orig[(orig.model == "A2") & (orig.metric == row["metric"])].iloc[0]
            np.testing.assert_allclose(
                [row[q] for q in ["delta", "delta_low", "delta_high"]],
                [rec.delta, rec.low, rec.high],
                atol=1e-10,
            )
    vals = {"A2": vals["A2"]}
    boots = {"A2": boots["A2"]}
    for m in ["B6", "B7"]:
        v = []
        b = []
        for k in range(5):
            test = sw[sw.fold == k]
            s = read("fix", m, k, test)
            a, _, c = evaluate(sw[sw.fold != k], test, s, True)
            v.append(a)
            b.append(pd.DataFrame(c))
        vals[m + "-36"] = pd.DataFrame(v)[metrics].mean()
        boots[m + "-36"] = (sum(b) / 5)[metrics]
    df = pd.DataFrame(old + paired(vals, boots, "B7-36", "corrected"))
    df.to_csv(rep / "phase4_main_fix.csv", index=False)
    print(df[(df.metric == "IBS") & (df.model == "A2")].to_string(index=False))


def temporal():
    vals = {}
    boots = {}
    tr = sw[sw.temporal == "train"]
    te = sw[(sw.temporal == "test") & ~sw.pixel_id.isin(tr.pixel_id)].assign(fold=0)
    for m in panel:
        s = read("time", m, 0, te)
        v, _, b = evaluate(tr, te, s, True)
        v["bias12_pp"] = 100 * v["bias12"]
        b["bias12_pp"] = bias(te, s, 0)
        keep = metrics + ["bias12_pp"]
        name = m + "-36" if m in ("B6", "B7") else m
        vals[name] = pd.Series(v)[keep]
        boots[name] = pd.DataFrame(b)[keep]
    pd.DataFrame(paired(vals, boots, "B7-36", "time")).to_csv(
        rep / "phase4_temporal.csv", index=False
    )


def score(tr, te, s):
    v = evaluate(tr, te, s)[0]
    z = {q: v[q] for q in metrics + ["ICI6", "ICI24", "median_bias"]}
    for j in [6, 12, 24]:
        z[f"bias{j}_pp"] = 100 * (
            km(te.tau.values, te.recovered.values)[j - 1] - s[:, j - 1].mean()
        )
    return z


def australia():
    zero = []
    local = []
    rq = []
    per = []
    for m in panel:
        transferred = read("zero", m, 0, au)
        for mode, d in [("au", au), ("weather", au[~au.missing])]:
            z = transferred[d.index]
            zero.append(dict(sample=mode, model=m, n=len(d), **score(sw, d, z)))
            for p in (
                ["P0", "P1", "P2"] if mode == "au" and m in ["A2", "B4"] else ["P0"]
            ):
                rows = []
                b = []
                matched = []
                bs = []
                for k in range(5):
                    tr = d[d.fold != k]
                    te = d[d.fold == k]
                    s = read(mode, m, k, te, p)
                    v = score(tr, te, s)
                    rows.append(v)
                    per.append(
                        dict(sample=mode, model=m, policy=p, fold=k, n=len(te), **v)
                    )
                    if mode == "au" and m in ["A2", "B4"]:
                        b.append(bias(te, s, k))
                    if p == "P0":
                        u = transferred[te.index]
                        w = ipcw(tr, te.tau.values, te.recovered.values)
                        diff = np.trapezoid(loss(u, w) - loss(s, w), axis=1) / 35
                        a = clustered(te, np.c_[diff, np.ones(len(te))], 42 + k)
                        bs.append(a[:, 0] / a[:, 1])
                        matched.append(diff.mean())
                frame = pd.DataFrame(rows)
                if b:
                    lo, hi = ci(np.mean(b, 0))
                    rq.append(
                        dict(
                            region="R4",
                            model=m,
                            policy=p,
                            low_pp=lo,
                            high_pp=hi,
                            **frame.mean().to_dict(),
                        )
                    )
                if p == "P0":
                    for agg, weights in [
                        ("fold_mean", np.ones(5)),
                        ("pixel_weighted", d.groupby("fold").size().values),
                    ]:
                        lo, hi = ci(np.average(bs, axis=0, weights=weights))
                        local.append(
                            dict(
                                sample=mode,
                                model=m,
                                aggregation=agg,
                                n=len(d),
                                transfer_loss=np.average(matched, weights=weights),
                                low=lo,
                                high=hi,
                                **dict(
                                    zip(
                                        frame.columns,
                                        np.average(frame, axis=0, weights=weights),
                                    )
                                ),
                            )
                        )
    pd.DataFrame(zero).to_csv(rep / "phase4_au_zeroshot.csv", index=False)
    pd.DataFrame(local).to_csv(rep / "phase4_au_cv.csv", index=False)
    pd.DataFrame(per).to_csv(rep / "phase4_au_folds.csv", index=False)
    ref = pd.read_csv(rep / "phase3_rq3.csv").assign(region="R0")
    cols = [
        "region",
        "model",
        "policy",
        "C",
        "IBS",
        "ICI12",
        "bias12_pp",
        "low_pp",
        "high_pp",
        "median_bias",
    ]
    pd.concat([pd.DataFrame(rq), ref])[cols].to_csv(
        rep / "phase4_au_rq3_models.csv", index=False
    )


if __name__ == "__main__":
    for job in sys.argv[1:] or ["fix", "time", "au"]:
        {"fix": fix, "time": temporal, "au": australia}[job]()
        print(job, "verified", flush=True)
