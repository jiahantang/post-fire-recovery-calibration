from src.data.p2 import cfg, base, Path, cohort
from src.eval.inference import evaluate, calibration
import numpy as np, pandas as pd, json, sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

lab = pd.read_parquet(base / "selection_R0.parquet")
folds = pd.read_csv(base / "folds_R0.csv")
lab["fold"] = folds.fold
d = cohort()
assert lab.pixel_id.equals(folds.pixel_id)
runs = Path("runs")
reports = Path("reports")


def split(k):
    test = (folds.temporal == "test") if k == "time" else (folds.fold == int(k))
    return lab[~test], lab[test]


def read(key, ids):
    a = pd.read_parquet(runs / key / "oof_surv.parquet")
    assert len(a) == len(ids) and a.index.is_unique and set(a.index) == set(ids)
    return a.loc[ids]


def metadata(key):
    p = runs / key / "meta.json"
    return json.loads(p.read_text()) if p.exists() else {}


models = [f"B{i}_P0" for i in range(8)] + [f"B{i}_P{j}" for i in [2, 4] for j in [1, 2]]
for name in models:
    out = runs / ("p2_" + name)
    if (out / "complete").exists():
        continue
    keys = [f"p2_{name}_{i}" for i in range(5)]
    primary = name.endswith("P0")
    if primary:
        keys.append(f"p2_{name}_time")
    if not all(metadata(k).get("status") == "ok" for k in keys):
        continue
    out.mkdir(exist_ok=True)
    rows = []
    curves = []
    pred = []
    replicas = []
    seedrows = []
    for key in keys:
        k = key.split("_")[-1]
        train, test = split(k)
        a = read(key, test.pixel_id)
        if k != "time":
            pred.append(a)
        data, points, boot = evaluate(
            train, test, a.values, boot=k != "time" and primary
        )
        if boot:
            replicas.append(pd.DataFrame(boot))
        meta = metadata(key)
        rows.append(
            dict(
                model=name,
                fold=k,
                seconds=meta["seconds"],
                fit_seconds=meta["fit_seconds"],
                n_train=meta["n_train"],
                valid_ibs=meta.get("valid_ibs"),
                **data,
            )
        )
        curves.extend([[name, k, *z] for z in points])
        if len(meta["seeds"]) > 1:
            for seed in meta["seeds"]:
                single = read(key + f"_seed{seed}", test.pixel_id)
                scores, _, _ = evaluate(train, test, single.values)
                seedrows.append(dict(model=name, fold=k, seed=seed, **scores))
    pd.DataFrame(rows).to_csv(out / "scores.csv", index=False)
    pd.DataFrame(
        curves, columns=["model", "fold", "month", "bin", "n", "pred", "observed"]
    ).to_csv(out / "cal.csv", index=False)
    if seedrows:
        pd.DataFrame(seedrows).to_csv(out / "seeds.csv", index=False)
    if replicas:
        (sum(replicas) / 5).to_parquet(out / "bootstrap.parquet", index=False)
    full = pd.concat(pred).loc[lab.pixel_id]
    assert full.index.is_unique and full.shape == (len(lab), 36)
    full.to_parquet(out / "oof_surv.parquet")
    if primary:
        fig, ax = plt.subplots(figsize=(5, 5), layout="constrained")
        ax.plot([0, 1], [0, 1], "--", color="#8c949a")
        pts, _, _ = calibration(lab.tau.values, lab.recovered.values, full.values, 12)
        pts = np.array(pts)
        ax.plot(pts[:, 2], pts[:, 3], color="#12675c", lw=1.5)
        ax.scatter(
            pts[:, 2], pts[:, 3], s=65, color="#12675c", edgecolors="white", zorder=4
        )
        ax.set(
            xlim=(0, 1),
            ylim=(0, 1),
            title=f"{name[:2]}   |   12 months, spatial OOF",
            xlabel="Predicted recovery probability",
            ylabel="Observed recovery (1 − KM)",
        )
        ax.spines[["top", "right"]].set_visible(False)
        fig.savefig(f"figures/cal_{name[:2]}.png", dpi=150)
        plt.close(fig)
    (out / "complete").touch()
    print(name, "evaluated", flush=True)
if not all((runs / ("p2_" + name) / "complete").exists() for name in models):
    print("Pending fits")
    sys.exit(0)


def collect(file):
    return pd.concat(
        [
            pd.read_csv(runs / ("p2_" + n) / file, dtype={"fold": str})
            for n in models
            if (runs / ("p2_" + n) / file).exists()
        ],
        ignore_index=True,
    )


raw = collect("scores.csv")
raw.to_csv(reports / "baseline_folds.csv", index=False)
collect("cal.csv").to_csv(reports / "calibration_bins.csv", index=False)
collect("seeds.csv").to_csv(reports / "seed_metrics.csv", index=False)
cv = raw[raw.fold != "time"]
raw[raw.fold == "time"].to_csv(reports / "temporal.csv", index=False)
cv.groupby("model")[
    ["C", "IBS", "bias12", "pred_median", "obs_median", "median_bias"]
].mean().to_csv(reports / "rq3_models.csv")
primary = cv[cv.model.str.endswith("_P0")]
best = primary.groupby("model").valid_ibs.mean().idxmin()
print("Selected by training-only validation:", best)
boot = {
    n: pd.read_parquet(runs / ("p2_" + n) / "bootstrap.parquet")
    for n in primary.model.unique()
}
rows = []
for n, g in primary.groupby("model"):
    for j in boot[n].columns:
        v = boot[n][j]
        delta = v - boot[best][j]
        rows.append(
            dict(
                model=n,
                metric=j,
                mean=g[j].mean(),
                sd=g[j].std(),
                low=v.quantile(0.025),
                high=v.quantile(0.975),
                reference=best,
                difference=g[j].mean() - primary[primary.model == best][j].mean(),
                diff_low=delta.quantile(0.025),
                diff_high=delta.quantile(0.975),
                p_pair=min(
                    1,
                    2
                    * (1 + min((delta <= 0).sum(), (delta >= 0).sum()))
                    / (1 + len(delta)),
                ),
            )
        )
pd.DataFrame(rows).to_csv(reports / "baseline_summary.csv", index=False)
foldstats = []
for k in ["0", "1", "2", "3", "4", "time"]:
    tr, te = split(k)
    foldstats.append(
        [
            k,
            len(tr),
            len(te),
            te.recovered.sum(),
            (~te.recovered).sum(),
            te.event_id.nunique(),
            len(set(tr.event_id) & set(te.event_id)),
        ]
    )
pd.DataFrame(
    foldstats,
    columns=["fold", "train", "test", "recovery", "censor", "fires", "shared"],
).to_csv(reports / "folds_summary.csv", index=False)
