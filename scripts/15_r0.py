from pathlib import Path
import pandas as pd, numpy as np, yaml, json
from src.viz.audit import curves

conf = yaml.safe_load(Path("configs/phase15.yaml").read_text())
dest = Path("reports")


def save(name, rows):
    pd.DataFrame(rows).to_csv(dest / f"{name}.csv", index=False)


def summarize(d):
    c = curves(d)
    m = np.where(c[:, 0] >= 0.5)[0]
    return [
        len(d),
        *((d.event_type == j).sum() for j in [1, 2, 0]),
        m[0] if len(m) else "NR",
    ]


def cohort(key, folder="processed"):
    return pd.read_parquet(f"data/{folder}/cohort_{key}.parquet")


rows = []
for key in pd.read_csv(dest / "confirmation_counts.csv").key:
    a, b = cohort(key, "legacy"), cohort(key)
    assert set(a.pixel_id) <= set(b.pixel_id)
    assert b.tau.min() >= 1 and b.onset_month.notna().equals(b.event_type == 1)
    rows.append([key, *summarize(a), *summarize(b)])
cols = ["N", "recovered", "reburn", "censored", "median"]
save(
    "comparison",
    pd.DataFrame(rows, columns=["key"] + ["old_" + k for k in cols] + cols),
)
d = cohort("sw_L6_theta0.90")
seq = np.load("data/processed/seq_sw_L6.npy")
d["R"] = seq[:, -1, 3]
d["preNDVI"] = np.nanmean(seq[:, :36, 0], axis=1)
rows = []
for name, g in [
    ("恢复", d[d.event_type == 1]),
    ("未恢复（含再烧）", d[d.event_type != 1]),
    ("仅删失", d[d.event_type == 0]),
    ("再烧", d[d.event_type == 2]),
]:
    v = g.R.dropna()
    rows.append(
        dict(
            group=name,
            N=len(g),
            missing=len(g) - len(v),
            mean=v.mean(),
            sd=v.std(),
            p10=v.quantile(0.1),
            p25=v.quantile(0.25),
            p50=v.median(),
            p75=v.quantile(0.75),
            p90=v.quantile(0.9),
            above=(v >= 0.90).mean(),
        )
    )
save("ratio_summary", rows)
long = pd.read_parquet(
    "data/interim/timeseries_sw.parquet", columns=["pixel_id", "year_month", "burn"]
)
fires = long[long.burn > 0].join(d.set_index("pixel_id").t0, on="pixel_id", how="inner")
fires["lag"] = (
    (fires.year_month // 100 - fires.t0 // 100) * 12
    + fires.year_month % 100
    - fires.t0 % 100
)
lag = fires[fires.lag > 2].groupby("pixel_id").lag.min().reindex(d.pixel_id).to_numpy()
anyfire = np.isfinite(lag)
assert (lag[anyfire] > 6).all()
timing = dict(
    removed=int(anyfire.sum()),
    after=int(((d.event_type == 1) & (lag > d.tau + 6)).sum()),
    late=int((lag > 66).sum()),
)
print(timing)
(dest / "exclusion.json").write_text(json.dumps(timing))
rows = []
for name, g in [("全队列", d), ("保留", d[~anyfire]), ("剔除", d[anyfire])]:
    row = dict(group=name, N=len(g))
    for k in ["dNBR", "elevation", "slope", "preNDVI"]:
        row[k] = g[k].mean()
        row[k + "_sd"] = g[k].std()
        row[k + "_missing"] = g[k].isna().sum()
    for k in range(1, 6):
        row["IGBP" + str(k)] = (g.LC_Type1 == k).mean()
    rows.append(row)
save("static_comparison", rows)
# Same event draws in both arms; zero retained clusters retain their sampling weight.
idx, events = pd.factorize(d.event_id)
rng = np.random.default_rng(conf["seed"])
w = rng.multinomial(
    len(events), np.ones(len(events)) / len(events), size=conf["bootstrap"]
)


def bootstrap(include):
    a = np.zeros((len(events), 61, 3), float)
    np.add.at(a, (idx[include], d.tau.values[include], d.event_type.values[include]), 1)
    b = (w @ a.reshape(len(events), -1)).reshape(-1, 61, 3)
    risk = b.sum(2)[:, ::-1].cumsum(1)[:, ::-1]
    h = b[:, :, 1:] / np.maximum(risk[:, :, None], 1)
    s = (1 - h.sum(2)).cumprod(1)
    return (np.c_[np.ones(len(w)), s[:, :-1]] * h[:, :, 0]).cumsum(1)


diff = bootstrap(~anyfire) - bootstrap(np.ones(len(d), bool))
full, part = curves(d)[:, 0], curves(d[~anyfire])[:, 0]
save(
    "bias_ci",
    [
        dict(
            month=m,
            full=full[m],
            kept=part[m],
            diff_pp=100 * (part[m] - full[m]),
            low_pp=100 * np.quantile(diff[:, m], 0.025),
            high_pp=100 * np.quantile(diff[:, m], 0.975),
        )
        for m in [12, 24, 36, 48]
    ],
)
cross = pd.read_parquet("data/interim/cross.parquet")
print(cross.naive_tau.value_counts(), cross.old_tmp.min(), cross.old_tmp.max())
f = pd.read_parquet("data/raw/sw/screen.parquet")
f = f[f.LC_Type1 <= 5]
out = []
for y, g in f.groupby("year"):
    v = pd.concat(
        [pd.read_csv(p) for p in Path("data/raw/sw").glob(f"valid_{y}_*.csv")]
    ).set_index("pixel_id")
    a = v.loc[g.pixel_id, [f"v{i:02}" for i in range(48)]].values
    b = (
        np.take_along_axis(a, g.month.values[:, None] - 1 + np.arange(36), 1)
        .reshape(-1, 3, 12)
        .sum(1)
        .min(1)
    )
    assert np.array_equal(b >= 2, g.pass_ndvi)
    out.extend(g.pixel_id[b >= 1])
print("relaxed", len(set(out)))
(dest / "relax.json").write_text(json.dumps(dict(relaxed=len(set(out)))))
