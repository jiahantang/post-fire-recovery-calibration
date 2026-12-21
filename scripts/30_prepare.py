from src.data.p2 import *
from src.eval.p2 import km
import hashlib

conf = yaml.safe_load(Path("configs/phase3.yaml").read_text())
assert (
    hashlib.sha256((base / "folds_R0.csv").read_bytes()).hexdigest() == conf["fold_sha"]
)
d = cohort()
fold = pd.read_csv(base / "folds_R0.csv")
assert d.pixel_id.equals(fold.pixel_id)
s = pd.read_csv("reports/baseline_folds.csv", dtype={"fold": str})
rows = []
for k in range(8):
    name = f"B{k}_P0"
    v = s[s.model == name].set_index("fold")
    pred = pd.read_parquet(f"runs/p2_{name}/oof_surv.parquet").loc[d.pixel_id].values
    row = dict(model=f"B{k}")
    for m in (6, 12, 24):
        diff = []
        for j in range(5):
            g = fold.fold == j
            diff.append(
                km(d.tau.values[g], d.event_type.values[g] == 1)[m - 1]
                - pred[g, m - 1].mean()
            )
        row[f"ICI{m}"] = v.loc[list("01234"), f"ICI{m}"].mean()
        row[f"bias{m}_pp"] = 100 * np.mean(diff)
    for metric in ["C", "IBS", "ICI12"]:
        row["cv_" + metric] = v.loc[list("01234"), metric].mean()
        row["time_" + metric] = v.loc["time", metric]
    rows.append(row)
pd.DataFrame(rows).to_csv("reports/phase3_baseline_check.csv", index=False)
print(pd.DataFrame(rows).round(4).to_string(index=False))
cols = ["ndvi", "nirv", "nbr", "temp", "precip", "vpd", "soil"]
long = pd.read_parquet(
    "data/interim/timeseries_sw.parquet", columns=["pixel_id", "year_month"] + cols
).sort_values(["pixel_id", "year_month"])
ids = pd.Index(long.pixel_id.unique())
cube = long[cols].values.reshape(len(ids), 300, len(cols))
for L in (3, 12):
    d = pd.read_parquet(base / f"cohort_sw_L{L}_theta0.90.parquet")
    split(d).to_csv(base / f"folds_R0_L{L}.csv", index=False)
    ix = month(d)[:, None] + np.r_[np.arange(-36, 0), 1 : L + 1]
    i = ids.get_indexer(d.pixel_id)
    assert min(i) >= 0
    f = features(d, cube[i[:, None], ix].astype(float), ix, L=L)
    assert np.allclose(
        f[f"R{L}"],
        np.load(base / f"seq_sw_L{L}.npy")[:, -1, 3],
        atol=1e-6,
        equal_nan=True,
    )
    f.insert(0, "pixel_id", d.pixel_id)
    f.to_parquet(base / f"features_R0_L{L}_theta0.90.parquet", index=False)
    print(L, len(d))
