from src.eval.recal import *
from src.labels.core import ratios, outcome, landmark
import json, pyarrow.parquet as pq

sw = json.loads(Path("data/raw/sw/flow.json").read_text())["forest"]["stages"]
d = pd.concat(
    map(pd.read_parquet, Path("data/raw/census").glob("fire_R4_*.parquet"))
).sort_values("t0")
d["id"] = d.x.astype("int64") * 100000 + d.y
d["gap"] = d.groupby("id").t0.diff().fillna(999)
a = d[d.t0 >= 24]
b = a[a.t0 >= 36]
c = b[b.gap > 36]
g = pd.read_csv("data/raw/R4/forest.csv").set_index("pixel_id")
au = [q.id.nunique() for q in (a, b, c, c[c.lc.between(1, 5)])] + [len(g)]
assert (
    au[-2:] == json.loads(Path("data/raw/R4/selection.json").read_text())["forest"][:2]
)
del a, b, c, d
v = np.full((len(g), 43, 2), np.nan, np.float32)
for batch in pq.ParquetFile("data/interim/timeseries_R4.parquet").iter_batches(
    batch_size=500000, columns=["pixel_id", "year_month", "ndvi", "burn"]
):
    q = batch.to_pandas()
    i = g.index.get_indexer(q.pixel_id)
    y = q.year_month.values
    j = (y // 100 - 2001) * 12 + y % 100 - 1 - g.t0.values[i] + 36
    take = (i >= 0) & (j >= 0) & (j <= 42)
    v[i[take], j[take]] = q[["ndvi", "burn"]].values[take]
assert np.array_equal(v[:, 36, 1], g.burn.values)
early = landmark(
    outcome(ratios(v[:, :, 0])[:, 37:], v[:, 37:, 1], 0.9), 6, 299 - g.t0.values
)[2]
assert (early == 0).sum() == len(
    pd.read_parquet(base / "cohort_R4_L6_theta0.90.parquet")
)
s = (
    pd.read_csv("reports/confirmation_counts.csv")
    .set_index("key")
    .loc["sw_L6_theta0.90"]
)
rows = []
for region, stages, rec, rb in [
    ("R0", sw, s.early1, s.early2),
    ("R4", au, (early == 1).sum(), (early == 2).sum()),
]:
    sizes = stages + [stages[-1] - rec, stages[-1] - rec - rb, len(labels(region))]
    for i, label in enumerate(
        [
            "Burned in 2003-2021",
            "Full 36-month history",
            "Fire-free history",
            "Prior IGBP 1-5",
            "Valid monthly baseline",
            "Exclude early recovery",
            "Exclude early reburn",
            "Analysis cohort (cap in R4)",
        ]
    ):
        rows.append(
            dict(
                region=region,
                step=label,
                excluded=0 if not i else sizes[i - 1] - sizes[i],
                remaining=sizes[i],
            )
        )
pd.DataFrame(rows).to_csv("reports/phase5_flow.csv", index=False)
print(rows[-3:])
