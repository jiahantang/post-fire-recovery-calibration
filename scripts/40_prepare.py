from src.data.p2 import base, features, month, split
import pandas as pd, numpy as np, pyarrow.parquet as pq

d = pd.read_parquet(base / "cohort_R4_cap.parquet").reset_index(drop=True)
ids = pd.Index(d.pixel_id)
assert len(d) == 42697 and ids.is_unique
weather = pd.read_parquet(base / "cohort_R4_cap_weather.parquet")
assert np.array_equal(weather.pixel_id, d.pixel_id[~d.weather_missing])
cols = ["ndvi", "nirv", "nbr", "temp", "precip", "vpd", "soil", "burn"]
a = np.full((len(d), 300, 8), np.nan, np.float32)
seen = np.zeros(a.shape[:2], np.int16)
for batch in pq.ParquetFile("data/interim/timeseries_R4.parquet").iter_batches(
    batch_size=500000, columns=["pixel_id", "year_month"] + cols
):
    q = batch.to_pandas()
    i = ids.get_indexer(q.pixel_id)
    take = i >= 0
    y = q.year_month.values[take]
    j = (y // 100 - 2001) * 12 + y % 100 - 1
    np.add.at(seen, (i[take], j), 1)
    a[i[take], j] = q[cols].values[take]
assert (seen == 1).all()
t = month(d)
assert (a[np.arange(len(d)), t, -1] == d.burn).all()
ix = t[:, None] + np.r_[np.arange(-36, 0), 1:7]
f = features(d, a[np.arange(len(d))[:, None], ix, :-1].astype(float), ix)
seq = np.load(base / "seq_R4_cap.npy")
assert np.array_equal(np.load(base / "mask_R4_cap.npy"), ~np.isfinite(seq))
assert np.array_equal(
    seq[~d.weather_missing], np.load(base / "seq_R4_cap_weather.npy"), equal_nan=True
)
assert np.allclose(f.dNBR, d.dNBR, equal_nan=True, atol=1e-6)
assert np.allclose(f.R6, seq[:, -1, 3], equal_nan=True, atol=1e-6)
assert np.all(seq[:, :, -1] == ix - t[:, None])
f.insert(0, "pixel_id", d.pixel_id)
f.to_parquet(base / "features_R4.parquet", index=False)
fold = split(d)
fold.to_csv(base / "folds_R4.csv", index=False)
lag = np.arange(300) - t[:, None]
rb = np.min(np.where((lag > 2) & (a[:, :, -1] > 0), lag, 999), 1)
assert (rb > 6).all()
lab = fold.assign(
    tau=d.tau,
    recovered=d.event_type == 1,
    reburn=rb < 999,
    after=(rb < 999) & (d.event_type == 1) & (rb > d.tau + 6),
    before=d.event_type == 2,
    missing=d.weather_missing,
)
assert (lab.reburn[lab.before]).all()
lab.to_parquet(base / "selection_R4.parquet", index=False)
print(
    lab.groupby("fold").agg(
        {
            "pixel_id": "size",
            "event_id": "nunique",
            "reburn": "sum",
            "before": "sum",
            "after": "sum",
            "missing": "sum",
        }
    )
)
