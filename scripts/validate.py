from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq, yaml

cfg = yaml.safe_load(Path("configs/phase1.yaml").read_text())
region = cfg["region"]
base = Path("data/processed")
counts = pd.read_csv("reports/confirmation_counts.csv")
assert len(counts) == len(cfg["landmarks"]) * len(cfg["thresholds"]) + 2
for row in counts.itertuples():
    d = pd.read_parquet(base / f"cohort_{row.key}.parquet")
    key = f"{region}_L{row.L}" if row.key.endswith("theta0.90") else row.key
    seq = np.load(base / f"seq_{key}.npy", mmap_mode="r")
    mask = np.load(base / f"mask_{key}.npy", mmap_mode="r")
    assert len(d) == row.N and d.pixel_id.is_unique and d.event_id.notna().all()
    assert d.event_type.isin([0, 1, 2]).all() and d.tau.between(1, 60).all()
    assert (d.seq_row.values == np.arange(len(d))).all()
    assert seq.shape == (len(d), 36 + row.L, 11)
    assert np.array_equal(mask, ~np.isfinite(seq))
    assert np.all(seq[:, :, -1] == np.r_[np.arange(-36, 0), np.arange(1, row.L + 1)])
    assert (d.t0 // 100 * 12 + d.t0 % 100 + row.L + d.tau <= cfg["end"] * 12 + 10).all()
    print(row.key, seq.shape)
n = pq.ParquetFile(f"data/interim/timeseries_{region}.parquet").metadata.num_rows
ids = set()
for k in ["forest", "plus8"]:
    ids.update(pd.read_csv(f"data/raw/{region}/{k}.csv").pixel_id)
assert n == len(ids) * 12 * (cfg["end"] - cfg["start"] + 1)
print("long_rows", n)
# Independent month-by-month audit from the long table for all forest candidates.
f = pd.read_csv(f"data/raw/{region}/forest.csv").set_index("pixel_id")
long = pd.read_parquet(
    f"data/interim/timeseries_{region}.parquet",
    columns=["pixel_id", "year_month", "burn", "ndvi"],
)
long = long[long.pixel_id.isin(f.index)].sort_values(["pixel_id", "year_month"])
a = long[["ndvi", "burn"]].to_numpy().reshape(len(f), -1, 2)
check = {}
repeat = 0
for (pid, row), series in zip(f.sort_index().iterrows(), a):
    zero = int(row.t0)
    baseline = np.nanmedian(series[zero - 36 : zero, 0].reshape(3, 12), axis=0)
    hits = []
    t, k = 0, 0
    repeat += bool(np.any(series[zero + 3 : min(zero + 67, len(series) - 2), 1] > 0))
    for j, (v, b) in enumerate(series[zero + 1 :], 1):
        if j > 2 and b > 0:
            t, k = j, 2
            break
        if hits and j - hits[-1] > 3:
            hits = []
        if np.isnan(v):
            continue
        if v / baseline[j % 12] >= 0.9:
            hits.append(j)
        else:
            hits = []
        if len(hits) == 3:
            t, k = hits[-1], 1
            break
    if k and t <= 6:
        continue
    stop = min(66, len(series) - zero - 3)
    check[pid] = (k, t - 6) if k and t <= stop else (0, stop - 6)
actual = pd.read_parquet(base / f"cohort_{region}_L6_theta0.90.parquet").set_index(
    "pixel_id"
)
assert check == {i: (k, t) for i, k, t in actual[["event_type", "tau"]].itertuples()}
print(
    "verified",
    len(check),
    "reburn",
    sum(k == 2 for k, t in check.values()),
    "fire_groups",
    actual.loc[actual.event_type == 2, "event_id"].nunique(),
    "repeat_ignoring_recovery_before_landmark_filter",
    repeat,
)
