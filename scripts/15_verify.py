"""Independently verify membership and confirmation times against raw CSVs."""

import numpy as np, pandas as pd, sys
from pathlib import Path

code = sys.argv[1]
root = Path("data/raw") / code
files = root / "annual"
from collections import Counter

seen = {}
for name in ["forest", "plus8"]:
    g = pd.read_csv(root / f"{name}.csv").set_index("pixel_id")
    suffix = "" if name == "forest" else "_plus8"
    cohort = pd.read_parquet(
        f"data/processed/cohort_{code}_L6_theta0.90{suffix}.parquet"
    ).set_index("pixel_id")
    # A reproducible random audit includes excluded cases as well.
    take = g.sample(min(1000, len(g)), random_state=42)
    checked = Counter()
    for tile in sorted(files.glob("2001_*.csv")):
        ids = pd.Index(pd.read_csv(tile, usecols=["pixel_id"]).pixel_id)
        sub = take.loc[ids.intersection(take.index)]
        if sub.empty:
            continue
        key = tile.stem.split("_")[1]
        seq = []
        for y in range(2001, 2026):
            path = files / f"{y}_{key}.csv"
            columns = ["pixel_id"] + [
                f"{m:02}_{c}" for m in range(1, 13) for c in ["ndvi", "burn"]
            ]
            frame = pd.read_csv(path, usecols=columns, engine="pyarrow").set_index(
                "pixel_id"
            )
            seq.append(
                frame.loc[sub.index, columns[1:]]
                .values.astype("float32")
                .reshape(len(sub), 12, 2)
            )
        for (pid, row), a in zip(sub.iterrows(), np.concatenate(seq, 1)):
            zero = int(row.t0)
            a[a == -9999] = np.nan
            assert a[zero, 1] == row.burn
            med = np.nanmedian(a[zero - 36 : zero, 0].reshape(3, 12), 0)
            hits = []
            end = min(66, 297 - zero)
            k, t = 0, end
            for j in range(1, end + 1):
                x, b = a[zero + j]
                if j >= 3 and b > 0:
                    k, t = 2, j
                    break
                if hits and j - hits[-1] > 3:
                    hits = []
                if np.isnan(x) or med[j % 12] == 0:
                    continue
                if np.float32(x / med[j % 12]) >= np.float32(0.9):
                    hits.append(j)
                else:
                    hits = []
                if len(hits) == 3:
                    k, t = 1, j
                    break
            if t <= 6:
                assert pid not in cohort.index
                checked["excluded"] += 1
            else:
                v = cohort.loc[pid]
                assert (v.event_type, v.tau) == (k, t - 6)
                if k == 1:
                    onset = zero + hits[0]
                    assert v.onset_month == (2001 + onset // 12) * 100 + onset % 12 + 1
                checked["kept"] += 1
    assert sum(checked.values()) == len(take)
    print(code, name, dict(checked))
