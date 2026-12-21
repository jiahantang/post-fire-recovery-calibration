from src.data.p2 import cfg, base, cohort
import pandas as pd, numpy as np

d = cohort("R4")
x = np.load(base / "seq_R4_L6.npy", mmap_mode="r")
m = np.load(base / "mask_R4_L6.npy", mmap_mode="r")
assert (d.seq_row == np.arange(len(d))).all()
empty = m[:, :, 4:8].all((1, 2))
assert empty.sum() == 1200
rng = np.random.default_rng(cfg["seed"])
take = np.sort(
    np.concatenate(
        [
            rng.choice(g.index, min(cfg["cap"], len(g)), replace=False)
            for _, g in d.groupby("event_id")
        ]
    )
)
rows = []
for name, ids in [
    ("full", np.arange(len(d))),
    ("full_weather", np.flatnonzero(~empty)),
    ("cap", take),
    ("cap_weather", take[~empty[take]]),
]:
    q = d.iloc[ids].copy()
    counts = q.groupby("event_id").size()
    counts.value_counts().sort_index().rename_axis("pixels").rename("n_events").to_csv(
        f"reports/R4_sizes_{name}.csv"
    )
    rows.append(
        dict(
            version=name,
            N=len(q),
            events=len(counts),
            missing=int(empty[ids].sum()),
            minimum=counts.min(),
            q25=counts.quantile(0.25),
            median=counts.median(),
            q75=counts.quantile(0.75),
            p90=counts.quantile(0.9),
            maximum=counts.max(),
        )
    )
    if name != "full":
        if name.startswith("cap"):
            assert counts.max() <= cfg["cap"]
        q["original_row"] = q.seq_row
        q["seq_row"] = np.arange(len(q))
        q["weather_missing"] = empty[ids]
        q.to_parquet(base / f"cohort_R4_{name}.parquet", index=False)
        for prefix, a in [("seq", x), ("mask", m)]:
            path = base / f"{prefix}_R4_{name}.npy"
            np.save(path, a[ids])
            assert np.array_equal(np.load(path), a[ids], equal_nan=True)
pd.DataFrame(rows).to_csv("reports/R4_summary.csv", index=False)
print(rows)
