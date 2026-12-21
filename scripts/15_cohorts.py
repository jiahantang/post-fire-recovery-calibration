"""Stream complete annual tiles and write feature arrays in cohort row order."""

from pathlib import Path
import pandas as pd, numpy as np, pyarrow as pa, pyarrow.parquet as pq
import sys, warnings
from src.labels.core import inputs, landmark, ratios, outcome, onsets
from src.data.merge import channels

warnings.filterwarnings("ignore", "All-NaN slice encountered")
code = sys.argv[1]
root = Path("data/raw") / code
folder = root / "annual"
dest = Path("data/processed")
groups = {
    k: pd.read_csv(root / f"{k}.csv").set_index("pixel_id") for k in ("forest", "plus8")
}
allids = set(groups["forest"].index) | set(groups["plus8"].index)
seen = set()
results = {k: [] for k in groups}
path = Path("data/interim") / f"timeseries_{code}.parquet"
tmp = path.with_suffix(".tmp")
writer = None
cols = [k for k in channels if k != "vpd"]


def process(g, d):
    t0 = g.t0.values
    assert (d[np.arange(len(g)), t0, 7] == g.burn.values).all()
    ix = t0[:, None] + np.arange(-36, 75)
    a = d[np.arange(len(d))[:, None], np.minimum(ix, 299)]
    a[ix > 299] = np.nan
    assert (np.isfinite(a[:, :36, 0]).reshape(len(a), 3, 12).sum(1) >= 2).all()
    ratio = ratios(a[:, :, 0])
    out = outcome(ratio[:, 37:], a[:, 37:, 7], 0.9)
    event, tau, early, cross = landmark(out, 6, 299 - t0)
    keep = early == 0
    assert (tau[keep] >= 1).all()
    seq, times, dnbr = inputs(a, ratio, 6, t0)
    assert (times <= t0[:, None] + 6).all()
    g = g.assign(
        t0=g.year * 100 + g.month,
        dNBR=dnbr,
        event_type=event,
        tau=tau,
        onset_month=onsets(t0, out, event),
    )
    return g.loc[keep].drop(columns=["year", "month", "valid"]), seq[keep]


for tile in sorted(folder.glob("terrain_*.csv")):
    tag = tile.stem.split("_")[1]
    static = pd.read_csv(tile).set_index("pixel_id").replace(-9999, np.nan).sort_index()
    ids = static.index
    assert not seen.intersection(ids) and ids.is_unique
    seen.update(ids)

    def load(k):
        frame = pd.read_csv(folder / f"{k}_{tag}.csv", engine="pyarrow").set_index(
            "pixel_id"
        )
        assert frame.index.is_unique and sorted(frame.index) == list(ids)
        return frame.loc[ids]

    if "--stream" in sys.argv:
        import time
        deadline=time.monotonic()+600
        while not (folder/f"qa_{tag}.csv").exists() and time.monotonic()<deadline:
            time.sleep(2)
    qa = load("qa")
    cube = np.empty((len(ids), 300, len(channels)), np.float32)
    for y in range(2001, 2026):
        table = load(y)
        order = [f"{m:02}_{c}" for m in range(1, 13) for c in cols]
        vals = table[order].values.reshape(-1, len(cols))
        vals = vals.astype(float)
        vals[vals == -9999] = np.nan
        long = pd.DataFrame(vals, columns=cols)
        bits = (
            qa[[f"{y}_{m:02}_01_QA" for m in range(1, 13)]]
            .values.astype("int16")
            .ravel()
        )
        ok = (bits & 3) == 3
        assert not ((long.burn > 0) & ~ok).any()
        long.loc[ok & long.burn.isna(), "burn"] = 0
        long.loc[~ok, "burn"] = np.nan
        long["temp"] -= 273.15
        long["dew"] -= 273.15
        long["precip"] *= 1000
        es = lambda v: 0.6108 * np.exp(17.27 * v / (237.3 + v))
        long["vpd"] = (es(long.temp) - es(long.dew)).clip(lower=0)
        long = long[channels].astype("float32")
        cube[:, (y - 2001) * 12 : (y - 2000) * 12] = long.values.reshape(
            len(ids), 12, -1
        )
        long["qa_flag"] = (long.isna().values @ (1 << np.arange(len(channels)))).astype(
            "uint16"
        )
        long["pixel_id"] = np.repeat(ids, 12)
        long["year_month"] = np.tile(y * 100 + np.arange(1, 13), len(ids))
        arrow = pa.Table.from_pandas(long, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(tmp, arrow.schema, compression="zstd")
        writer.write_table(arrow)
    for name, g in groups.items():
        idx = ids.intersection(g.index)
        if len(idx):
            results[name].append(
                process(g.loc[idx].join(static), cube[ids.get_indexer(idx)])
            )
    print(code, tag, len(seen), flush=True)
assert seen == allids
writer.close()
tmp.replace(path)
assert pq.ParquetFile(path).metadata.num_rows == 300 * len(seen)
for name, parts in results.items():
    d = pd.concat([v[0] for v in parts]).reset_index()
    arr = np.concatenate([v[1] for v in parts])
    d["seq_row"] = np.arange(len(d))
    assert len(d) == len(arr) and d.pixel_id.is_unique
    assert np.all(arr[:, :, -1] == np.r_[np.arange(-36, 0), np.arange(1, 7)])
    assert d.onset_month.notna().equals(d.event_type == 1)
    key = code + "_L6_theta0.90" + ("" if name == "forest" else "_plus8")
    d.to_parquet(dest / f"cohort_{key}.parquet", index=False)
    skey = code + "_L6" if name == "forest" else key
    np.save(dest / f"seq_{skey}.npy", arr)
    np.save(dest / f"mask_{skey}.npy", ~np.isfinite(arr))
    print(
        name,
        arr.shape,
        d.event_type.value_counts().to_dict(),
        d[d.event_type == 2].event_id.nunique(),
    )

