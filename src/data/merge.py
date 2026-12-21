from pathlib import Path
import pandas as pd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

channels = [
    "ndvi",
    "nirv",
    "nbr",
    "temp",
    "precip",
    "soil",
    "vpd",
    "burn",
    "evi",
    "dew",
]


def merge(cfg, root, ids):
    src = root / "annual"

    def load(tag):
        files = sorted(src.glob(f"{tag}_*.csv"))
        if not files:
            raise FileNotFoundError(tag)
        frame = pd.concat([pd.read_csv(f) for f in files]).set_index("pixel_id")
        assert frame.index.is_unique and sorted(frame.index) == sorted(ids), tag
        return frame.loc[ids].replace(-9999, np.nan)

    years = range(cfg["start"], cfg["end"] + 1)
    cube = np.empty((len(ids), 12 * len(years), len(channels)), np.float32)
    cols = [k for k in channels if k != "vpd"]
    path = Path("data/interim") / f"timeseries_{cfg['region']}.parquet"
    tmp = path.with_suffix(".tmp")
    qa = load("qa")
    for j, y in enumerate(years):
        frame = load(y)
        ordered = [f"{m:02}_{c}" for m in range(1, 13) for c in cols]
        long = pd.DataFrame(frame[ordered].values.reshape(-1, len(cols)), columns=cols)
        bits = (
            qa[[f"{y}_{m:02}_01_QA" for m in range(1, 13)]]
            .fillna(0)
            .to_numpy(dtype=np.int16)
            .ravel()
        )
        valid = (bits & 3) == 3
        assert not ((long.burn > 0) & ~valid).any()
        long.loc[valid & long.burn.isna(), "burn"] = 0
        long.loc[~valid, "burn"] = np.nan
        long["temp"] -= 273.15
        long["dew"] -= 273.15
        long["precip"] *= 1000
        es = lambda t: 0.6108 * np.exp(17.27 * t / (237.3 + t))
        long["vpd"] = (es(long.temp) - es(long.dew)).clip(lower=0)
        cube[:, 12 * j : 12 * j + 12] = long[channels].values.reshape(len(ids), 12, -1)
        long = long.astype("float32")
        long["qa_flag"] = (
            long[channels].isna().values @ (1 << np.arange(len(channels)))
        ).astype("uint16")
        long["pixel_id"] = np.repeat(ids, 12)
        long["year_month"] = np.tile(y * 100 + np.arange(1, 13), len(ids))
        table = pa.Table.from_pandas(long, preserve_index=False)
        if not j:
            writer = pq.ParquetWriter(tmp, table.schema, compression="zstd")
        writer.write_table(table)
    writer.close()
    tmp.replace(path)
    return cube, load("terrain")
