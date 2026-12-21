from pathlib import Path
import numpy as np, pandas as pd, yaml, json, warnings
from src.data.merge import merge, channels
from src.labels.core import inputs, ratios, outcome, landmark
from src.labels.core import legacy_landmark, onsets

cfg = yaml.safe_load(Path("configs/phase1.yaml").read_text())
region = cfg["region"]
root = Path("data/raw") / region
dest = Path("data/processed")
flow = json.loads((root / "flow.json").read_text())
groups = {k: pd.read_csv(root / f"{k}.csv") for k in flow}
ids = pd.Index(sorted(set().union(*(set(f.pixel_id) for f in groups.values()))))
cube, static = merge(cfg, root, ids)
print("merged", cube.shape, flush=True)
stats = []
rng = np.random.default_rng(cfg["seed"])
warnings.filterwarnings("ignore", "All-NaN slice encountered")
for name, df in groups.items():
    df = df.join(static, on="pixel_id")
    t0 = df.t0.values.copy()
    rows = ids.get_indexer(df.pixel_id)
    assert (cube[rows, t0, 7] == df.burn.values).all()
    last = cube.shape[1] - 1 - t0
    # Leave sufficient room for all future confirmations, even across gaps.
    t = t0[:, None] + np.arange(-36, last.max() + 1)
    raw = cube[rows[:, None], t.clip(max=cube.shape[1] - 1)]
    raw[t >= cube.shape[1]] = np.nan
    assert (np.isfinite(raw[:, :36, 0]).reshape(-1, 3, 12).sum(1) >= 2).all()
    df["t0"] = df.year * 100 + df.month
    df = df.drop(columns=["gap", "pass_ndvi", "year", "month"])
    ndvi = ratios(raw[:, :, 0])
    outcomes = {
        ("ndvi", v): outcome(ndvi[:, 37:], raw[:, 37:, 7], v) for v in cfg["thresholds"]
    }
    outcomes["nirv", 0.90] = outcome(ratios(raw[:, :, 1])[:, 37:], raw[:, 37:, 7], 0.90)
    if name == "forest":
        # Missingness for the main pre-landmark cohort before outcome exclusion.
        rain = np.isin(np.arange(cube.shape[1]) % 12 + 1, cfg["rain_months"])
        yn = rows[df.province.values == 1]
        miss = {
            k: float(np.isnan(cube[rows, :, i]).mean()) for i, k in enumerate(channels)
        }
        miss.update({k: float(df[k].isna().mean()) for k in static})
        for label, ix in [("rain", rain), ("dry", ~rain)]:
            miss[label] = float(np.isnan(cube[yn, :, 0][:, ix]).mean())
    for L in cfg["landmarks"]:
        if name != "forest" and L != 6:
            continue
        seq, times, dnbr = inputs(raw, ndvi, L, t0)
        df["dNBR"] = dnbr
        if name == "forest":
            miss["dNBR"] = float(np.isnan(dnbr).mean())
        for (index, v), out in outcomes.items():
            main = L == 6 and v == 0.90 and index == "ndvi"
            if not main and (name != "forest" or (index == "nirv" and L != 6)):
                continue
            event, tau, early, cross = landmark(out, L, last, cfg["horizon"])
            keep = early == 0
            sample = df.loc[keep].copy()
            sample["event_type"] = event[keep]
            sample["tau"] = tau[keep]
            assert (tau[keep] >= 1).all()
            sample["onset_month"] = onsets(t0, out, event)[keep]
            if main and name == "forest":
                _, tmp, old_early, old_cross = legacy_landmark(out, L, last)
                assert (old_cross == cross).all()
                audit = pd.DataFrame(
                    dict(
                        pixel_id=df.pixel_id.values[cross],
                        naive_tau=out[0][cross] - L,
                        old_tmp=tmp[cross],
                        new_tau=tau[cross],
                    )
                )
                assert not set(audit.pixel_id) & set(df.pixel_id.values[old_early == 0])
                audit.to_parquet("data/interim/cross.parquet")
                print(audit.describe(), flush=True)
            sample["seq_row"] = np.arange(len(sample))
            suffix = ("" if index == "ndvi" else "_nirv") + (
                "" if name == "forest" else "_plus8"
            )
            key = f"{region}_L{L}_theta{v:.2f}" + suffix
            sample.to_parquet(dest / f"cohort_{key}.parquet", index=False)
            arr = seq[keep]
            subset = rng.choice(
                np.flatnonzero(keep), min(1000, len(sample)), replace=False
            )
            assert (times[subset] <= t0[subset, None] + L).all()
            assert np.array_equal(
                times[subset] - t0[subset, None],
                arr[np.searchsorted(np.flatnonzero(keep), subset), :, -1],
            )
            seqkey = (
                f"{region}_L{L}"
                if index == "ndvi" and v == 0.9 and name == "forest"
                else key
            )
            np.save(dest / f"seq_{seqkey}.npy", arr)
            np.save(dest / f"mask_{seqkey}.npy", ~np.isfinite(arr))
            stats.append(
                dict(
                    key=key,
                    L=L,
                    theta=v,
                    index=index,
                    group=name,
                    early1=int((early == 1).sum()),
                    early2=int((early == 2).sum()),
                    cross=int(cross.sum()),
                    N=len(sample),
                    checks=len(subset),
                )
            )
            if main and name == "forest":
                main_df = sample
                main_shape = arr.shape
                missing_burn = int(np.isnan(raw[:, :36, 7]).any(1).sum())
                invalid_base = int(
                    (np.nanmedian(raw[:, :36, 0].reshape(-1, 3, 12), 1) <= 0)
                    .any(1)
                    .sum()
                )
    del raw
pd.DataFrame(stats).to_csv("reports/confirmation_counts.csv", index=False)
