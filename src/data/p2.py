from pathlib import Path
import numpy as np, pandas as pd, yaml
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupKFold

cfg = yaml.safe_load(Path("configs/phase2.yaml").read_text())
base = Path("data/processed")


def cohort(region="sw", plus=False):
    return pd.read_parquet(
        base / f"cohort_{region}_L6_theta0.90{('_plus8' if plus else '')}.parquet"
    )


def month(d):
    return ((d.t0 // 100 - 2001) * 12 + d.t0 % 100 - 1).to_numpy()


def slope(x):
    t = np.arange(x.shape[1])[None, :] + np.where(np.isfinite(x), 0, np.nan)
    z = t - np.nanmean(t, 1, keepdims=True)
    return np.nansum(z * x, 1) / np.where(
        np.nansum(z * z, 1) > 0, np.nansum(z * z, 1), np.nan
    )


def features(d, a, ix, L=6):
    assert np.array_equal(
        ix - month(d)[:, None],
        np.broadcast_to(np.r_[np.arange(-36, 0), 1 : L + 1], ix.shape),
    )
    assert (ix <= month(d)[:, None] + L).all()
    # NDVI, NIRv, NBR, temp, precip, VPD, soil
    pre = a[:, :36]
    post = a[:, 36:]
    x = pre[:, :, 0]
    m = np.nanmedian(pre.reshape(len(d), 3, 12, -1), 1)
    r = post[:, :, 0] / m[:, np.arange(1, L + 1) % 12, 0]
    j = np.argmin(np.where(np.isnan(r), np.inf, r), axis=1) + 1
    j = np.where(np.isfinite(r).any(1), j, np.nan)
    fire_angle = (d.t0 % 100 - 1) * np.pi / 6
    f = pd.DataFrame(
        dict(
            ndvi_mean=np.nanmean(x, 1),
            ndvi_trend=slope(x),
            ndvi_amp=np.ptp(m[:, :, 0], 1),
            ndvi_cv=np.nanstd(x, 1) / np.nanmean(x, 1),
            nirv_mean=np.nanmean(pre[:, :, 1], 1),
            dNBR=np.nanmedian(pre[:, -3:, 2], 1) - np.nanmin(post[:, :2, 2], 1),
            min_ratio=np.nanmin(r, 1),
            min_month=j,
            R6=r[:, -1],
            R_slope=slope(r[:, -3:]),
            nirv_ratio=post[:, -1, 1] / m[:, L % 12, 1],
            rain_anom=post[:, :, 4].sum(1)
            - pre[:, :, 4]
            .reshape(-1, 3, 12)[:, :, np.arange(1, L + 1) % 12]
            .sum(2)
            .mean(1),
            temp_anom=post[:, :, 3].mean(1)
            - pre[:, :, 3]
            .reshape(-1, 3, 12)[:, :, np.arange(1, L + 1) % 12]
            .mean((1, 2)),
            vpd_max=np.nanmax(post[:, :, 5], 1),
            soil=post[:, -1, 6],
            elevation=d.elevation,
            slope=d.slope,
            aspect_sin=d["asin"],
            aspect_cos=d.acos,
            fire_sin=np.sin(fire_angle),
            fire_cos=np.cos(fire_angle),
            fire_year=d.t0 // 100,
        )
    )
    for k in range(1, 6):
        f[f"igbp{k}"] = (d.LC_Type1 == k).astype(float)
    return f.rename(columns={"R6": f"R{L}"}).replace([np.inf, -np.inf], np.nan)


def split(d):
    bx = np.floor(d.x * 463.3127165279165 / cfg["block_m"]).astype(int)
    by = np.floor(d.y * 463.3127165279165 / cfg["block_m"]).astype(int)
    block = bx * 10000 + by
    i = pd.factorize(block)[0]
    j = pd.factorize(d.event_id)[0] + i.max() + 1
    g = connected_components(
        coo_matrix((np.ones(len(d)), (i, j)), shape=(j.max() + 1,) * 2), directed=False
    )[1][i]
    out = d[["pixel_id", "event_id", "t0"]].assign(block=block, component=g, fold=-1)
    for k, (_, test) in enumerate(GroupKFold(cfg["folds"]).split(d, groups=g)):
        out.loc[test, "fold"] = k
    out["temporal"] = np.where(d.t0 // 100 <= cfg["train_until"], "train", "test")
    for key in ["block", "event_id"]:
        assert out.groupby(key).fold.nunique().max() == 1
    return out


def prepare():
    d = cohort()
    cols = ["ndvi", "nirv", "nbr", "temp", "precip", "vpd", "soil", "burn"]
    long = pd.read_parquet(
        "data/interim/timeseries_sw.parquet", columns=["pixel_id", "year_month"] + cols
    )
    q = long[long.pixel_id.isin(d.pixel_id)].sort_values(["pixel_id", "year_month"])
    assert len(q) == len(d) * 300
    assert np.array_equal(
        q.year_month.values.reshape(-1, 300),
        np.tile(
            [y * 100 + m for y in range(2001, 2026) for m in range(1, 13)], (len(d), 1)
        ),
    )
    a = q[cols].values.reshape(len(d), 300, -1)[
        np.argsort(np.argsort(d.pixel_id.values))
    ]
    t = month(d)
    assert (a[np.arange(len(d)), t, -1] == d.burn).all()
    ix = t[:, None] + np.r_[np.arange(-36, 0), 1:7]
    f = features(d, a[np.arange(len(d))[:, None], ix, :-1].astype(float), ix)
    assert np.allclose(f.dNBR, d.dNBR, equal_nan=True, atol=1e-6)
    assert np.allclose(
        f.R6, np.load(base / "seq_sw_L6.npy")[:, -1, 3], equal_nan=True, atol=1e-6
    )
    f.isna().mean().to_csv("reports/feature_missing.csv", header=["missing"])
    f.insert(0, "pixel_id", d.pixel_id)
    f.to_parquet(base / "features_R0_L6_theta0.90.parquet", index=False)
    folds = split(d)
    folds.to_csv(base / "folds_R0.csv", index=False)
    print(folds.groupby("fold").size())
    lag = np.arange(300) - t[:, None]
    rb = np.min(np.where((lag > 2) & (a[:, :, -1] > 0), lag, 999), 1)
    lab = d[["pixel_id", "event_id", "tau"]].assign(
        recovered=d.event_type == 1,
        reburn=rb < 999,
        after=(rb < 999) & (d.event_type == 1) & (rb > d.tau + 6),
        before=d.event_type == 2,
    )
    assert lab.reburn.sum() == 761 and lab.after.sum() == 690
    lab.to_parquet(base / "selection_R0.parquet", index=False)


if __name__ == "__main__":
    prepare()
