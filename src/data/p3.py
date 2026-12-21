from pathlib import Path
import numpy as np, pandas as pd, yaml, hashlib
from sklearn.model_selection import GroupShuffleSplit
from src.data.p2 import base
from src.models.baselines import transform

cfg = yaml.safe_load(Path("configs/phase3.yaml").read_text())


def dataset(L):
    fp = base / ("folds_R0.csv" if L == 6 else f"folds_R0_L{L}.csv")
    if L == 6:
        assert hashlib.sha256(fp.read_bytes()).hexdigest() == cfg["fold_sha"]
    fold = pd.read_csv(fp)
    d = pd.read_parquet(base / f"cohort_sw_L{L}_theta0.90.parquet")
    f = pd.read_parquet(base / f"features_R0_L{L}_theta0.90.parquet").set_index(
        "pixel_id"
    )
    seq = np.load(base / f"seq_sw_L{L}.npy")
    mask = np.load(base / f"mask_sw_L{L}.npy")
    assert fold.pixel_id.equals(d.pixel_id) and np.array_equal(f.index, d.pixel_id)
    assert np.all(
        seq[:, :, -1] == np.r_[np.arange(-36, 0), np.arange(1, L + 1)]
    ) and np.array_equal(mask, ~np.isfinite(seq))
    assert np.array_equal(d.seq_row, np.arange(len(d)))
    assert (d.event_id == fold.event_id).all()
    lab = fold.assign(tau=d.tau, recovered=d.event_type == 1)
    if L == 6:
        policy = pd.read_parquet(base / "selection_R0.parquet")
        assert policy.pixel_id.equals(lab.pixel_id)
        lab["reburn"] = policy.reburn
    return lab, f, seq


def indices(lab, k, policy):
    train = lab.fold != k
    test = np.flatnonzero(~train)
    if policy == "P1":
        train = train & ~lab.reburn
    if policy == "P2":
        train = train & lab.recovered
    tr = np.flatnonzero(train)
    a, b = next(
        GroupShuffleSplit(1, test_size=0.2, random_state=42).split(
            tr, groups=lab.component.values[tr]
        )
    )
    assert not set(lab.component.values[tr[a]]) & set(lab.component.values[tr[b]])
    return tr, test, tr[a], tr[b]


def design(f, seq, train, other, variant):
    static = [
        "elevation",
        "slope",
        "aspect_sin",
        "aspect_cos",
        "fire_sin",
        "fire_cos",
        "fire_year",
    ] + [f"igbp{i}" for i in range(1, 6)]
    if variant != "A5":
        static += ["dNBR"]
    if variant == "A3":
        static = list(f.columns)
    if variant == "A1":
        static = []
    use = np.r_[train, other]
    if static:
        z = f[static].to_numpy(dtype=float)
        med = np.nanmedian(z[train], axis=0)
        bad = ~np.isfinite(z)
        z = np.where(bad, np.nan_to_num(med), z)
        std = z[train].std(0)
        z = np.c_[(z - z[train].mean(0)) / np.where(std > 1e-7, std, 1), bad][use]
    else:
        z = np.empty((len(use), 0))
    x = seq[use, : 36 if variant == "A5" else None].copy()
    if variant == "A4":
        x = x[:, :, [0, 1, 2, 3, 8, 9, 10]]
    bad = ~np.isfinite(x)
    # Weather is already standardized per pixel on its pre-fire window.
    a = x[: len(train), :, :4]
    x[:, :, :4] = (x[:, :, :4] - np.nanmean(a, (0, 1))) / np.nanstd(a, (0, 1)).clip(
        min=1e-6
    )
    x[:, :, -1] /= 36
    x = np.concatenate([np.where(bad, 0, x), bad], 2)
    assert np.isfinite(x).all() and np.isfinite(z).all()
    return x.astype("float32"), z.astype("float32")
