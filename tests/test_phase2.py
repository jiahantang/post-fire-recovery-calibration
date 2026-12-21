import numpy as np, pandas as pd, pytest
from src.eval.p2 import T, ipcw, ibs, loss, auc, antolini, km
from src.data.p2 import cohort, base, month, features
from src.models.baselines import transform
from sksurv.metrics import (
    concordance_index_censored,
    brier_score,
    integrated_brier_score,
    cumulative_dynamic_auc,
)
from sksurv.util import Surv


def test_compare():
    rng = np.random.default_rng(42)
    t = np.arange(1, 61)
    e = rng.random(len(t)) > 0.25
    e[0] = True
    a = pd.DataFrame({"tau": t, "recovered": e})
    s = np.exp(-rng.uniform(0.01, 0.2, (len(t), 1)) * T)
    y = Surv.from_arrays(e, t)
    w = ipcw(a, t, e)
    np.testing.assert_allclose(
        loss(s, w).mean(0), brier_score(y, y, s, T)[1], atol=1e-10
    )
    assert abs(ibs(s, w) - integrated_brier_score(y, y, s, T)) < 1e-10
    truncated = concordance_index_censored(e & (t <= 36), t, 1 - s[:, 11])[0]
    assert abs(antolini(t, e, s) - truncated) < 1e-10
    grid = np.array([3, 6, 12, 24, 36])
    np.testing.assert_allclose(
        [auc(s, w, j - 1) for j in grid],
        cumulative_dynamic_auc(y, y, 1 - s[:, grid - 1], grid)[0],
        atol=1e-9,
    )
    print(
        "crosscheck",
        abs(antolini(t, e, s) - truncated),
        np.max(abs(loss(s, w).mean(0) - brier_score(y, y, s, T)[1])),
    )


def test_time_varying_concordance():
    a = np.ones((3, 36))
    a[:, :] = np.array([0.1, 0.2, 0.4])[:, None]
    a[2, 1:] = 0.15
    assert antolini(np.array([1, 2, 3]), np.ones(3, bool), a) == pytest.approx(2 / 3)
    assert antolini(np.array([1, 2, 3]), np.ones(3, bool), a * 0) == 0.5


def test_feature_time():
    d = cohort().sample(1000, random_state=42).reset_index(drop=True)
    ix = month(d)[:, None] + np.r_[np.arange(-36, 0), 1:7]
    a = np.random.default_rng(42).uniform(0.01, 1, (len(d), 42, 7))
    f = features(d, a, ix)
    assert not set(["tau", "onset_month", "reburn", "event_type", "event_id"]) & set(f)
    ix[-1, -1] += 1
    with pytest.raises(AssertionError):
        features(d, a, ix)


def test_fit_only():
    a = np.array([[1.0], [np.nan], [5.0]])
    train, test = transform(a, np.array([[np.nan], [2000.0]]))
    assert test[0, 0] == pytest.approx(0)
    assert test[0, 1] > 0
    assert train.shape[1] == 2


def test_blocks():
    f = pd.read_csv(base / "folds_R0.csv")
    for key in ("event_id", "block"):
        assert f.groupby(key).fold.nunique().max() == 1
    assert f.fold.nunique() == 5


def test_km():
    np.testing.assert_allclose(
        km(np.array([1, 1, 2]), np.array([1, 0, 1]), 2), [2 / 3, 0]
    )


def test_cluster_pairs():
    from src.eval.inference import pair_weights, bootstrap_auc

    rng = np.random.default_rng(82)
    t = np.arange(1, 61)
    e = t % 5 != 0
    g = t % 11
    s = np.exp(-rng.uniform(0.02, 0.1, (60, 1)) * T)
    w = rng.integers(1, 4, size=(10, 11)).astype(float)
    a = pair_weights(t, e, s, g, w)
    ip = ipcw(pd.DataFrame(dict(tau=t, recovered=e)), t, e)
    b = bootstrap_auc(s, ip, 11, w[:, g])
    for i, count in enumerate(w):
        ids = np.repeat(np.arange(60), count[g].astype(int))
        assert a[i] == pytest.approx(antolini(t[ids], e[ids], s[ids]))
        assert b[i] == pytest.approx(auc(s[ids], tuple(z[ids] for z in ip), 11))
