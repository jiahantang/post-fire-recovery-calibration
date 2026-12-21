import numpy as np
import pytest, torch
from src.models.p4 import Monthly, CoxPH, Surv
from src.models.ig import reference
from src.data.p3 import base, dataset
import pandas as pd


def test_cox_time_sums():
    rng = np.random.default_rng(4)
    y = Surv.from_arrays(rng.random(101) < 0.73, rng.integers(1, 61, 101))
    raw = rng.normal(size=(101, 1))
    np.testing.assert_allclose(Monthly()(y, raw), CoxPH()(y, raw))
    np.testing.assert_allclose(
        Monthly().gradient(y, raw), CoxPH().gradient(y, raw), atol=1e-12
    )


def test_climatology():
    x = np.zeros((2, 42, 22))
    x[:, :36, :8] = np.arange(36)[None, :, None]
    x[:, 1, 11] = 1
    x[:, 36:, :8] = 999
    z = np.ones((2, 26))
    b, c = reference(x, 2, z)
    assert (b[:, 36, 0] == 19).all() and (b[:, 36, 1] == 13).all()
    assert (b[:, 36, 11] == 0).all() and (b[:, 41, 2] == 18).all()
    assert (c[:, 12] == 2).all() and (c[:, 25] == 0).all()
    np.testing.assert_equal(c[:, :12], z[:, :12])


@pytest.mark.parametrize("num", [6, 7])
def test_right_truncation(num):
    from src.models.neural import neural

    x = np.random.default_rng(7).normal(size=(16, 4))
    t = np.arange(3, 51, 3)
    e = np.ones(16, bool)

    def fit(u, v):
        return neural(
            num,
            x,
            u,
            v,
            x,
            dict(
                width=8,
                layers=1,
                drop=0.1,
                epochs=2,
                lr=0.001,
                wd=0.001,
                alpha=0.5,
                sigma=0.2,
            ),
            42,
            horizon=36,
        )

    p = fit(t, e)
    assert p.shape == (16, 36)
    np.testing.assert_allclose(p, fit(t.clip(max=36), e & (t <= 36)))


@pytest.mark.skipif(not (base / "selection_R4.parquet").exists(), reason="requires R4")
def test_grouped_folds():
    sw = dataset(6)[0]
    assert sw.pixel_id.is_unique
    assert ((sw.temporal == "train") == (sw.t0 // 100 <= 2015)).all()
    d = pd.read_parquet(base / "selection_R4.parquet")
    assert d.pixel_id.is_unique and d.groupby("event_id").size().max() <= 300
    for key in ["event_id", "block", "component"]:
        assert d.groupby(key).fold.nunique().max() == 1
    assert d.fold.nunique() == 5
    assert not (d.before & d.after).any() and d.reburn[d.before | d.after].all()
