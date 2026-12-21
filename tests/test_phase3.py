import numpy as np
import torch
import pytest
from src.data.p3 import dataset, design, indices, base
from src.models.deeprecover import DeepRecover, survival, objective


def test_likelihood():
    t = torch.tensor([1, 2, 37])
    e = torch.tensor([True, False, True])
    logits = torch.zeros(3, 36)
    logits[:, 0] = np.log(3.0)
    assert objective(logits, None, t, e, {}).item() == pytest.approx(
        -np.mean(np.log([0.75, 0.125, 0.25 * 2**-35]))
    )
    pmf = torch.zeros(3, 37)
    assert objective(
        pmf, None, t, e, dict(alpha=1.0, sigma=0.1)
    ).item() == pytest.approx(-np.log(np.array([1, 35, 1]) / 37).mean())


@pytest.mark.parametrize("v", ["A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "DDH"])
def test_encoders(v):
    n = 7 if v == "A4" else 11
    d = 0 if v == "A1" else 60 if v == "A3" else 26
    l = 36 if v == "A5" else 42
    model = DeepRecover(v, n, d, l)
    x = torch.randn(5, l, n * 2)
    x[:, :, n:] = 0
    x[:, 0, n : n + n - 3] = 1
    z = torch.randn(5, d)
    y, a = model(x, z)
    if v == "DDH":
        assert a is not None and a > 0
    s = survival(y, model.pmf)
    assert s.shape == (5, 36) and (s.diff() <= 0).all()
    loss = objective(
        y,
        a,
        torch.tensor([1, 10, 2, 36, 60]),
        torch.tensor([1, 1, 0, 0, 1]),
        dict(alpha=0.6, beta=0.1, sigma=0.2),
    )
    loss.backward()
    assert all(
        p.grad is not None and p.grad.isfinite().all() for p in model.parameters()
    )
    if v == "A2":
        model.eval()
        before = model(x, z)[0]
        x[:, 0, :n] += 500
        torch.testing.assert_close(before, model(x, z)[0])


@pytest.mark.skipif(not (base / "seq_sw_L6.npy").exists(), reason="local cohorts")
def test_design():
    for l in (3, 6, 12):
        lab, f, seq = dataset(l)
        assert lab.groupby("event_id").fold.nunique().max() == 1
        assert lab.groupby("component").fold.nunique().max() == 1
        tr, te, *_ = indices(lab, 0, "P0")
        if l != 6:
            continue
        for p in ("P1", "P2"):
            u, r, *_ = indices(lab, 0, p)
            assert np.array_equal(te, r) and set(u) <= set(tr)
        x, z = design(f, seq, tr, te, "A5")
        a, b = design(f, seq, tr, te, "A2")
        seq[te, :, :8] = 200.0
        f.loc[f.index[te], "elevation"] = 9000.0
        c, d = design(f, seq, tr, te, "A2")
        np.testing.assert_array_equal(a[: len(tr)], c[: len(tr)])
        np.testing.assert_array_equal(b[: len(tr)], d[: len(tr)])
        seq[tr, 36:, :8] = 200.0
        f["dNBR"] = 100.0
        g, h = design(f, seq, tr, te, "A5")
        np.testing.assert_array_equal(x[: len(tr)], g[: len(tr)])
        np.testing.assert_array_equal(z[: len(tr)], h[: len(tr)])
