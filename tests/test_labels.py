import numpy as np
import pytest
from src.labels.core import outcome, landmark, inputs, ratios


@pytest.mark.parametrize(
    "high,missing,burn,expected",
    [
        ([8, 9, 10], [], [], (1, 4, 0, False)),
        ([8, 9, 10], [], [7], (2, 1, 0, False)),
        ([3, 4, 5], [], [], (0, 10, 1, False)),
        ([7, 10, 11], [8, 9], [], (1, 5, 0, False)),
        ([8, 9], [], [], (0, 10, 0, False)),
        ([17, 18], [], [], (0, 10, 0, False)),
        ([9, 10, 11], [], [1, 2], (1, 5, 0, False)),
        ([6, 8, 9], [7], [], (1, 3, 0, True)),
        ([7, 11, 12], [8, 9, 10], [], (0, 10, 0, False)),
        ([7, 8, 9], [], [9], (2, 3, 0, False)),
        ([], [], [6], (0, 10, 2, False)),
        ([14, 15, 16], [], [], (1, 10, 0, False)),
    ],
)
def test_labels(high, missing, burn, expected):
    x = np.zeros((1, 18))
    b = x.copy()
    for months, arr, value in [(high, x, 0.9), (missing, x, np.nan), (burn, b, 1)]:
        for i in months:
            arr[0, i - 1] = value
    result = landmark(outcome(x, b, 0.9), 6, 18)
    if result[2][0] == 0:
        assert result[1][0] >= 1
    assert tuple(a[0] for a in result) == expected


def test_horizon():
    x = np.zeros((1, 90))
    x[:, 66:] = 1
    assert landmark(outcome(x, np.zeros_like(x), 0.9), 6, 90)[1][0] == 60
    assert landmark(outcome(x, np.zeros_like(x), 0.9), 6, 90)[0][0] == 0


@pytest.mark.parametrize("L", [3, 6, 12])
def test_no_future(L):
    rng = np.random.default_rng(42)
    a = rng.random((1000, 110, 7))
    t = rng.integers(36, 240, 1000)

    def build():
        return inputs(a, ratios(a[:, :, 0]), L, t)

    x, times, d = build()
    assert x.shape == (1000, 36 + L, 11)
    assert (times <= t[:, None] + L).all() and (times != t[:, None]).all()
    np.testing.assert_allclose(x[:, :36, 4:8].mean(1), 0, atol=1e-6)
    a[:, 37 + L :] = 999
    a[:, 36] = 999
    for left, right in zip((x, times, d), build()):
        np.testing.assert_array_equal(left, right)
    np.testing.assert_allclose(
        d, np.median(a[:, 33:36, 2], axis=1) - np.min(a[:, 37:39, 2], axis=1)
    )


def test_tied_competing_risks():
    import pandas as pd
    from src.viz.audit import curves

    c = curves(pd.DataFrame(dict(tau=[1, 1, 1, 2], event_type=[0, 1, 2, 1])), 2)
    np.testing.assert_allclose(c, [[0, 0, 0], [0.25, 0.25, 0.25], [0.75, 0.25, 1]])


def test_calendar_baseline():
    x = np.tile(np.arange(1.0, 13), 4)[None, :]
    x[0, 0] = np.nan
    np.testing.assert_allclose(ratios(x)[:, 36:], 1)


@pytest.mark.parametrize(
    "months,expected",
    [
        ([5, 7, 8], (1, 2, 0, True)),
        ([2, 3, 4], (0, 10, 1, False)),
        ([4, 5, 6], (0, 10, 1, False)),
    ],
)
def test_confirmation(months, expected):
    from src.labels.core import onsets

    x = np.full((1, 18), np.nan)
    x[0, np.array(months) - 1] = 1
    out = outcome(x, np.zeros_like(x), 0.9)
    got = landmark(out, 6, 18)
    assert tuple(z[0] for z in got) == expected
    if not got[2][0]:
        assert got[1][0] >= 1 and onsets(np.array([36]), out, got[0])[0] == 200406
    x[:, 6:] = 0
    assert landmark(outcome(x, np.zeros_like(x), 0.9), 6, 18)[2][0] == got[2][0]
