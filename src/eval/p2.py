import numpy as np
from sksurv.nonparametric import CensoringDistributionEstimator
from sksurv.util import Surv

T = np.arange(1, 37)


def km(t, e, h=60):
    count = np.bincount(t, minlength=h + 1)
    risk = count[::-1].cumsum()[::-1]
    ev = np.bincount(t, weights=e, minlength=len(count))
    return np.cumprod(1 - ev[1 : h + 1] / np.maximum(risk[1 : h + 1], 1))


def ipcw(train, t, e):
    # No evaluation beyond 36. Only observed failures by 36 require case weights.
    g = CensoringDistributionEstimator().fit(
        Surv.from_arrays(train.recovered.values, train.tau.values)
    )
    u = g.predict_proba(T)
    assert (u > 0).all()
    case = (t[:, None] <= T) & e[:, None]
    control = t[:, None] > T
    return case / u[np.minimum(t, 36) - 1, None], control / u


def loss(s, w):
    a, b = w
    return a * s * s + b * (1 - s) ** 2


def ibs(s, w):
    return np.trapezoid(loss(s, w).mean(0)) / 35


def antolini(t, e, s):
    num = den = 0
    for m in T:
        a = s[(t == m) & e, m - 1]
        b = np.sort(s[t > m, m - 1])
        num += (
            len(a) * len(b)
            - 0.5
            * (np.searchsorted(b, a, "left") + np.searchsorted(b, a, "right")).sum()
        )
        den += len(a) * len(b)
    return num / den


def auc(s, w, j):
    a, b = (x[:, j] for x in w)
    order = np.argsort(s[:, j])
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(s[order, j]) > 1e-8)]
    x, y = (np.add.reduceat(z[order], starts) for z in (a, b))
    return y.dot(x.cumsum() - 0.5 * x) / (x.sum() * y.sum())
