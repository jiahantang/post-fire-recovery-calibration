"""Use the same Cox partial likelihood with sums grouped by integer month."""

import numpy as np
from sksurv.ensemble import GradientBoostingSurvivalAnalysis
from sksurv.ensemble.survival_loss import CoxPH
from sksurv.util import Surv


class Monthly(CoxPH):
    def parts(self, y, raw):
        t = y["time"].astype(int)
        assert (t == y["time"]).all()
        f = raw.ravel()
        h = np.exp(f)
        risk = np.bincount(t, h)[::-1].cumsum()[::-1]
        return t, f, h, risk

    def __call__(self, y_true, raw_prediction, sample_weight=None):
        t, f, h, r = self.parts(y_true, raw_prediction)
        return (np.log(r[t]) - f)[y_true["event"]].sum()

    def gradient(self, y_true, raw_prediction, sample_weight=None, **kwargs):
        t, f, h, r = self.parts(y_true, raw_prediction)
        e = y_true["event"]
        g = e.astype(float) - h * np.cumsum(np.bincount(t, e) / r)[t]
        return g if sample_weight is None else g * sample_weight


class MonthlyBoost(GradientBoostingSurvivalAnalysis):
    def _get_loss(self, sample_weight):
        return Monthly()


def boost(a, y, b, p, seed):
    m = MonthlyBoost(**p, random_state=seed).fit(
        a, Surv.from_arrays(y.recovered.values, y.tau.values)
    )
    s = m.predict_survival_function(b, return_array=True)
    return np.c_[np.ones(len(b)), s][
        :, np.searchsorted(m.unique_times_, np.arange(1, 37), side="right")
    ]
