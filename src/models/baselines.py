import numpy as np, pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sksurv.util import Surv
from src.eval.p2 import T


def transform(x, z):
    # Drop noninformative columns based only on the fit subset.
    imp = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    a = imp.fit_transform(x)
    b = imp.transform(z)
    use = np.ptp(a, axis=0) > 0
    scaler = StandardScaler().fit(a[:, use])
    return scaler.transform(a[:, use]), scaler.transform(b[:, use])


def params(k, t):
    if k in [1, 2]:
        return dict(penalizer=t.suggest_float("penalizer", 0.0001, 10, log=True))
    if k in [3, 4]:
        p = dict(
            n_estimators=t.suggest_int("n_estimators", 40, 120, step=20),
            max_depth=t.suggest_int("max_depth", 3, 12)
            if k == 3
            else t.suggest_int("max_depth", 1, 4),
            min_samples_leaf=t.suggest_int("min_samples_leaf", 10, 90, step=10),
            max_features=t.suggest_categorical("max_features", [0.35, 0.65, 1.0]),
        )
        if k == 4:
            p.update(
                learning_rate=t.suggest_float("learning_rate", 0.02, 0.2, log=True),
                subsample=t.suggest_categorical("subsample", [0.7, 1.0]),
            )
        return p
    if k >= 5:
        p = dict(
            width=t.suggest_categorical("width", [32, 64, 128]),
            layers=t.suggest_int("layers", 1, 3),
            drop=t.suggest_float("drop", 0, 0.45),
            lr=t.suggest_float("lr", 0.0005, 0.02, log=True),
            epochs=t.suggest_int("epochs", 10, 50, step=5),
            wd=t.suggest_float("wd", 1e-6, 0.01, log=True),
        )
        if k == 6:
            p.update(
                alpha=t.suggest_float("alpha", 0.2, 0.95),
                sigma=t.suggest_float("sigma", 0.05, 0.5, log=True),
            )
        return p
    return {}


def fit(k, a, y, b, p, seed):
    t = y.tau.to_numpy()
    e = y.recovered.to_numpy()
    if k == 0:
        from lifelines import KaplanMeierFitter

        v = KaplanMeierFitter().fit(t, e).predict(T).values
        return np.tile(v, (len(b), 1))
    if k in [1, 2]:
        from lifelines import CoxPHFitter

        x = pd.DataFrame(a, columns=[f"x{i}" for i in range(a.shape[1])])
        model = CoxPHFitter(**p).fit(x.assign(time=t, status=e), "time", "status")
        return model.predict_survival_function(
            pd.DataFrame(b, columns=x.columns), times=T
        ).values.T
    if k in [3, 4]:
        from sksurv.ensemble import (
            RandomSurvivalForest,
            GradientBoostingSurvivalAnalysis,
        )

        model = (
            RandomSurvivalForest(n_jobs=2, **p, random_state=seed)
            if k == 3
            else GradientBoostingSurvivalAnalysis(**p, random_state=seed)
        )
        model.fit(a, Surv.from_arrays(e, t))
        curves = model.predict_survival_function(b, return_array=True)
        return np.c_[np.ones(len(b)), curves][
            :, np.searchsorted(model.unique_times_, T, side="right")
        ]
    from src.models.neural import neural

    return neural(k, a, t, e, b, p, seed)
