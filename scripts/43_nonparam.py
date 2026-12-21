"""Fire-cluster paired KM differences at 6, 12, and 24 months."""

from src.data.p2 import base
from src.eval.p2 import km
import pandas as pd, numpy as np

out = []
for region in ("R4", "R0"):
    d = pd.read_parquet(base / f"selection_{region}.parquet")
    g, ids = pd.factorize(d.event_id)
    w = (
        np.random.default_rng(42)
        .multinomial(len(ids), np.ones(len(ids)) / len(ids), size=1000)
        .astype(float)
    )
    event = d.recovered.to_numpy()
    t = d.tau.to_numpy()
    rb = d.reburn.to_numpy()
    before = d.before.to_numpy()
    after = d.after.to_numpy()
    for label, use in [
        ("P0", t > 0),
        ("P1", ~rb),
        ("P2", event),
        ("P1+P2", event & ~rb),
        ("drop_before", ~before),
        ("drop_after", ~after),
        ("drop_other", ~(rb & ~before & ~after)),
    ]:
        a = np.zeros((len(ids), 61, 2))
        np.add.at(a, (g[use], t[use], event[use].astype(int)), 1)
        c = (w @ a.reshape(len(ids), -1)).reshape(len(w), 61, 2)
        risk = c.sum(2)[:, ::-1].cumsum(1)[:, ::-1]
        z = 1 - (1 - c[:, :, 1] / np.maximum(risk, 1)).cumprod(1)
        p = np.r_[0, 1 - km(t[use], event[use])]
        if label == "P0":
            ref, rep = p, z
        for m in [6, 12, 24]:
            lo, hi = np.quantile(100 * (z[:, m] - rep[:, m]), [0.025, 0.975])
            out.append(
                dict(
                    region=region,
                    policy=label,
                    n=use.sum(),
                    events=d.event_id[use].nunique(),
                    removed_events=d.event_id[~use].nunique(),
                    recoveries=event[use].sum(),
                    median=np.flatnonzero(p >= 0.5)[0] if p.max() >= 0.5 else np.nan,
                    month=m,
                    prob=p[m],
                    delta_pp=100 * (p[m] - ref[m]),
                    low=lo,
                    high=hi,
                )
            )
df = pd.DataFrame(out)
a = pd.read_csv("reports/rq3_nonparametric.csv")
np.testing.assert_allclose(
    df[df.region == "R0"].delta_pp, a[a.month <= 24].difference_pp, atol=1e-10
)
df.to_csv("reports/phase4_au_rq3_nonparam.csv", index=False)
print(df[df.month == 12].round(4).to_string(index=False))
