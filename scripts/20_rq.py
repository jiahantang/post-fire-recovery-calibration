import numpy as np, pandas as pd, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.data.p2 import cohort, base, cfg
from src.eval.p2 import km
from src.viz.audit import curves
from pathlib import Path
import sys
from src.data.p2 import month

extended = "--plus8" in sys.argv
suffix = "_plus8" if extended else ""
d = cohort(plus=extended)
if extended:
    long = pd.read_parquet(
        "data/interim/timeseries_sw.parquet", columns=["pixel_id", "year_month", "burn"]
    )
    fires = long[long.burn > 0].join(
        d.set_index("pixel_id").t0, on="pixel_id", how="inner"
    )
    fires["lag"] = (
        (fires.year_month // 100 - fires.t0 // 100) * 12
        + fires.year_month % 100
        - fires.t0 % 100
    )
    lag = (
        fires[fires.lag > 2]
        .groupby("pixel_id")
        .lag.min()
        .reindex(d.pixel_id)
        .to_numpy()
    )
    lab = d[["pixel_id", "event_id", "tau"]].assign(
        recovered=d.event_type == 1,
        reburn=np.isfinite(lag),
        after=(d.event_type == 1) & (lag > d.tau + 6),
        before=d.event_type == 2,
    )
else:
    lab = pd.read_parquet(base / "selection_R0.parquet")
assert lab.pixel_id.equals(d.pixel_id)
e = lab.recovered.values
t = lab.tau.values
rb = lab.reburn.values
allrows = np.ones(len(d), bool)
groups = {
    "P0": allrows,
    "P1": ~rb,
    "P2": e,
    "P1+P2": e & ~rb,
    "drop_before": ~lab.before.values,
    "drop_after": ~lab.after.values,
    "drop_other": ~(rb & ~(lab.after | lab.before).values),
}
idx, events = pd.factorize(d.event_id)
w = np.random.default_rng(cfg["seed"]).multinomial(
    len(events), np.full(len(events), 1 / len(events)), size=cfg["bootstrap"]
)


def boot(use):
    c = np.zeros((len(events), 61, 2))
    np.add.at(c, (idx[use], t[use], e[use].astype(int)), 1)
    n = (w @ c.reshape(len(events), -1)).reshape(len(w), 61, 2)
    risk = n.sum(2)[:, ::-1].cumsum(1)[:, ::-1]
    return 1 - np.cumprod(1 - n[:, :, 1] / np.maximum(risk, 1), 1)


def quant(s, q):
    a = np.flatnonzero(s <= 1 - q)
    return a[0] + 1 if len(a) else np.nan


fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
rows = []
for i, (name, use) in enumerate(groups.items()):
    s = km(t[use], e[use])
    z = boot(use)
    if i == 0:
        ref = s
        refboot = z
    if i < 4:
        ax.step(
            np.arange(61),
            np.r_[0, 1 - s],
            where="post",
            label=f"{name}   n={use.sum():,}",
            ls=["-", "--", "-", ":"][i],
            color=["#00534f", "#df682b", "#4947a1", "#ac3672"][i],
            lw=2,
        )
        lab.loc[use, ["pixel_id", "event_id", "tau", "recovered"]].to_parquet(
            base / f"RQ3_{name}{suffix}.parquet", index=False
        )
    for m in [6, 12, 24, 36]:
        lo, hi = np.percentile(100 * (z[:, m] - refboot[:, m]), [2.5, 97.5])
        rows.append(
            dict(
                group=name,
                N=use.sum(),
                fires=d.event_id[use].nunique(),
                recoveries=e[use].sum(),
                q25=quant(s, 0.25),
                median=np.median(t[use]) if i in [2, 3] else quant(s, 0.5),
                q75=quant(s, 0.75),
                mean=t[use].mean() if i in [2, 3] else np.nan,
                month=m,
                prob=1 - s[m - 1],
                difference_pp=100 * (ref[m - 1] - s[m - 1]),
                low=lo,
                high=hi,
            )
        )
ax.set(
    xlabel="Months since landmark",
    ylabel="Proportion recovered",
    xlim=(0, 60),
    ylim=(0, 1.02),
    title="Recovery under four cohort selection rules",
)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.22)
ax.legend(loc="lower right")
fig.savefig(f"figures/rq3_km_compare{suffix}.png", dpi=160)
pd.DataFrame(rows).to_csv(f"reports/rq3_nonparametric{suffix}.csv", index=False)
if extended:
    print("extended", len(d), rb.sum())
    sys.exit()
a = []
for name, use in [("after", lab.after.values), ("rest", ~lab.after.values)]:
    g = d[use]
    a.append(
        dict(
            group=name,
            N=len(g),
            observed=(use & e).sum(),
            KM50=quant(km(t[use], e[use]), 0.5),
            obs_mean=t[use & e].mean(),
            obs_median=np.median(t[use & e]),
            dNBR=g.dNBR.mean(),
            missing=g.dNBR.isna().sum(),
            elevation=g.elevation.mean(),
            **{f"lc{i}": (g.LC_Type1 == i).mean() for i in range(1, 6)},
        )
    )
pd.DataFrame(a).to_csv("reports/rq3_mechanism.csv", index=False)
bins = {}
for k in ["dNBR", "elevation"]:
    d[k + "_bin"], bins[k] = pd.qcut(d[k], 3, labels=[1, 2, 3], retbins=True)
pd.DataFrame(bins).to_csv("reports/tertiles.csv", index=False)
a = []
for (lc, b, h), g in d.groupby(
    ["LC_Type1", "dNBR_bin", "elevation_bin"], observed=True, dropna=False
):
    ix = g.index.values
    ix1 = ix[~rb[ix]]

    def prob(ix):
        return 1 - km(t[ix], e[ix])[11] if len(ix) else np.nan

    a.append(
        dict(
            igbp=lc,
            dNBR=b,
            elevation=h,
            N=len(ix),
            kept=len(ix1),
            fires=g.event_id.nunique(),
            P0=prob(ix),
            P1=prob(ix1),
            bias_pp=100 * (prob(ix1) - prob(ix)),
        )
    )
pd.DataFrame(a).to_csv("reports/rq3_strata.csv", index=False)
aj = curves(d)[:, 0]
pd.DataFrame(
    {
        "month": np.arange(1, 61),
        "km": 1 - ref,
        "aj": aj[1:],
        "diff_pp": 100 * (1 - ref - aj[1:]),
    }
).to_csv("reports/competing_appendix.csv", index=False)
print(len(d), rb.sum(), lab.before.sum(), lab.after.sum(), len(a))
