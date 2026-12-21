from src.eval.recal import *

rows = []
for z in ["R0", "R4"]:
    d = labels(z)
    g, u = pd.factorize(d.event_id)
    w = np.random.default_rng(cfg["seed"]).multinomial(
        len(u), np.ones(len(u)) / len(u), size=cfg["bootstrap"]
    )
    for cutoff in [*cfg["horizons"], 60] if z == "R0" else [60]:
        e = d.recovered.values & (d.tau.values <= cutoff)
        t = np.minimum(d.tau.values, cutoff)
        j = np.arange(1, 13)
        a = np.zeros((len(u), 26))
        np.add.at(
            a,
            g,
            np.c_[t[:, None] >= j, (t[:, None] == j) & e[:, None], e, e & (t <= 12)],
        )
        c = np.vstack([a.sum(0), w @ a])
        p0 = 1 - (1 - c[:, 12:24] / np.maximum(1, c[:, :12])).prod(1)
        p2 = c[:, 25] / c[:, 24]
        diff = (p2 - p0) * 100
        lo, hi = np.quantile(diff[1:], [0.025, 0.975])
        rows.append(
            dict(
                region=z,
                cutoff=cutoff,
                scenario="observed" if cutoff == 60 else "truncated",
                n=len(e),
                censored=(~e).sum(),
                censor_pct=100 * (~e).mean(),
                P0=p0[0],
                P2=p2[0],
                bias_pp=diff[0],
                low=lo,
                high=hi,
            )
        )
pd.DataFrame(rows).to_csv("reports/phase5_p2_censoring.csv", index=False)
