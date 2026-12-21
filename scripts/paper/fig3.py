from common import *

fig, axes = canvas(m=2, h=4.1, sharey=True)
for i, (z, n) in enumerate(regions.items()):
    a = axes[i]
    d = labels(z)
    for (q, c), mask, ls in zip(
        P.items(),
        [d.tau > 0, ~d.reburn, d.recovered, d.recovered & ~d.reburn],
        ["-", "--", "-.", ":"],
    ):
        x = d[mask]
        a.step(
            np.arange(61),
            np.r_[0, 1 - km(x.tau.values, x.recovered.values)],
            where="post",
            lw=2,
            c=c,
            ls=ls,
            label=q,
        )
    title(a, i, n)
    grid(a)
    a.set(
        xlim=(0, 60),
        ylim=(0, 1.03),
        xticks=range(0, 61, 12),
        xlabel="Months after landmark",
    )
    a.legend(loc="lower right", ncol=2)
axes[0].set_ylabel("Recovery probability (1 − KM)")
save(fig, 3)
