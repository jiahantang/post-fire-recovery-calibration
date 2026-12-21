from common import *

f, axes = canvas(2, 7, w=14, h=5.5, sharex=True, sharey="row")
d = data("phase5_recal_summary").query('region=="R4"')
for j, m in enumerate(models):
    v = d[d.model == m]
    for i, q in enumerate(["ICI12", "bias12_pp"]):
        a = axes[i, j]
        if i == 0:
            a.set_title(label(m), color=C[m])
        a.set_xscale("log")
        a.set_xlim(0.8, 25)
        a.set_xticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
        a.xaxis.set_minor_locator(plt.NullLocator())
        grid(a)
        if i:
            ref(a)
        for method, ls, col in [
            ("zero", "--", "#444c56"),
            ("local", ":", "#444c56"),
            ("cox", "-", C[m]),
        ]:
            x = v[v.method == method].sort_values("pct")
            a.plot(
                x.pct,
                x[q],
                ls=ls,
                c=col,
                lw=1.7,
                marker="o" if method == "cox" else None,
                ms=4,
            )
            if method == "cox":
                a.fill_between(
                    x.pct, x[q + "_low"], x[q + "_high"], color=col, alpha=0.2
                )
axes[0, 0].set_ylabel("12-month ICI")
axes[1, 0].set_ylabel("12-month bias (pp)")
f.supxlabel(
    "Australian fires used for calibration (%)    ·    Solid with band: Cox median and 2.5–97.5 percentiles    /    Dashed: zero-shot    /    Dotted: local out-of-fold",
    fontsize=10,
)
save(f, 7)
