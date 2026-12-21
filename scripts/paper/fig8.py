from common import *

f, axes = canvas(m=2, w=9, h=4.3)
v = data("phase4_au_rq3_models")
for i, q in enumerate(["bias12_pp", "C"]):
    a = axes[i]
    for z, ls in zip(regions, ["-", "--"]):
        for m, mk in zip(["B4", "A2"], ["s", "o"]):
            x = v[(v.region == z) & (v.model == m)].sort_values("policy")
            a.plot(
                range(3),
                x[q],
                color=C[m],
                ls=ls,
                marker=mk,
                label=m + " · " + z,
                lw=1.8,
            )
    a.set(xticks=range(3), xlabel="Training policy", xlim=(-0.13, 2.13))
    a.set_xticklabels(["P0", "P1", "P2"])
    grid(a)
    title(a, i, ["12-month bias (percentage points)", "Antolini C-index"][i])
ref(axes[0])
axes[0].legend(ncol=2, loc="upper left", fontsize=8)
f.supxlabel(
    "R0 = Southwest China     /     R4 = Southeast Australia     ·     Complete P0 test folds",
    fontsize=9,
)
save(f, 8)
