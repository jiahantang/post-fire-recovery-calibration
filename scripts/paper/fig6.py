from common import *

f, axes = canvas(m=3, w=11.2, h=4.1, sharey=True)
d = data("phase5_curves")
for i, t in enumerate(
    ["China · spatial OOF", "Australia · zero-shot", "Australia · 5% Cox"]
):
    a = axes[i]
    title(a, i, t)
    a.plot([0, 1], [0, 1], "--", c=".6", lw=0.9)
    for m, mk in zip(["B7", "A2", "DDH", "A8"], "os^D"):
        if i == 0:
            v = data("phase5_spatial_curves").query("model==@m")
        else:
            method = ["", "zero", "cox"][i]
            v = (
                d.query("model==@m and method==@method")
                .groupby("bin")[["pred", "observed"]]
                .median()
            )
        a.plot(v.pred, v.observed, marker=mk, ms=3.5, c=C[m], lw=1.3, label=label(m))
    a.set(
        xlim=(-0.02, 1.02),
        ylim=(-0.02, 1.02),
        aspect="equal",
        xlabel="Predicted probability",
    )
    grid(a, "both")
axes[0].set_ylabel("Observed recovery by 12 months (1 − KM)")
axes[0].legend(loc="lower right")
save(f, 6)
