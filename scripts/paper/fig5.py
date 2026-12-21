from common import *

f, axes = canvas(2, 2, w=9.6, h=8.4, height_ratios=[16, 6], sharey="row")
for i, t in enumerate(["Spatial folds", "Temporal transfer"]):
    d = data(["phase5_spatial", "phase4_temporal"][i])
    d.model = d.model.str.replace("-36", "")
    for j, q in enumerate(["IBS", "C"]):
        a = axes[i, j]
        sub = d[d.metric == q].set_index("model")
        ms = [m for m in sub.index if m != "B7"]
        for y, m in enumerate(ms[::-1]):
            x = sub.loc[m]
            a.errorbar(
                x.delta,
                y,
                xerr=[[x.delta - x.delta_low], [x.delta_high - x.delta]],
                fmt="o",
                color=C[m],
                capsize=3,
                ms=5,
            )
        a.axvline(0, color="0.5", ls="--")
        grid(a, "x")
        a.set_yticks(range(len(ms)), [label(m) for m in ms[::-1]])
        a.set_ylim(-0.65, len(ms) - 0.35)
        if j == 0:
            title(a, i, t)
        a.set_xlabel(
            ["ΔIBS vs B7-36  (lower is better)", "ΔC vs B7-36  (higher is better)"][j]
        )
save(f, 5)
