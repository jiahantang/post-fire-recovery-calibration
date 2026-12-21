from common import *

fig, axes = canvas(m=2, h=4)
d = data("phase3_landmark")
for j, q in enumerate(["IBS", "C"]):
    a = axes[j]
    title(a, j, ["IBS", "Antolini C-index"][j])
    for m, mk in zip(["B1", "B7", "A2", "DDH"], "os^D"):
        x = d[d.model == m].sort_values("L")
        a.plot(x.L, x[q], marker=mk, c=C[m], label=m if m != "B7" else "B7 (60 mo)")
    a.set(xticks=[3, 6, 12], xlabel="Landmark (months after fire)")
    grid(a)
axes[0].legend(ncol=2, fontsize=8)
fig.supxlabel(
    "Exploratory · Phase 3 training heads and landmark-specific cohorts", fontsize=9
)
save(fig, "S2")
