from common import *

fig, axes = canvas(m=2, w=9, h=3.6)
d = data("phase4_counts").query('protocol=="au"')
for j, q in enumerate(["n_test", "events"]):
    a = axes[j]
    title(a, j, ["Test pixels", "Distinct fires"][j])
    bars = a.bar(d.fold, d[q], color=R["R4"], width=0.6)
    a.bar_label(bars, labels=[f"{x:,}" for x in d[q]], padding=3)
    a.set(xlabel="Spatial fold ID", xticks=range(5), ylim=(0, d[q].max() * 1.24))
    grid(a)
save(fig, "S5")
