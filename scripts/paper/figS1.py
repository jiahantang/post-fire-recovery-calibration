from common import *

f, axes = canvas(m=2, w=9, h=3.7)
d = data("phase3_main")
for i, q in enumerate(["IBS", "C"]):
    a = axes[i]
    x = d[d.model.str.startswith("A") & (d.metric == q)]
    a.bar(
        x.model,
        x["mean"],
        color=[C[m] for m in x.model],
        yerr=x.sd,
        capsize=2,
        width=0.7,
    )
    title(a, i, ["IBS", "Antolini C-index"][i])
    grid(a)
f.supxlabel(
    "Exploratory ablations · mean ± standard deviation across five folds", fontsize=9
)
save(f, "S1")
