from common import *

f, a = canvas(w=7.4, h=4.7)
d = data("phase5_p2_censoring")
for i, (name, sub, c) in enumerate(
    [
        ("China · administrative truncation", d[d.scenario == "truncated"], "#647786"),
        ("China · observed", d.iloc[5:6], R["R0"]),
        ("Australia · observed", d.iloc[6:], R["R4"]),
    ]
):
    a.errorbar(
        sub.censor_pct,
        sub.bias_pp,
        yerr=[sub.bias_pp - sub.low, sub.high - sub.bias_pp],
        fmt=["o-", "s", "D"][i],
        color=c,
        capsize=4,
        label=name,
    )
    if not i:
        for x in sub.itertuples():
            a.annotate(
                str(x.cutoff) + " mo",
                (x.censor_pct, x.bias_pp),
                xytext=(9, -1),
                textcoords="offset points",
                fontsize=9,
            )
a.set(
    xlim=(0, 49),
    ylim=(0, 50),
    xlabel="Censored pixels (%)",
    ylabel="12-month P2 − P0 (percentage points)",
)
a.legend()
grid(a)
save(f, "_p2_censoring")
