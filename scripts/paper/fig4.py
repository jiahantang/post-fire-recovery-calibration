from common import *

f, a = canvas(w=8, h=3.5)
d = data("phase4_au_rq3_nonparam")
for i, (z, n) in enumerate(regions.items()):
    q = (
        d[(d.region == z) & (d.month == 12)]
        .set_index("policy")
        .loc[["P1", "drop_after", "drop_before"]]
    )
    a.errorbar(
        q.delta_pp,
        np.arange(3) + (0.11 if i else -0.11),
        xerr=[q.delta_pp - q.low, q.high - q.delta_pp],
        fmt=["o", "s"][i],
        c=R[z],
        capsize=4,
        label=n,
    )
a.set_yticks(
    range(3), ["Any reburn (P1)", "After recovery only", "Before recovery only"]
)
a.set(
    xlabel="Change in 12-month recovery probability vs P0 (percentage points)",
    ylim=(-0.55, 2.55),
)
a.axvline(0, c="0.5", ls="--")
a.legend(loc="upper left")
grid(a, "x")
save(f, 4)
