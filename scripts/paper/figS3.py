from common import *

fig, axes = canvas(1, 3, w=12.4, h=4.2)
mo, ch, ck = [data("phase4_ig_" + k) for k in ["month", "channel", "check"]]
for j, t in enumerate(
    ["Month · mean |IG|", "Channel · mean |IG|", "Weight shuffling · Spearman ρ"]
):
    title(axes[j], j, t)
for i, m in enumerate(["A2", "A6", "DDH"]):
    d = mo[mo.model == m]
    for pos in [d.month < 0, d.month > 0]:
        axes[0].plot(
            d.month[pos], d.mean_abs[pos], color=C[m], label=m if pos.iloc[0] else None
        )
    q = ch[ch.model == m]
    axes[1].barh(np.arange(10) + 0.25 * (i - 1), q.mean_abs, 0.24, color=C[m])
    s = ck[ck.model == m].iloc[0]
    axes[2].bar(
        np.arange(2) + 0.24 * (i - 1), [s.rho_month, s.rho_channel], 0.23, color=C[m]
    )
axes[0].legend()
axes[0].set_xlabel("Month relative to fire")
axes[0].set_xticks([-36, -24, -12, 0, 6])
axes[1].set_yticks(range(10), q.channel)
axes[1].invert_yaxis()
axes[2].set_xticks([0, 1], ["Months", "Channels"])
axes[2].set_ylim(0, 1.05)
fig.supxlabel(
    "High correlations after weight shuffling limit interpretation of the attribution rankings.",
    fontsize=10,
)
save(fig, "S3")
