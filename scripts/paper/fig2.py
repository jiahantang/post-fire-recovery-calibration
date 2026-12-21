from common import *

fig, (a, b) = canvas(2, 1, w=11, h=6.4, height_ratios=[1, 2])
for ax in (a, b):
    ax.axis("off")
a.set(xlim=(0, 100), ylim=(0, 10))
title(a, 0, "Landmark design   /   schematic, not to scale")
a.annotate("", (99, 4), (2, 4), arrowprops=dict(arrowstyle="->", color="#354858"))
for x, y, c, t in [
    (2, 30, "#bcdbe8", "36 pre-fire months"),
    (32, 50, "#85c9b5", "6 post-fire months"),
    (52, 96, "#e5e9ea", "Follow-up · months 1–36"),
]:
    a.barh(6.5, y - x, left=x, height=2.2, color=c)
    a.text((x + y) / 2, 6.5, t, ha="center", va="center")
for x, t, c in [
    (31, "Fire $t_0$\nexcluded", P["P1"]),
    (51, "Landmark\n$t_0+6$", P["P0"]),
    (74, "Third qualifying month\nrecovery confirmed", P["P2"]),
    (94, "Censoring\nif unresolved", P["P0"]),
]:
    a.plot([x, x], [3.3, 5.1], c=c)
    a.text(x, 2.7, t, color=c, va="top", ha="center")
a.scatter([68, 71, 74], [4] * 3, s=46, color=P["P2"], zorder=4)
b.set(xlim=(0, 100), ylim=(-0.2, 5.25))
title(b, 1, "Four illustrative trajectories   /   inclusion by analysis rule")
for x, t in [
    (1, "History after landmark"),
    (31, "Monthly recovery ratio"),
    (75, "P0"),
    (84, "P1"),
    (93, "P2"),
]:
    b.text(x, 4.72, t, ha="left" if x < 70 else "center", weight="bold")
for i, (s, y, r, keep) in enumerate(
    [
        (
            "Recovery, no reburn",
            [0.52, 0.73, 0.84, 0.93, 0.97, 0.99, 0.96, 0.94, 0.97],
            None,
            [1, 1, 1],
        ),
        (
            "Recovery, later reburn",
            [0.74, 0.92, 0.96, 0.99, 0.97, 0.94, 0.42, 0.54, 0.61],
            6,
            [1, 0, 1],
        ),
        (
            "Reburn before recovery",
            [0.5, 0.61, 0.78, 0.86, 0.58, 0.36, 0.53, 0.62, 0.71],
            4,
            [1, 0, 0],
        ),
        (
            "Censored, no recovery",
            [0.4, 0.73, 0.72, 0.67, 0.83, 0.93, 0.82, 0.84, 0.88],
            None,
            [1, 1, 0],
        ),
    ]
):
    j = 3.9 - i
    b.text(1, j, s, va="center")
    x = np.linspace(31, 66, 9)
    v = j + (np.array(y) - 0.75) * 1.05
    b.hlines(j + 0.15 * 1.05, 31, 66, color="#9aa8b2", ls=":", lw=1)
    b.plot(x, v, "o-", ms=3, color="#516370")
    if i < 2:
        k = [5, 3][i]
        b.scatter(x[k - 2 : k + 1], v[k - 2 : k + 1], s=26, c=P["P2"], zorder=3)
    if r is not None:
        b.scatter(x[r], v[r], marker="X", color=P["P1"], s=62, zorder=4)
    if i == 3:
        b.scatter(x[-1], v[-1], marker="|", color="black", s=108)
    for x, k in zip([75, 84, 93], keep):
        b.text(
            x,
            j,
            "Keep" if k else "Drop",
            ha="center",
            va="center",
            color="#006c58" if k else "#ae4314",
            weight="bold",
        )
b.text(
    1,
    0.1,
    "Dotted line: R = 0.90      Blue: three qualifying observations      Orange cross: reburn      Vertical tick: censoring",
    fontsize=9,
)
save(fig, 2)
