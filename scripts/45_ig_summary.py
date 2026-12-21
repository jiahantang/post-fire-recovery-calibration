from src.models.ig import MONTHS, CHANNELS
from src.data.p3 import dataset, base
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd, numpy as np
from scipy.stats import spearmanr
from collections import defaultdict

lab, f, _ = dataset(6)
d = pd.read_parquet(base / "cohort_sw_L6_theta0.90.parquet")
veg = d.LC_Type1.astype(int).astype(str)
severity = (
    pd.qcut(f.dNBR, 3, labels=["Low", "Middle", "High"])
    .cat.add_categories(["Missing"])
    .fillna("Missing")
    .reset_index(drop=True)
)
models = ["A2", "A6", "DDH"]
colors = ["#06776c", "#b94d23", "#605799"]
months = []
channels = []
checks = []
groups = []


def agg(a, z):
    observed = np.abs(a)
    time = observed.sum(2)
    ch = np.c_[
        observed[:, :, :8].sum(1), observed[:, :, 11:].sum((1, 2)), np.abs(z).sum(1)
    ]
    return time, ch


def rho(a, b):
    return spearmanr(a.ravel(), b.ravel()).statistic


for m in models:
    tmp = defaultdict(list)
    replay = []
    fp = []
    att = []
    for k in range(5):
        folder = Path(f"runs/p4_ig_{m}_P0_{k}")
        ids = lab.index[lab.fold == k]
        items = []
        for seed in range(42, 47):
            with np.load(folder / f"{seed}.npz") as a:
                assert np.array_equal(
                    a["pixel_id"], lab.pixel_id.iloc[ids].values.astype(str)
                )
                items.append({q: a[q] for q in a.files if q != "pixel_id"})
                replay.append(a["max_diff"].item())
                fp.append(a["fp32_mae"].item())
        for name in ["fit", "random"]:
            seq, static, err = [
                np.mean([a[name + "_" + q] for a in items], 0)
                for q in ["seq", "static", "err"]
            ]
            t, c = agg(seq, static)
            tmp[name + "_time"].append(t)
            tmp[name + "_ch"].append(c)
            tmp[name + "_err"].append(abs(err))
        if m == "A2":
            att.append(np.mean([a["attention"] for a in items], 0))
        tmp["idx"].append(ids)
    order = np.argsort(np.concatenate(tmp["idx"]))
    vals = {k: np.concatenate(v)[order] for k, v in tmp.items()}
    t, c = vals["fit_time"], vals["fit_ch"]
    u, b = vals["random_time"], vals["random_ch"]
    err = vals["fit_err"]
    checks.append(
        dict(
            model=m,
            n=len(t),
            max_replay_diff=max(replay),
            fp32_mae=np.mean(fp),
            median_abs_error=np.median(err),
            p95_abs_error=np.quantile(err, 0.95),
            random_p95_abs_error=np.quantile(vals["random_err"], 0.95),
            rho_month=rho(t.mean(0), u.mean(0)),
            rho_channel=rho(c.mean(0), b.mean(0)),
            rho_pixel_month=rho(t, u),
            rho_pixel_channel=rho(c, b),
            post_share=t[:, 36:].sum() / t.sum(),
        )
    )
    for i, j in enumerate(MONTHS):
        months.append(
            dict(model=m, month=j, mean_abs=t[:, i].mean(), random=u[:, i].mean())
        )
    for i, j in enumerate(CHANNELS):
        channels.append(
            dict(model=m, channel=j, mean_abs=c[:, i].mean(), random=b[:, i].mean())
        )
    for typ, series in [("IGBP", veg), ("dNBR", severity)]:
        for g in series.unique():
            q = t[np.asarray(series == g)]
            for j, v in zip(MONTHS, q.mean(0)):
                groups.append(
                    dict(model=m, group=typ, level=g, n=len(q), month=j, mean_abs=v)
                )
    if m == "A2":
        attention = np.concatenate(att).mean(0)

for name, rows in [
    ("month", months),
    ("channel", channels),
    ("check", checks),
    ("group", groups),
]:
    pd.DataFrame(rows).to_csv(f"reports/phase4_ig_{name}.csv", index=False)
print(pd.DataFrame(checks).to_string(index=False))


def line(ax, y, color, label):
    for a in [slice(0, 36), slice(36, 42)]:
        ax.plot(
            MONTHS[a],
            y[a],
            color=color,
            lw=1.7,
            label=label if a.start == 0 else None,
            marker="." if a.start else None,
        )
    ax.set_xticks([-36, -30, -24, -18, -12, -6, 0, 6])


def decorate(ax):
    ax.axvline(0, ls="--", lw=0.9, color=".45")
    ax.grid(axis="y", alpha=0.18)
    ax.set_ylim(bottom=0)


def save(fig, name):
    fig.savefig("figures/" + name + ".png", dpi=170)
    plt.close(fig)


fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
for m, color in zip(models, colors):
    line(ax, np.array([i["mean_abs"] for i in months if i["model"] == m]), color, m)
decorate(ax)
ax.legend(frameon=False)
ax.set(
    xlabel="Month relative to fire (0 excluded)",
    ylabel="Mean sum of |IG|",
    title="Recovery at 12 months · held-out R0 pixels",
)
save(fig, "ig_by_month")
fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
line(ax, attention, colors[0], "A2")
decorate(ax)
ax.set(
    xlabel="Month relative to fire (0 excluded)",
    ylabel="Mean attention weight",
    title="Supplement · final-layer CLS attention, averaged across heads",
)
pd.DataFrame(dict(month=MONTHS, weight=attention)).to_csv(
    "reports/phase4_attention.csv", index=False
)
save(fig, "attention_A2")
fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
for i, (m, color) in enumerate(zip(models, colors)):
    ax.barh(
        np.arange(10) + 0.25 * (i - 1),
        [a["mean_abs"] for a in channels if a["model"] == m],
        0.24,
        color=color,
        label=m,
    )
ax.set_yticks(range(10), CHANNELS)
ax.invert_yaxis()
ax.legend(frameon=False)
ax.set(xlabel="Mean sum of |IG|", title="Channel attribution · held-out R0 pixels")
save(fig, "ig_by_channel")
g = pd.DataFrame(groups)
rows = list(
    g[["group", "level", "n"]].drop_duplicates().itertuples(index=False, name=None)
)
fig, axes = plt.subplots(
    (len(rows) + 1) // 2,
    2,
    figsize=(11, 2.5 * ((len(rows) + 1) // 2)),
    layout="constrained",
    squeeze=False,
)
for ax, (typ, key, n) in zip(axes.flat, rows):
    for m, col in zip(models, colors):
        part = g[(g.group == typ) & (g.level == key) & (g.model == m)]
        line(ax, part.mean_abs.values, col, m)
    decorate(ax)
    ax.set_title(f"{typ} {key}  ·  n={n:,}")
for ax in list(axes.flat)[len(rows) :]:
    ax.set_visible(False)
axes.flat[0].legend(frameon=False, ncol=3, fontsize=8)
fig.supxlabel("Month relative to fire (0 excluded)")
fig.supylabel("Mean sum of |IG| · panel-specific scale")
save(fig, "ig_by_group")
