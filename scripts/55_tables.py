from pathlib import Path
import json, re
import pandas as pd, numpy as np

dst = Path("tables/paper")
dst.mkdir(parents=True, exist_ok=True)


def read(s):
    return pd.read_csv("reports/phase" + s + ".csv")


def esc(s):
    return (
        re.sub(r"([&%_$#])", r"\\\1", str(s)).replace("±", r"$\pm$").replace("–", "--")
    )


def table(num, header, rows, caption):
    name = "table" + str(num)
    a = pd.DataFrame(rows, columns=header.split("|"))
    a.to_csv(dst / (name + ".csv"), index=False)
    md = [
        "**Table " + str(num) + ". " + caption + "**",
        "",
        "| " + " | ".join(a.columns) + " |",
        "|" + "---|" * len(a.columns),
    ]
    vals = list(a.itertuples(index=False, name=None))
    md += ["| " + " | ".join(map(str, v)) + " |" for v in vals]
    (dst / (name + ".md")).write_text("\n".join(md) + "\n", encoding="utf8")
    tex = [r"% Requires booktabs and graphicx"]
    for j in range(0, len(vals), 30):
        tex += [
            r"\begin{table*}[htbp]",
            r"\centering\small",
            (
                r"\caption{" + esc(caption) + "}"
                if not j
                else r"\textbf{Table S3 (continued)}\par"
            ),
            r"\resizebox{\linewidth}{!}{%",
            r"\begin{tabular}{@{}ll" + "r" * (len(a.columns) - 2) + "@{}}",
            r"\toprule",
            " & ".join(map(esc, a.columns)) + r" \\",
            r"\midrule",
        ]
        tex += [" & ".join(map(esc, v)) + r" \\" for v in vals[j : j + 30]]
        tex += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    (dst / (name + ".tex")).write_text("\n".join(tex) + "\n", encoding="utf8")


table(
    1,
    "Product|Grid|Cadence|Analysis variables",
    [
        [
            "MODIS MCD64A1.061",
            "500 m",
            "Monthly",
            "Burn date and QA, index fire and reburn",
        ],
        ["MODIS MCD12Q1.061", "500 m", "Annual", "Previous-year IGBP classes 1–5"],
        [
            "MODIS MOD13A1.061",
            "500 m",
            "16 days",
            "NDVI, NIRv and monthly recovery ratio",
        ],
        ["MODIS MOD09A1.061", "500 m", "8 days", "NBR and early dNBR"],
        [
            "ERA5-Land",
            "0.1 degrees",
            "Monthly",
            "Temperature, precipitation, soil water and VPD",
        ],
        ["SRTMGL1 v003", "1 arcsecond", "Static", "Elevation, slope and aspect"],
        ["FAO GAUL 2015", "Level 1", "Static", "Region selection"],
        ["Natural Earth", "1:10 million", "Static", "Map outlines only"],
    ],
    "Data sources and variables. Monthly inputs use the MODIS fire grid.",
)
flow = read("5_flow")
table(
    2,
    "Screen|China excluded|China retained|Australia excluded|Australia retained",
    [
        [s, *q[["excluded", "remaining"]].values.flatten()]
        for s, q in flow.groupby("step", sort=False)
    ],
    "Sequential eligibility screens, in pixels. Early events are through month 6.",
)


def name(m):
    return m + "-36" if m in ["B6", "B7"] else m


metrics = ["IBS", "C", "AUC12", "ICI12"]
names = dict(
    B0="Kaplan-Meier",
    B1="Ratio Cox",
    B2="Cox PH",
    B3="Survival forest",
    B4="Gradient boosting",
    B5="DeepSurv",
    B6="DeepHit",
    B7="Logistic-Hazard",
    DDH="Dynamic-DeepHit",
    A1="Sequence only",
    A2="Transformer + static",
    A3="With engineered features",
    A4="No weather",
    A5="Pre-fire only",
    A6="GRU",
    A7="TCN",
    A8="PMF head",
)
sp = read("5_spatial")


def main(ms):
    for m in ms:
        q = sp[sp.model == m].set_index("metric")
        yield [
            name(m),
            names[m],
            *[f"{q.loc[j, 'mean']:.4f} ± {q.loc[j, 'sd']:.4f}" for j in metrics],
        ]


for num, ms, cap in [
    (
        3,
        names,
        "Southwest China spatial validation. Mean ± SD across five folds. A1 and A3–A8 are exploratory.",
    ),
    (
        "S1",
        [m for m in names if m.startswith("A")],
        "Exploratory ablations. A2 is the prespecified model.",
    ),
]:
    table(num, "ID|Model|IBS|C|AUC12|ICI12", list(main(ms)), cap)
t = read("4_temporal").pivot(index="model", columns="metric", values="estimate")
a = read("5_recal_summary").query('region=="R4" and pct==5')
rows = []
for m in ["B4", "B6", "B7", "DDH", "A2", "A6", "A8"]:
    for s in ["Time", "zero", "cox", "local"]:
        v = (
            t.loc[name(m)]
            if s == "Time"
            else a[(a.model == m) & (a.method == s)].iloc[0]
        )
        rows.append(
            [name(m), s, *[f"{v[q]:.4f}" for q in metrics], f"{v.bias12_pp:+.2f}"]
        )
table(
    4,
    "Model|Setting|IBS|C|AUC12|ICI12|Bias12 (pp)",
    rows,
    "China time transfer and Australian medians over 20 matched 5% fire splits. Local uses existing out-of-fold predictions.",
)
q = read("4_au_rq3_nonparam")
table(
    5,
    "Region|Policy|Pixels|Fires|Median (mo)|Month|Recovery|Change (pp)|95% CI (pp)",
    [
        [
            x.region,
            x.policy,
            x.n,
            x.events,
            int(x.median),
            x.month,
            f"{x.prob:.4f}",
            f"{x.delta_pp:+.2f}",
            f"[{x.low:.2f}, {x.high:.2f}]",
        ]
        for x in q.itertuples()
        if x.policy.startswith("P")
    ],
    "Recovery under future-conditioned selection. R0 is China and R4 is Australia.",
)
table(
    "S2",
    "Landmark|Pixels|Fires|Model|IBS|C|IBS gain|C gain",
    [
        [
            x.L,
            x.N,
            x.events,
            x.model,
            *[f"{v:.4f}" for v in [x.IBS, x.C, x.gain_IBS, x.gain_C]],
        ]
        for x in read("3_landmark").sort_values("L").itertuples()
    ],
    "Exploratory landmark analysis from Phase 3. Historical B7 used a 60-month head. Gains are relative to B1.",
)
search = {
    "lr": "0.0005–0.02 log",
    "wd": "0.000001–0.01 log",
    "alpha": "0.2–0.95",
    "sigma": "0.05–0.5",
    "beta": "0.01–0.5 log",
    "width": "32, 64, 128",
    "layers": "1, 2, 3",
    "drop": "0–0.45",
    "epochs": "10–50 step 5",
    "penalizer": "0.0001–10 log",
    "n_estimators": "40–120 step 20",
    "min_samples_leaf": "10–90 step 10",
    "max_features": "0.35, 0.65, 1",
    "learning_rate": "0.02–0.2 log",
    "subsample": "0.7, 1",
    "best_epoch": "1–50, patience 15",
}
rows = []
allrows = []
for m in names:
    if m == "B0":
        continue

    def info(k):
        key = (
            f"p4_fix_{m}_P0_{k}"
            if m in ["B6", "B7"]
            else f"p2_{m}_P0_{k}"
            if m[0] == "B"
            else f"p3_{m}_L6_P0_{k}"
        )
        return json.loads(Path("runs", key, "meta.json").read_text())

    for k in range(5):
        h = info(k)
        p = h["params"].copy()
        if not m.startswith("B"):
            p["best_epoch"] = h["epoch"]
        for q, x in p.items():
            limits = search.get(q, "3–12" if m == "B3" else "1–4")
            if q == "sigma" and m == "B6":
                limits += " log"
            allrows.append([name(m), q, limits, k, x])
    for q in p:
        sub = [v for v in allrows if v[0] == name(m) and v[1] == q]
        rows.append([name(m), q, sub[0][2], *[f"{v[-1]:.5g}" for v in sub]])
table(
    "S3",
    "Model|Parameter|Search|Fold 0|Fold 1|Fold 2|Fold 3|Fold 4",
    rows,
    "Spatial hyperparameters in China. Optuna TPE, 30 trials per inner split. B0 has no tuned parameters.",
)
pd.DataFrame(allrows, columns=["model", "parameter", "search", "fold", "value"]).to_csv(
    "reports/phase5_params.csv", index=False
)
extra = []
for x in read("4_runs").itertuples():
    h = json.loads(Path("runs", x.run_id, "meta.json").read_text())
    extra.append(
        dict(
            run_id=x.run_id,
            epoch=h["epoch"],
            source_fold=h.get("source_fold"),
            **h["params"],
        )
    )
pd.DataFrame(extra).to_csv("reports/phase5_transfer_params.csv", index=False)
