from src.eval.recal import *
from src.eval.inference import evaluate, calibration

r = Path("runs")
d = labels("R0")
d["fold"] = pd.read_csv(base / "folds_R0.csv").fold
metrics = ["IBS", "C", "AUC12", "ICI12"]
rows = []
curves = []
reps = {}
for m in [f"B{i}" for i in range(8)] + ["DDH"] + [f"A{i}" for i in range(1, 9)]:
    if m in ("B6", "B7"):
        v = []
        w = []
        pred = []
        for k in range(5):
            te = d[d.fold == k]
            a = pd.read_parquet(r / f"p4_fix_{m}_P0_{k}/oof_surv.parquet").loc[
                te.pixel_id
            ]
            pred.append(a)
            b, _, c = evaluate(d[d.fold != k], te, a.values, True)
            v.append(b)
            w.append(pd.DataFrame(c))
        scores = pd.DataFrame(v)
        s = pd.concat(pred)
        reps[m] = sum(w) / 5
    else:
        folder = r / (f"p2_{m}_P0" if m.startswith("B") else f"p3_{m}_L6_P0")
        scores = pd.read_csv(folder / "scores.csv", dtype={"fold": str}).query(
            'fold!="time"'
        )
        s = pd.read_parquet(folder / "oof_surv.parquet")
        reps[m] = pd.read_parquet(folder / "bootstrap.parquet")
    assert len(scores) == 5
    for q in metrics:
        rows.append(dict(model=m, metric=q, mean=scores[q].mean(), sd=scores[q].std()))
    for j, n, x, y in calibration(
        d.tau.values, d.recovered.values, s.loc[d.pixel_id].values, 12
    )[0]:
        curves.append(dict(model=m, bin=j, n=n, pred=x, observed=y))
df = pd.DataFrame(rows)
for i, a in df.iterrows():
    m, q = a.model, a.metric
    b = reps[m][q]
    df.loc[i, ["low", "high"]] = np.quantile(b, [0.025, 0.975])
    df.loc[i, "delta"] = (
        a["mean"] - df[(df.model == "B7") & (df.metric == q)]["mean"].iloc[0]
    )
    df.loc[i, ["delta_low", "delta_high"]] = np.quantile(
        b - reps["B7"][q], [0.025, 0.975]
    )
df.to_csv("reports/phase5_spatial.csv", index=False)
pd.DataFrame(curves).to_csv("reports/phase5_spatial_curves.csv", index=False)
