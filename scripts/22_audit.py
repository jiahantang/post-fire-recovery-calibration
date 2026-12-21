from src.data.p2 import cfg, base, Path
import pandas as pd, numpy as np, csv, json, hashlib, subprocess, datetime as dt
from src.eval.p2 import km
from src.eval.inference import calibration

r = Path("runs")
p = Path("reports")
raw = pd.read_csv(p / "baseline_folds.csv", dtype={"fold": str})
lab = pd.read_parquet(base / "selection_R0.parquet")
fold = pd.read_csv(base / "folds_R0.csv")
meta = []
for row in raw.itertuples():
    key = "p2_" + row.model + "_" + row.fold
    md = json.loads((r / key / "meta.json").read_text())
    assert md["status"] == "ok"
    assert (
        md["config_sha256"]
        == hashlib.sha256(Path("configs/phase2.yaml").read_bytes()).hexdigest()
    )
    if not key.startswith("p2_B0"):
        trials = pd.read_csv(r / key / "trials.csv")
        assert (
            len(trials) == cfg["trials"]
            and (trials.state == "COMPLETE").all()
            and abs(trials.value.min() - md["valid_ibs"]) < 1e-10
        )
    train = (
        fold.temporal == "train" if row.fold == "time" else fold.fold != int(row.fold)
    )
    test = ~train
    if "_P1" in key:
        train = train & ~lab.reburn
    if "_P2" in key:
        train = train & lab.recovered
    pred = pd.read_parquet(r / key / "oof_surv.parquet")
    assert np.array_equal(pred.index, lab.pixel_id[test])
    assert md["n_train"] == train.sum() and md["n_test"] == test.sum()
    assert pred.shape[1] == 36 and np.all(np.diff(pred.values, axis=1) <= 1e-6)
    if len(md["seeds"]) > 1:
        assert md["seeds"] == cfg["seeds"]
        z = [
            pd.read_parquet(r / (key + f"_seed{s}") / "oof_surv.parquet")
            for s in md["seeds"]
        ]
        assert all(a.index.equals(pred.index) for a in z)
        np.testing.assert_allclose(
            pred.values, np.mean([a.values for a in z], 0), atol=1e-6
        )
    meta.append(md)
assert len(meta) == 68
print(
    "verified",
    len(meta),
    "tuned",
    sum(bool(m["params"]) for m in meta),
    "trials",
    sum(bool(m["params"]) for m in meta) * cfg["trials"],
)
pooled = []
for model in sorted(raw.model.unique()):
    s = pd.read_parquet(r / ("p2_" + model) / "oof_surv.parquet")
    assert s.shape == (len(lab), 36) and s.index.equals(pd.Index(lab.pixel_id))
    obs = km(lab.tau.values, lab.recovered.values)

    def med(v):
        hit = np.flatnonzero(v <= 0.5)
        return hit[0] + 1 if len(hit) else np.nan

    pooled.append(
        dict(
            model=model,
            bias12=obs[11] - s.values[:, 11].mean(),
            median=med(s.values.mean(0)),
            median_bias=med(s.values.mean(0)) - med(obs),
        )
    )
pd.DataFrame(pooled).to_csv(p / "pooled_predictions.csv", index=False)
print(
    "Temporal crossing events",
    len(
        set(fold.loc[fold.temporal == "train", "event_id"])
        & set(fold.loc[fold.temporal == "test", "event_id"])
    ),
)
timing = (
    raw.assign(protocol=np.where(raw.fold == "time", "temporal", "spatial"))
    .groupby(["model", "protocol"])[["seconds", "fit_seconds"]]
    .sum()
)
timing.to_csv(p / "training_seconds.csv")
pd.DataFrame(meta).to_csv(p / "run_index.csv", index=False)
registry = r / "registry.csv"
known = set(pd.read_csv(registry).run_id)
with registry.open("a", newline="", encoding="utf8") as f:
    w = csv.writer(f)
    for md in meta:
        key = md["run_id"]
        if key in known:
            continue
        row = raw[("p2_" + raw.model + "_" + raw.fold) == key].iloc[0]
        w.writerow(
            [
                key,
                md["time"],
                md["git_commit"],
                md["config_sha256"],
                "|".join(map(str, md["seeds"])),
                md["data_version"],
                json.dumps(
                    {j: row[j] for j in ["C", "IBS", "AUC12", "ICI12", "seconds"]}
                ),
                md["status"],
            ]
        )
    for log, rev, title in [
        ("p2prepare", "e0d7f3d", "R0 features and folds"),
        ("rq2", "fac1803", "1000 paired fire bootstrap"),
        ("external_full", "1a6e572", "R4 uncapped weather sensitivity"),
        ("external", "2096105", "R4 event cap"),
        ("rq8", "b0c90c6", "expanded forest sensitivity"),
        ("tests2b", "0994b7e", "28 tests"),
    ]:
        key = "p2_" + log
        if key in known:
            continue
        path = Path(f"logs/{log}.log")
        w.writerow(
            [
                key,
                dt.datetime.fromtimestamp(
                    path.stat().st_mtime, dt.timezone.utc
                ).isoformat(),
                subprocess.check_output(["git", "rev-parse", rev], text=True).strip(),
                meta[0]["config_sha256"],
                cfg["seed"],
                meta[0]["data_version"],
                json.dumps(
                    {
                        "title": title,
                        "log": str(path),
                        "summary": path.read_text().splitlines()[-1],
                    }
                ),
                "ok",
            ]
        )
