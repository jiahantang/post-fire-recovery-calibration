import importlib, json, hashlib, csv, datetime, subprocess
from pathlib import Path
import numpy as np, pandas as pd
from src.data.p3 import base

F = importlib.import_module("41_train")
ev = importlib.import_module("44_eval")
r = Path("runs")
rep = Path("reports")
sha = hashlib.sha256(Path("configs/phase4.yaml").read_bytes()).hexdigest()
digest = {
    area: hashlib.sha256((base / f"folds_{area}.csv").read_bytes()).hexdigest()
    for area in ["R0", "R4"]
}
checks = pd.read_csv(rep / "phase4_ig_check.csv").set_index("model")
records = []
sizes = []
scores = []
for mode, models, K in [
    ("fix", ["B6", "B7"], 5),
    ("time", F.cfg["panel"], 1),
    ("zero", F.cfg["panel"], 1),
    ("au", F.cfg["panel"], 5),
    ("weather", F.cfg["panel"], 5),
    ("ig", ["A2", "A6", "DDH"], 5),
]:
    for k in range(K):
        lab, _, _, train, test, _, _ = F.parts("fix" if mode == "ig" else mode, k, "P0")
        tr = lab.iloc[train]
        te = lab.iloc[test]
        sizes.append(
            dict(
                protocol=mode,
                fold=k,
                n_train=len(tr),
                n_test=len(te),
                events=te.event_id.nunique(),
                recovered=te.recovered.sum(),
                censored=(~te.recovered).sum(),
            )
        )
        assert not set(tr.pixel_id) & set(te.pixel_id)
        if mode not in ["time", "zero"]:
            assert not set(tr.block) & set(te.block) and not set(tr.event_id) & set(
                te.event_id
            )
        for m in models:
            for p in (
                ["P0", "P1", "P2"] if mode == "au" and m in ["B4", "A2"] else ["P0"]
            ):
                key = f"p4_{mode}_{m}_{p}_{k}"
                folder = r / key
                meta = json.loads((folder / "meta.json").read_text())
                assert (
                    meta["config_sha256"] == sha
                    and meta["status"] == "ok"
                    and meta["n_test"] == len(te)
                )
                if mode == "ig":
                    vals = checks.loc[m].to_dict()
                    assert vals["max_replay_diff"] < 1e-5
                else:
                    s = ev.read(mode, m, k, te, p)
                    vals = ev.score(tr, te, s)
                    n = (
                        len(tr)
                        if p == "P0"
                        else (~tr.reburn).sum()
                        if p == "P1"
                        else tr.recovered.sum()
                    )
                    assert n == meta["n_train"]
                    scores.append(
                        dict(
                            run_id=key,
                            **vals,
                            n_train=n,
                            n_test=len(te),
                            n_inner=meta.get("n_inner"),
                            n_val=meta.get("n_val"),
                            seconds=meta["seconds"],
                            source_fold=meta.get("source_fold"),
                        )
                    )
                vals.update(
                    {
                        q: meta[q]
                        for q in (
                            "seeds",
                            "seconds",
                            "params",
                            "valid_ibs",
                            "epoch",
                            "source_fold",
                        )
                        if q in meta
                    }
                )
                version = (
                    "R0-" + digest["R0"]
                    if mode in ["time", "fix", "ig"]
                    else "R4-cap-" + digest["R4"]
                )
                records.append(
                    [
                        key,
                        meta["time"],
                        meta["git_commit"],
                        sha,
                        42,
                        version,
                        json.dumps(
                            {
                                q: (
                                    None
                                    if isinstance(v, (float, np.floating))
                                    and not np.isfinite(v)
                                    else v
                                )
                                for q, v in vals.items()
                            },
                            allow_nan=False,
                            default=lambda v: v.item(),
                        ),
                        "ok",
                    ]
                )
assert len(records) == 129
weather = ev.au[~ev.au.missing]
sizes.append(
    dict(
        protocol="zero_weather",
        fold=0,
        n_train=len(ev.sw),
        n_test=len(weather),
        events=weather.event_id.nunique(),
        recovered=weather.recovered.sum(),
        censored=(~weather.recovered).sum(),
    )
)
pd.DataFrame(sizes).to_csv(rep / "phase4_counts.csv", index=False)
pd.DataFrame(scores).to_csv(rep / "phase4_runs.csv", index=False)
for area in ["R4", "R0"]:
    q = pd.read_csv(rep / "phase4_au_rq3_nonparam.csv")
    summary = (
        q[(q.region == area) & (q.month == 12)].set_index("policy").delta_pp.to_dict()
    )
    records.append(
        [
            "p4_km_" + area,
            datetime.datetime.now(datetime.timezone.utc).isoformat(),
            F.p3.rev,
            sha,
            42,
            area + "-" + digest[area],
            json.dumps(summary),
            "ok",
        ]
    )
reg = r / "registry.csv"
seen = set(pd.read_csv(reg).run_id)
with reg.open("a", encoding="utf8", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(
        row for row in records if row[0] not in seen
    )
print("verified", len(records), "records")
