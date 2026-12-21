"""Register all completed Phase 3 fold runs using their original training metadata."""

import csv, hashlib, json
from pathlib import Path
import pandas as pd
import numpy as np
from src.data.p3 import cfg, base

r = Path("runs")
records = []
sha = hashlib.sha256(Path("configs/phase3.yaml").read_bytes()).hexdigest()
for L in (3, 6, 12):
    p = base / ("folds_R0.csv" if L == 6 else f"folds_R0_L{L}.csv")
    d = pd.read_csv(p)
    assert all(
        d.groupby(k).fold.nunique().max() == 1
        for k in ("event_id", "block", "component")
    )
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    if L == 6:
        assert digest == cfg["fold_sha"]
    for path in sorted(r.glob(f"p3_*_L{L}_P?_?/meta.json")):
        meta = json.loads(path.read_text())
        assert meta["status"] == "ok" and meta["config_sha256"] == sha
        folder = path.parent
        trial = pd.read_csv(folder / "trials.csv")
        assert len(trial) == 30 and (trial.state == "COMPLETE").all()
        assert abs(trial.value.min() - meta["valid_ibs"]) < 1e-10
        assert meta["seeds"] == ([42] if meta["model"] == "B1" else cfg["seeds"])
        assert meta["count"] < 200000
        if meta["model"] not in ("B1", "B7"):
            assert 1 <= meta["epoch"] <= cfg["max_epochs"]
        k = meta["fold"]
        key = meta["run_id"].rsplit("_", 1)[0]
        a = pd.read_csv(r / key / "scores.csv").set_index("fold").loc[k]
        s = pd.read_parquet(folder / "oof_surv.parquet")
        assert np.array_equal(s.index, d.pixel_id[d.fold == k])
        assert list(s) == [f"S{i}" for i in range(1, 37)]
        assert (
            np.isfinite(s.values).all() and s.values.min() >= 0 and s.values.max() <= 1
        )
        metrics = {
            j: meta[j]
            for j in [
                "seeds",
                "seconds",
                "count",
                "valid_ibs",
                "epoch",
                "params",
                "n_train",
                "n_test",
            ]
        }
        metrics.update(a[["C", "IBS", "AUC12", "ICI12"]].to_dict())
        records.append(
            [
                meta["run_id"],
                meta["time"],
                meta["git_commit"],
                sha,
                42,
                f"R0-confirmation-6592b9d-L{L}-{digest}",
                json.dumps(metrics, allow_nan=False),
                "ok",
            ]
        )
assert len(records) == 95
reg = r / "registry.csv"
existing = set(pd.read_csv(reg).run_id)
with reg.open("a", encoding="utf8", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(
        row for row in records if row[0] not in existing
    )
print(len(records), "runs verified")
