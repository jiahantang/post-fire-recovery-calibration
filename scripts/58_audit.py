"""Verify every saved curve against the fitted baseline and append registry records."""

from src.eval.recal import *
import os, csv, hashlib, subprocess, datetime, json


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def stamp(p):
    return datetime.datetime.fromtimestamp(
        p.stat().st_mtime, datetime.timezone.utc
    ).isoformat()


rev = subprocess.check_output(
    ["git", "rev-parse", os.getenv("P5_REVISION", "HEAD")], text=True
).strip()
sha = digest("configs/phase5.yaml")
root = Path("runs/p5")
d = pd.read_csv("reports/phase5_recal.csv")
registry = Path("runs/registry.csv")
known = set(pd.read_csv(registry).run_id) if registry.exists() else set()
records = []
count = 0
for z in ("R0", "R4"):
    lab = labels(z)
    if z == "R0":
        lab = lab[lab.temporal == "test"]
    for m in cfg["models"]:
        folder = root / f"{z}_{m}"
        r = risk(prediction(z, m, lab))
        params = {
            (a["pct"], a["seed"], a["method"]): a
            for a in json.loads((folder / "fits.json").read_text())
        }
        for a in d[(d.region == z) & (d.model == m)].itertuples():
            key = f"p5_{z}_{m}_{a.method}_{a.pct}_{a.seed}"
            status = "ok" if a.status == "ok" else "failed"
            path = folder / "scores.csv"
            if a.method in ["offset", "cox"]:
                p = folder / f"{a.pct}_{a.seed}_{a.method}.npy"
                if status == "ok":
                    path = p
                    ids = splits(lab, a.seed, a.pct)
                    use = ~lab.event_id.isin(ids).values
                    v = params[a.pct, a.seed, a.method]
                    s = np.load(path, mmap_mode="r")
                    assert s.shape == (a.test_pixels, 36) and len(ids) == a.cal_fires
                    pred = predict(
                        (v["beta"], v["center"], v["scale"], np.array(v["H"])), r[use]
                    )
                    assert (
                        np.array_equal(s, pred.astype("float32"))
                        and np.isfinite(s).all()
                    )
                    count += 1
                else:
                    assert not p.exists()
            metrics = (
                {"C": a.C, "IBS": a.IBS, "ICI12": a.ICI12, "bias12_pp": a.bias12_pp}
                if status == "ok"
                else {"reason": a.status}
            )
            records.append(
                [
                    key,
                    stamp(path),
                    rev,
                    sha,
                    a.seed,
                    z + "-" + digest(base / f"folds_{z}.csv"),
                    json.dumps(metrics, allow_nan=False),
                    status,
                ]
            )
p = Path("reports/phase5_p2_censoring.csv")
for a in pd.read_csv(p).itertuples():
    records.append(
        [
            f"p5_{a.region}_p2_{a.cutoff}",
            stamp(p),
            rev,
            sha,
            cfg["seed"],
            a.region + "-P0",
            json.dumps({"bias_pp": a.bias_pp, "low": a.low, "high": a.high}),
            "ok",
        ]
    )
assert len(records) == 4907
with registry.open("a", encoding="utf8", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    if not known:
        writer.writerow(
            [
                "run_id",
                "time",
                "git_commit",
                "config_sha256",
                "seed",
                "data_version",
                "metrics",
                "status",
            ]
        )
    writer.writerows(x for x in records if x[0] not in known)
print("verified", count, "survival matrices and", len(records), "records")
