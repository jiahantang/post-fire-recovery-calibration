from pathlib import Path
import shutil, json, sys, hashlib, yaml
from importlib.metadata import distributions
import numpy as np, pandas as pd
from src.eval.recal import base, cfg, labels

dst = Path("data/release")
dst.mkdir(parents=True, exist_ok=True)
files = ["recal_splits.csv", "features_R0_L6_theta0.90.parquet", "features_R4.parquet"]
for region in ("R0", "R4"):
    files += ["folds_" + region + ".csv", "selection_" + region + ".parquet"]
for suf in ["sw_L6", "R4_cap", "R4_cap_weather"]:
    tag = suf + ("_theta0.90" if suf == "sw_L6" else "")
    files += [f"cohort_{tag}.parquet", f"seq_{suf}.npy", f"mask_{suf}.npy"]
    d = pd.read_parquet(base / files[-3])
    seq = np.load(base / files[-2], mmap_mode="r")
    assert np.array_equal(d.seq_row, np.arange(len(d)))
    assert seq.shape == (len(d), 42, 11)
    assert np.array_equal(np.load(base / files[-1]), ~np.isfinite(seq))
    if not suf.endswith("weather"):
        z = "R0" if suf == "sw_L6" else "R4"
        assert np.array_equal(labels(z).pixel_id, d.pixel_id)
        assert np.array_equal(pd.read_csv(base / f"folds_{z}.csv").pixel_id, d.pixel_id)
        assert np.array_equal(
            pd.read_parquet(base / files[1 if z == "R0" else 2]).pixel_id, d.pixel_id
        )
for f in files:
    shutil.copyfile(base / f, dst / f)


def checksum(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


(dst / "SHA256SUMS").write_text(
    "".join(f"{checksum(dst / f)}  {f}\n" for f in sorted(files))
)
if "--lock" in sys.argv:
    meta = Path(sys.prefix) / "conda-meta"
    packages = [json.loads(p.read_text()) for p in sorted(meta.glob("*.json"))]
    assert packages
    dep = [f"{x['name']}={x['version']}={x['build']}" for x in packages]
    torch = next(
        v
        for v in Path("configs/requirements-win64.lock").read_text().splitlines()
        if v.startswith("torch @")
    )
    wheels = []
    for dist in distributions():
        n = dist.metadata["Name"]
        if n.lower() in [x["name"] for x in packages]:
            continue
        if n == "torch":
            assert dist.version == "2.9.1+cu128"
        wheels.append(torch if n == "torch" else f"{n}=={dist.version}")
    dep.append(dict(pip=sorted(set(wheels))))
    Path("environment.lock.yml").write_text(
        yaml.safe_dump(
            dict(name="deeprecover", channels=["conda-forge"], dependencies=dep),
            sort_keys=False,
            width=500,
        )
    )
print("verified", len(files), "files")
