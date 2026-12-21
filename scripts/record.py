"""Append a Phase 1 check using the log timestamp and the executed revision."""

import csv, datetime, hashlib, json, subprocess, sys
from pathlib import Path
import yaml

git = lambda *args: subprocess.check_output(["git", *args])
log, revision, status, summary = sys.argv[1:]
commit = git("rev-parse", revision).decode().strip()
config = git("show", commit + ":configs/phase1.yaml")
ts = datetime.datetime.fromtimestamp(Path(log).stat().st_mtime, datetime.timezone.utc)
run = "phase1_" + Path(log).stem + "_" + ts.strftime("%Y%m%dT%H%M%S%fZ")
path = Path("runs/registry.csv")
assert run not in path.read_text() and status in ("ok", "failed")
metrics = {"log": log, "summary": summary}
if Path(log).stem == "validate" and status == "ok":
    metrics["validation"] = Path(log).read_text().splitlines()
if Path(log).stem == "screen":
    metrics["flow"] = json.loads(Path("data/raw/sw/flow.json").read_text())
with path.open("a", newline="", encoding="utf8") as f:
    csv.writer(f).writerow(
        [
            run,
            ts.isoformat(),
            commit,
            hashlib.sha256(config).hexdigest(),
            yaml.safe_load(config)["seed"],
            "MODIS 061; ERA5-Land monthly; SRTM 003; GAUL 2015",
            json.dumps(metrics),
            status,
        ]
    )
