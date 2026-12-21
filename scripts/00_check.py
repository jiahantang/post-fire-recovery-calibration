"""Phase 0 only. Run from repository root, without interactive authentication."""
import os
import csv
import datetime as dt
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys
import yaml

cfg_path = Path("configs/gee.yaml")
cfg = yaml.safe_load(cfg_path.read_bytes())
cfg["project"] = os.environ.get(cfg["project_env"])
now = dt.datetime.now(dt.timezone.utc)
run = now.strftime("phase0_%Y%m%dT%H%M%S%fZ")
metrics = {"python": sys.version.split()[0]}
errors = {}


def packages():
    aliases = {"earthengine-api": "ee", "scikit-learn": "sklearn",
               "scikit-survival": "sksurv", "pyyaml": "yaml"}
    deps = yaml.safe_load(Path("environment.yml").read_bytes())["dependencies"][-1]["pip"]
    for dep in deps:
        name = dep.split()[0]
        try:
            importlib.import_module(aliases.get(name, name))
        except Exception as exc:
            errors[name] = str(exc)
    metrics["imports_failed"] = len(errors)


def gpu():
    import torch
    torch.manual_seed(cfg["seed"])
    metrics.update(torch=torch.__version__, cuda=torch.version.cuda,
                   cuda_available=torch.cuda.is_available())
    if not metrics["cuda_available"]:
        raise RuntimeError("CUDA unavailable")
    metrics["gpu"] = torch.cuda.get_device_name()
    x = torch.ones((32, 32), device="cuda")
    metrics["matmul_ok"] = bool(((x @ x) == 32).all().item())
    if not metrics["matmul_ok"] or torch.version.cuda != "12.8":
        raise RuntimeError("CUDA validation failed")


def gee():
    import ee
    metrics.update(project_configured=bool(cfg["project"]), initialized=False)
    try:
        ee.Initialize(project=cfg["project"])
        metrics["initialized"] = True
        if not cfg["project"]:
            raise RuntimeError("Missing project")
        metrics["image"] = ee.ImageCollection(cfg["collection"]).first().get("system:index").getInfo()
        if not metrics["image"]:
            raise RuntimeError("Missing metadata")
    except Exception as exc:
        # Never log provider responses containing credentials.
        reason = "authentication required" if "authenticate" in str(exc).lower() else type(exc).__name__
        raise RuntimeError(reason) from None


for check in (packages, gpu, gee):
    try:
        check()
    except Exception as exc:
        errors[check.__name__] = str(exc)
metrics["errors"] = errors
print(json.dumps(metrics, indent=2))
Path("logs", run + ".json").write_text(json.dumps(metrics, indent=2), encoding="utf8")
registry = Path("runs/registry.csv")
fresh = not registry.exists()
with registry.open("a", newline="", encoding="utf8") as f:
    writer = csv.writer(f)
    if fresh:
        writer.writerow(["run_id","time","git_commit","config_sha256","seed","data_version","metrics","status"])
    writer.writerow([run,now.isoformat(),subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                     hashlib.sha256(cfg_path.read_bytes()).hexdigest(),cfg["seed"],cfg["collection"],
                     json.dumps(metrics),"failed" if errors else "ok"])
sys.exit(int(bool(errors)))
