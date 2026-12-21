"""Register from archived log mtime and exact Git config content; skip known runs."""

from pathlib import Path
import csv, datetime as dt, hashlib, subprocess, json, sys


def git(*args):
    return subprocess.check_output(["git", *args])


def add(log, rev, status, summary):
    path = Path(f"logs/{log}.log")
    commit = git("rev-parse", rev).decode().strip()
    cfg = b"".join(
        git("show", commit + ":configs/" + name + ".yaml")
        for name in ("phase1", "phase15")
    )
    now = dt.datetime.fromtimestamp(path.stat().st_mtime, dt.timezone.utc)
    run = "phase15_" + log + "_" + now.strftime("%Y%m%dT%H%M%S%fZ")
    registry = Path("runs/registry.csv")
    if run in registry.read_text():
        return
    extra = {"log": str(path), "summary": summary}
    if log in [
        "build4",
        "build6",
        "test15",
        "verify4",
        "verify6",
        "diag",
        "finalreport",
        "aligned",
        "qa6",
    ]:
        extra["output"] = path.read_text(errors="replace").splitlines()[-6:]
    with registry.open("a", newline="", encoding="utf8") as f:
        csv.writer(f).writerow(
            [
                run,
                now.isoformat(),
                commit,
                hashlib.sha256(cfg).hexdigest(),
                42,
                "MODIS 061; GAUL 2015; ERA5-Land monthly; SRTM 003",
                json.dumps(extra),
                status,
            ]
        )


if __name__ == "__main__":
    add(*sys.argv[1:])
