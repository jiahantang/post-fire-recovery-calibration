"""Same regional folds and fixed local settings, refit without all-missing weather."""

import importlib, time, json
from pathlib import Path

f = importlib.import_module("41_train")
jobs = {(m, k) for m in f.cfg["panel"] for k in range(5)}
while jobs:
    ready = []
    for m, k in sorted(jobs):
        p = Path(f"runs/p4_au_{m}_P0_{k}/meta.json")
        if p.exists() and json.loads(p.read_text())["status"] == "ok":
            ready.append((m, k))
    if not ready:
        time.sleep(30)
    for m, k in ready:
        f.task("weather", m, "P0", k)
        jobs.remove((m, k))
