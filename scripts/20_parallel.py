from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys, subprocess


def worker(arg):
    with open("logs/" + arg.replace(":", "_") + ".log", "w") as f:
        subprocess.run(
            [sys.executable, "scripts/20_fit.py", arg],
            stdout=f,
            stderr=subprocess.STDOUT,
            check=True,
        )
    print(arg, flush=True)


with ThreadPoolExecutor(int(sys.argv[1])) as pool:
    list(pool.map(worker, sys.argv[2:]))
