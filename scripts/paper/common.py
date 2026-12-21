from pathlib import Path
import os, sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
import numpy as np, pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.font_manager import findfont
from src.viz.palette import COLORS as C, POLICY as P, REGION as R
from src.eval.recal import labels, km, cfg, base

assert "arial" in Path(findfont("Arial", fallback_to_default=False)).name.lower()
plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlepad": 9,
        "axes.labelsize": 10,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#94a2aa",
        "axes.linewidth": 0.75,
        "text.color": "#1d3041",
        "axes.labelcolor": "#1d3041",
        "xtick.color": "#314553",
        "ytick.color": "#314553",
        "legend.frameon": False,
        "legend.fontsize": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
        "axes.axisbelow": True,
    }
)
models = cfg["models"]
regions = {"R0": "Southwest China", "R4": "Southeast Australia"}


def label(m):
    return m + "-36" if m in ["B6", "B7"] else m


def data(s):
    return pd.read_csv("reports/" + s + ".csv")


def canvas(n=1, m=1, w=9, h=4, **kwargs):
    return plt.subplots(n, m, figsize=(w, h), layout="constrained", **kwargs)


def title(a, i, t):
    a.set_title(f"{chr(65 + i)}    {t}", loc="left")


def grid(a, axis="y"):
    a.grid(axis=axis, color="#dde4e8", lw=0.6)


def save(f, num):
    folder = Path("figures/paper")
    folder.mkdir(exist_ok=True, parents=True)
    for ext in ["pdf", "png"]:
        f.savefig(folder / f"fig{num}.{ext}", facecolor="white", dpi=300)
    plt.close(f)


def ref(a):
    a.axhline(0, c="#7a8991", lw=0.9, ls="--")
