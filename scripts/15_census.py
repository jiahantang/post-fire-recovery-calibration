from src.data.census import *
import matplotlib.pyplot as plt
from itertools import chain

masks = {k: ee.Image(0).paint(boundary(k), 1).byte() for k in conf["regions"]}


def mask(job):
    k, x, y, w = job
    path = base / f"mask_{k}_{x}_{y}.npy"
    if not path.exists():
        np.save(path, read(masks[k], x, y, w)[0])


def summarize(k):
    data = []
    if k == "R0":
        # Use the original GAUL paint/sample footprint, independent of NDVI eligibility.
        raw = pd.read_parquet(
            "data/raw/sw/fires.parquet", columns=["pixel_id", "t0", "gap", "LC_Type1"]
        )
        raw = raw[
            (raw.t0 >= 36) & (raw.gap > 36) & raw.LC_Type1.isin([1, 2, 3, 4, 5, 8])
        ]
        original = set(raw.pixel_id)
    for _, x, y, w in tiles(k):
        path = base / f"{k}_{x}_{y}.parquet"
        while not path.exists():
            time.sleep(2)
        d = pd.read_parquet(path)
        keep = np.load(base / f"mask_{k}_{x}_{y}.npy")[d.y - y, d.x - x].astype(bool)
        if k == "R0":
            native = (d.x * 100000 + d.y).isin(original)
            if (native != keep).any():
                print("R0 mask difference", d[native != keep], flush=True)
            keep = native
        data.append(d[keep])
    d = pd.concat(data, ignore_index=True)
    assert not d.duplicated(["x", "y"]).any()
    lat = y0 / (-sy * 240) - (d.y + 0.5) / 240
    lon = ((d.x + 0.5) / 240 - 180) / np.cos(np.deg2rad(lat))
    cell = np.floor(lat * 10).astype("int64") * 4000 + np.floor(lon * 10).astype(
        "int64"
    )
    for tail, name in [("", "forest"), ("8", "plus8")]:
        t = d["t" + tail]
        ok = t < 999
        if k == "R0":
            expected = raw if tail else raw[raw.LC_Type1 <= 5]
            m = expected.groupby("pixel_id").t0.min()
            assert len(m) == ok.sum() and np.array_equal(
                m.reindex((d.x * 100000 + d.y)[ok]).values, t[ok].values
            )
        lag = (d["next" + tail] - t).where(ok, 999)
        event = cell * 1000 + t
        assert (lag > 2).all()
        row = dict(region=k, group=name, N=int(ok.sum()), events=event[ok].nunique())
        for n in [12, 24, 36, 60, 300]:
            yes = lag <= n
            key = str(n) if n < 300 else "all"
            row["n" + key] = int(yes.sum())
            row["p" + key] = yes.sum() / ok.sum()
            row["e" + key] = event[yes].nunique()
        rows.append(row)
        print(k, name, row["N"], row["n24"], flush=True)
    d.to_parquet(base / f"first_{k}.parquet")


rows = []
with ThreadPoolExecutor(10) as pool:
    futures = {k: [pool.submit(mask, j) for j in tiles(k)] for k in masks}
    for k in masks:
        for f in futures[k]:
            f.result()
        summarize(k)
r = pd.DataFrame(rows)
r.to_csv("reports/reburn_census.csv", index=False)
print(
    r[(r.region != "R0") & (r.group == conf["rank"])].nlargest(2, "n24").region.tolist()
)
fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
for j, (name, color) in enumerate([("forest", "#096b64"), ("plus8", "#d67535")]):
    v = r.loc[r.group == name, "p24"].values * 100
    bars = ax.bar(
        np.arange(7) + (j - 0.5) * 0.38,
        v,
        0.38,
        color=color,
        label=["IGBP 1–5", "IGBP 1–5 + 8"][j],
    )
    ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=3)
ax.set_xticks(range(7), list(masks))
ax.set_ylabel("Reburn within 24 months (%)")
ax.margins(y=0.2)
ax.legend(loc="upper left")
ax.spines[["right", "top"]].set_visible(False)
fig.savefig("figures/reburn_census.png", dpi=160)
