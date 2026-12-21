from src.data.gee import *


def get(y):
    export(points(y), root / f"fire_{y}.csv")


with ThreadPoolExecutor(3) as pool:
    list(pool.map(get, range(cfg["start"], cfg["last"] + 1)))
import json
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

d = pd.concat(
    [
        pd.read_csv(root / f"fire_{y}.csv").assign(year=y)
        for y in range(cfg["start"], cfg["last"] + 1)
    ],
    ignore_index=True,
)
d["pixel_id"] = d.x.astype("int64") * 100000 + d.y.astype("int64")
d["t0"] = (d.year - cfg["start"]) * 12 + d.month - 1
d = d.sort_values(["t0", "pixel_id"]).reset_index(drop=True)
assert not d.duplicated(["pixel_id", "t0"]).any()
day = (
    pd.to_datetime(d.year.astype(str) + "-01-01") - pd.Timestamp("2000-01-01")
).dt.days + d.burn
ij = cKDTree(np.c_[d.x, d.y, day / 16]).query_pairs(1, p=np.inf, output_type="ndarray")
d["event_id"] = connected_components(
    coo_matrix((np.ones(len(ij)), ij.T), shape=(len(d), len(d))), directed=False
)[1]
d["gap"] = d.groupby("pixel_id").t0.diff().fillna(999)
d.to_parquet(root / "fires.parquet")
a = d[d.year >= cfg["first"]]
b = a[a.t0 >= 36]
c = b[b.gap > 36]
print("records", len(d), len(c), flush=True)
q = c[c.LC_Type1.isin([1, 2, 3, 4, 5, 8])].copy()


def screen(job):
    y, j, g = job
    path = root / f"valid_{y}_{j}.csv"
    if path.exists():
        return
    im = ee.Image.cat(
        [stack(int(y) - k, True).neq(-9999).toByte() for k in (3, 2, 1, 0)]
    )
    im = im.rename([f"v{i:02}" for i in range(48)])
    export(at(im, g), path, g.pixel_id)


jobs = [
    (y, j, g.iloc[j : j + cfg["tile"]])
    for y, g in q.groupby("year")
    for j in range(0, len(g), cfg["tile"])
]
print(len(q), len(jobs), flush=True)
parallel(screen, jobs)
v = pd.concat(
    [pd.read_csv(root / f"valid_{y}_{j}.csv").assign(year=y) for y, j, g in jobs]
)
q = q.merge(v, on=["pixel_id", "year"], validate="1:1")
valid = np.take_along_axis(
    q[[f"v{i:02}" for i in range(48)]].values,
    q.month.values[:, None] - 1 + np.arange(36),
    axis=1,
)
q["pass_ndvi"] = (valid.reshape(-1, 3, 12).sum(1) >= 2).all(1)
q = q[d.columns.tolist() + ["pass_ndvi"]]
q.to_parquet(root / "screen.parquet")
stats = {}
for name, types in [("forest", [1, 2, 3, 4, 5]), ("plus8", [1, 2, 3, 4, 5, 8])]:
    f = q[q.LC_Type1.isin(types)]
    h = f[f.pass_ndvi].sort_values(["t0", "pixel_id"]).drop_duplicates("pixel_id")
    stages = [s.pixel_id.nunique() for s in [a, b, c, f, h]]
    stats[name] = dict(
        stages=stages,
        history_records=len(a) - len(b),
        gap_records=len(b) - len(c),
        land_records=len(c) - len(f),
        ndvi_records=int((~f.pass_ndvi).sum()),
    )
    if len(h) > cfg["limit"]:
        # Systematic random sampling within year/event ordering
        h = h.sort_values(["year", "event_id", "pixel_id"]).iloc[
            (
                (np.arange(cfg["target"]) + np.random.default_rng(cfg["seed"]).random())
                * len(h)
                / cfg["target"]
            ).astype(int)
        ]
    h.to_csv(root / f"{name}.csv", index=False)
print(stats)
(root / "flow.json").write_text(json.dumps(stats))
