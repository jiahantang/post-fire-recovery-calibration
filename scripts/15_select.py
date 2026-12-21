from src.data.census import *
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import sys

code = sys.argv[1]
target = Path("data/raw") / code
target.mkdir(exist_ok=True)
jobs = tiles(code)


def paths(tag):
    return [base / f"{tag}_{code}_{x}_{y}.parquet" for _, x, y, w in jobs]


while not all(p.exists() for p in paths("history")):
    time.sleep(3)
d = pd.concat(map(pd.read_parquet, paths("fire")), ignore_index=True)
d["pixel_id"] = d.x * 100000 + d.y
d = d.sort_values(["t0", "pixel_id"]).reset_index(drop=True)
assert not d.duplicated(["pixel_id", "t0"]).any()
day = (
    pd.to_datetime((2001 + d.t0 // 12).astype(str) + "-01-01")
    - pd.Timestamp("2000-01-01")
).dt.days + d.burn
edges = cKDTree(np.c_[d.x, d.y, day / 16]).query_pairs(
    1, p=np.inf, output_type="ndarray"
)
d["event_id"] = connected_components(
    coo_matrix((np.ones(len(edges), np.int8), edges.T), shape=(len(d), len(d))),
    directed=False,
)[1]
del edges
q = pd.concat(map(pd.read_parquet, paths("history")), ignore_index=True).merge(
    d[["pixel_id", "t0", "event_id"]], on=["pixel_id", "t0"], validate="1:1"
)
q = q.sort_values(["t0", "pixel_id"])
q["latitude"] = y0 / (-sy * 240) - (q.y + 0.5) / 240
q["longitude"] = ((q.x + 0.5) / 240 - 180) / np.cos(np.deg2rad(q.latitude))
assert q.longitude.between(-180, 180).all()
assert (
    q.latitude.between(45, 61) if code == "R6" else q.latitude.between(-41, -27)
).all()
q["year"] = 2001 + q.t0 // 12
q["month"] = q.t0 % 12 + 1
q = q.rename(columns={"lc": "LC_Type1"})
first = pd.read_parquet(base / f"first_{code}.parquet")
first.index = first.x * 100000 + first.y
stats = {}
for name, col in [("forest", "t"), ("plus8", "t8")]:
    f = q if col == "t8" else q[q.LC_Type1 <= 5]
    t = f.drop_duplicates("pixel_id").set_index("pixel_id").t0
    check = first[first[col] < 999][col]
    print(name, len(t), len(check), flush=True)
    assert (
        len(t) == len(check) and (t.reindex(check.index).values == check.values).all()
    )
    h = f[f.valid].drop_duplicates("pixel_id").copy()
    before = len(h)
    if before > cfg["limit"]:
        rng = np.random.default_rng(cfg["seed"])
        h = (
            h.assign(rand=rng.random(before))
            .sort_values(["year", "event_id", "rand"])
            .iloc[
                (
                    (np.arange(cfg["target"]) + rng.random()) * before / cfg["target"]
                ).astype(int)
            ]
            .drop(columns="rand")
        )
    stats[name] = [len(check), before, len(h)]
    print(name, stats[name], flush=True)
    h.to_csv(target / f"{name}.csv", index=False)
(target / "selection.json").write_text(json.dumps(stats))
