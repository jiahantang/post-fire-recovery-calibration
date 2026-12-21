from src.data.census import *
from src.data.gee import stack, at, export

q = pd.concat([pd.read_parquet(p) for p in base.glob("history_R6_*.parquet")])
f = q[q.lc <= 5].sort_values("t0").drop_duplicates("pixel_id")
d = f[~f.valid].sample(1000, random_state=conf["seed"]).copy()
d["latitude"] = y0 / (-sy * 240) - (d.y + 0.5) / 240
d["longitude"] = ((d.x + 0.5) / 240 - 180) / np.cos(np.deg2rad(d.latitude))
d["year"] = d.t0 // 12 + 2001


def check(job):
    y, g = job
    path = base / f"check6_{y}.csv"
    im = ee.Image.cat([stack(int(y) - k, True) for k in (3, 2, 1, 0)]).rename(
        [f"v{i:02}" for i in range(48)]
    )
    export(at(im, g), path, g.pixel_id)
    v = (
        pd.read_csv(path)
        .set_index("pixel_id")
        .loc[g.pixel_id, [f"v{i:02}" for i in range(48)]]
        .values
    )
    ix = g.t0.values[:, None] % 12 + np.arange(36)
    val = np.take_along_axis(v, ix, axis=1) != -9999
    counts = (val[:, :, None] & (ix[:, :, None] % 12 == np.arange(12))).sum(1)
    assert (counts.min(1) < 2).all()
    return (counts < 2).sum(0)


with ThreadPoolExecutor(4) as pool:
    v = sum(pool.map(check, d.groupby("year")))
print(v)
pd.DataFrame({"month": range(1, 13), "failure": v}).to_csv(
    "reports/R6_check.csv", index=False
)
