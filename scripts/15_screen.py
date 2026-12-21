from src.data.census import *
import sys


def packed(im):
    y = im.date().get("year").subtract(1).max(2001)
    lc = (
        mod("MCD12Q1")
        .filter(ee.Filter.calendarRange(y, y, "year"))
        .first()
        .select("LC_Type1")
        .unmask(0)
    )
    m = im.date().difference(ee.Date("2001-01-01"), "month").round()
    b = burn(im)
    return (
        b.toInt32()
        .multiply(32)
        .add(lc)
        .add(m.multiply(16384))
        .toInt32()
        .rename("fire")
        .updateMask(b.gt(0))
    )


def mask(im):
    d = im.date()
    m = ee.Date(
        ee.Number(d.advance(15, "day").millis()).min(
            ee.Date.fromYMD(d.get("year"), 12, 31).millis()
        )
    ).get("month")
    return (
        im.select("SummaryQA")
        .lte(1)
        .unmask(0)
        .toInt16()
        .leftShift(m.subtract(1))
        .rename("ok")
    )


def annual(y):
    return (
        mod("MOD13A1")
        .filter(ee.Filter.calendarRange(y, y, "year"))
        .map(mask)
        .reduce(ee.Reducer.bitwiseOr())
        .toInt16()
    )


a = (
    fire.filterDate("2001", "2022")
    .sort("system:time_start")
    .map(packed)
    .toArray()
    .arrayProject([0])
)


def fires(n):
    return (
        a.arrayPad([n])
        .arraySlice(0, 0, n)
        .arrayFlatten([[f"b{i}" for i in range(n)]])
        .addBands(a.arrayLength(0))
        .toInt32()
    )


valid = ee.ImageCollection.fromImages(
    ee.List.sequence(2001, 2021).map(annual)
).toBands()


def job(t):
    code, x, y, w = t
    path = base / f"history_{code}_{x}_{y}.parquet"
    if path.exists():
        return

    def extract(x1, y1, w1, n):
        v = read(fires(n), x1, y1, w1)
        if v[-1].max() > n:
            return pd.concat(
                [
                    extract(x1 + i, y1 + j, w1 // 2, n * 2)
                    for i in (0, w1 // 2)
                    for j in (0, w1 // 2)
                ]
            )
        k, r, c = np.where(v[:-1] > 0)
        z = v[k, r, c]
        return pd.DataFrame(
            dict(x=x1 + c, y=y1 + r, t0=z // 16384, burn=z % 16384 // 32, lc=z % 32)
        )

    for i in range(4):
        try:
            p = base / f"fire_{code}_{x}_{y}.parquet"
            if not p.exists():
                f = extract(x, y, w, 20)
                f = f[np.load(base / f"mask_{code}_{x}_{y}.npy")[f.y - y, f.x - x] > 0]
                f.to_parquet(p)
            else:
                f = pd.read_parquet(p)
            f["pixel_id"] = f.x * 100000 + f.y
            f = f.sort_values("t0")
            f = f[
                (f.t0 >= 36)
                & (f.groupby("pixel_id").t0.diff().fillna(999) > 36)
                & f.lc.isin([1, 2, 3, 4, 5, 8])
            ].copy()
            if len(f):
                bits = read(valid, x, y, w)[:, f.y - y, f.x - x].T
                ix = f.t0.values[:, None] + np.arange(-36, 0)
                ok = (np.take_along_axis(bits, ix // 12, axis=1) >> (ix % 12)) & 1
                f["valid"] = (ok.reshape(-1, 3, 12).sum(1) >= 2).all(1)
            else:
                f["valid"] = False
            f.to_parquet(path)
            print(path.name, len(f), f.valid.sum(), flush=True)
            return
        except Exception as e:
            print(code, x, y, str(e)[:240], flush=True)
            if i == 3:
                raise
            time.sleep(3 * 2**i)


rank = conf["rank"]
codes = (
    pd.read_csv("reports/reburn_census.csv")
    .query("group==@rank and region!='R0'")
    .nlargest(2, "n24")
    .region
)
jobs = [j for k in codes for j in tiles(k)]
with ThreadPoolExecutor(12) as pool:
    list(pool.map(job, jobs))
