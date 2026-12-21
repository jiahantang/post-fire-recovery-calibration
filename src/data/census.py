from src.data.gee import ee, fire, burn, mod, proj, cfg, Path, np, pd, yaml, time
from shapely.geometry import shape, box
from concurrent.futures import ThreadPoolExecutor
import rasterio.io, json

conf = yaml.safe_load(Path("configs/phase15.yaml").read_text())
base = Path("data/raw/census")
base.mkdir(exist_ok=True)


def boundary(code):
    country, *states = conf["regions"][code]
    a = ee.FeatureCollection(cfg["boundary"]).filter(ee.Filter.eq("ADM0_NAME", country))
    if states:
        a = a.filter(ee.Filter.inList("ADM1_NAME", states))
    return a


s, _, x0, _, sy, y0 = proj.getInfo()["transform"]


def tiles(code):
    path = base / (code + ".json")
    if not path.exists():
        a = boundary(code)
        d = ee.Dictionary(
            dict(
                names=a.aggregate_array("ADM1_NAME"),
                geometry=a.geometry(100)
                .transform("SR-ORG:6974", 100)
                .simplify(1000, ee.Projection("SR-ORG:6974")),
            )
        ).getInfo()
        path.write_text(json.dumps(d))
    d = json.loads(path.read_text())
    assert set(conf["regions"][code][1:]) <= set(d["names"]) and d["names"]
    poly = shape(d["geometry"]).buffer(4000)
    west, south, east, north = poly.bounds
    w = conf["tile"]
    return [
        (code, x, y, w)
        for x in range(int((west - x0) / s) // w * w, int((east - x0) / s) + 1, w)
        for y in range(int((north - y0) / sy) // w * w, int((south - y0) / sy) + 1, w)
        if poly.intersects(
            box(x0 + x * s, y0 + y * sy, x0 + (x + w) * s, y0 + (y + w) * sy)
        )
    ]


def census():
    def one(im):
        d = im.date()
        y = ee.Number(d.get("year")).subtract(1).max(2001)
        lc = (
            mod("MCD12Q1")
            .filter(ee.Filter.calendarRange(y, y, "year"))
            .first()
            .select("LC_Type1")
            .unmask(0)
        )
        return (
            ee.Image.constant(d.difference(ee.Date("2001-01-01"), "month").round())
            .rename("t")
            .addBands(lc)
            .toInt16()
            .updateMask(burn(im).gt(0))
        )

    a = fire.filterDate("2001", "2026").sort("system:time_start").map(one).toArray()

    def col(i):
        return a.arraySlice(1, i, i + 1).arrayProject([0])

    t = col(0).arrayCat(ee.Image.constant(ee.Array([999])), 0)
    lc = col(1).arrayCat(ee.Image.constant(ee.Array([0])), 0)
    prev = ee.Image.constant(ee.Array([-999])).arrayCat(t, 0).arraySlice(0, 0, -1)
    ok = t.gte(36).And(t.lt(252)).And(t.subtract(prev).gt(36))

    def minimum(mask):
        return (
            t.multiply(mask)
            .add(mask.Not().multiply(999))
            .arrayReduce(ee.Reducer.min(), [0])
            .arrayGet([0])
        )

    out = []
    for forest in [lc.gte(1).And(lc.lte(5)), lc.gte(1).And(lc.lte(5)).Or(lc.eq(8))]:
        first = minimum(ok.And(forest))
        nextfire = minimum(t.gt(first.add(2)))
        out.extend([first, nextfire])
    return ee.Image.cat(out).toInt16()


def grid(x, y, w):
    return dict(
        dimensions=dict(width=w, height=w),
        crsCode="SR-ORG:6974",
        affineTransform=dict(
            scaleX=s,
            scaleY=sy,
            translateX=x0 + x * s,
            translateY=y0 + y * sy,
            shearX=0,
            shearY=0,
        ),
    )


def read(im, x, y, w):
    data = ee.data.computePixels(
        dict(expression=im, grid=grid(x, y, w), fileFormat="GEO_TIFF")
    )
    with rasterio.io.MemoryFile(data) as f:
        with f.open() as ds:
            return ds.read()


def run(job):
    code, x, y, w = job
    p = base / f"{code}_{x}_{y}.parquet"
    if p.exists():
        return
    for i in range(4):
        try:
            v = read(images[code], x, y, w)
            r, c = np.where((v[2] >= 36) & (v[2] < 252))
            df = pd.DataFrame(
                dict(
                    x=x + c,
                    y=y + r,
                    t=v[0, r, c],
                    next=v[1, r, c],
                    t8=v[2, r, c],
                    next8=v[3, r, c],
                )
            )
            df.to_parquet(p.with_suffix(".tmp"))
            p.with_suffix(".tmp").replace(p)
            print(p.name, len(df), flush=True)
            return
        except Exception as e:
            print(p.name, str(e)[:250], flush=True)
            if i == 3:
                raise
            time.sleep(2**i * 4)


images = {}


def main():
    im = census()
    for k in conf["regions"]:
        images[k] = im.clipToCollection(boundary(k))
    with ThreadPoolExecutor(conf["workers"]) as pool:
        pending = []
        for k in ["R0", "R6", "R4", "R2", "R5", "R1", "R3"]:
            jobs = tiles(k)
            print(k, len(jobs), flush=True)
            pending.extend(pool.submit(run, j) for j in jobs)
        for item in pending:
            item.result()


if __name__ == "__main__":
    main()
