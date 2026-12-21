import os
import ee, yaml, pandas as pd, numpy as np, time, warnings
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

warnings.filterwarnings("ignore", category=DeprecationWarning, module="ee")
cfg = yaml.safe_load(Path("configs/phase1.yaml").read_text())
root = Path("data/raw") / cfg["region"]
root.mkdir(exist_ok=True)
ee.Initialize(project=os.environ[yaml.safe_load(open("configs/gee.yaml"))["project_env"]])
mod = lambda k: ee.ImageCollection("MODIS/061/" + k)
fire = mod("MCD64A1")
proj = fire.first().select(0).projection()
zones = ee.FeatureCollection(cfg["boundary"]).filter(
    ee.Filter.inList(cfg["field"], cfg["areas"])
)
province = ee.Image(0)
for i, name in enumerate(cfg["areas"]):
    province = province.paint(zones.filter(ee.Filter.eq(cfg["field"], name)), i + 1)


def burn(im):
    return (
        im.select("BurnDate")
        .updateMask(im.select("QA").bitwiseAnd(3).eq(3))
        .rename("burn")
    )


def points(year):
    lc = (
        mod("MCD12Q1")
        .filter(
            ee.Filter.calendarRange(max(year - 1, 2001), max(year - 1, 2001), "year")
        )
        .first()
        .select("LC_Type1")
        .unmask(0)
    )
    xy = (
        ee.Image.pixelCoordinates(proj)
        .addBands(ee.Image.pixelLonLat())
        .addBands(province.rename("province"))
        .addBands(lc)
    )

    def sample(m):
        date = ee.Date.fromYMD(year, m, 1)
        b = burn(fire.filterDate(date, date.advance(1, "month")).first())
        im = (
            b.addBands(xy)
            .addBands(ee.Image.constant(m).rename("month"))
            .updateMask(b.gt(0).And(province.gt(0)))
        )
        return im.sample(region=zones.geometry().bounds(), projection=proj, tileScale=2)

    return ee.FeatureCollection(ee.List.sequence(1, 12).map(sample)).flatten()


def export(fc, path, expected=None):
    if path.exists():
        return
    for attempt in range(4):
        try:
            df = ee.data.computeFeatures(
                dict(expression=fc, fileFormat="PANDAS_DATAFRAME", pageSize=5000)
            ).drop(columns=["geo", "system:index"], errors="ignore")
            if expected is not None:
                assert sorted(df.pixel_id) == sorted(expected)
            assert len(df) > 0
            tmp = path.with_suffix(".tmp")
            df.to_csv(tmp, index=False)
            tmp.replace(path)
            print(path, len(df), flush=True)
            return
        except Exception as e:
            print(path, str(e)[:220], flush=True)
            if attempt == 3:
                raise
            time.sleep(4 * 2**attempt)


def parallel(fn, items):
    with ThreadPoolExecutor(cfg["workers"]) as pool:
        list(pool.map(fn, items))


def vi(im):
    n = im.select("NDVI").multiply(0.0001)
    return (
        n.rename("ndvi")
        .addBands(im.select("EVI").multiply(0.0001).rename("evi"))
        .addBands(n.multiply(im.select("sur_refl_b02")).multiply(0.0001).rename("nirv"))
        .updateMask(im.select("SummaryQA").lte(cfg["summary_qa_max"]))
    )


def nbr(im):
    a, b = im.select("sur_refl_b02"), im.select("sur_refl_b07")
    return (
        a.subtract(b)
        .divide(a.add(b))
        .rename("nbr")
        .updateMask(
            a.add(b).neq(0).And(im.select("StateQA").bitwiseAnd(7 + 1024 + 8192).eq(0))
        )
    )


def met(im):
    return im.select(
        [
            "temperature_2m",
            "total_precipitation_sum",
            "volumetric_soil_water_layer_1",
            "dewpoint_temperature_2m",
        ],
        ["temp", "precip", "soil", "dew"],
    )


def stack(year, screen=False):
    def month(m):
        d = ee.Date.fromYMD(year, m, 1)
        e = d.advance(1, "month")

        def comp(k, fn, days):
            # Attribute composites to last acquisition day, truncate at year end
            lo = ee.Date(
                ee.Algorithms.If(d.get("month").eq(1), d, d.advance(1 - days, "day"))
            )
            hi = ee.Date(
                ee.Algorithms.If(e.get("month").eq(1), e, e.advance(1 - days, "day"))
            )
            return mod(k).filterDate(lo, hi).map(fn).median()

        im = comp("MOD13A1", vi, 16)
        if screen:
            im = im.select("ndvi")
        else:
            im = (
                im.addBands(comp("MOD09A1", nbr, 8))
                .addBands(
                    met(
                        ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR")
                        .filterDate(d, e)
                        .first()
                    )
                )
                .addBands(burn(fire.filterDate(d, e).first()))
            )
        return (
            im.toFloat().unmask(-9999).set("system:index", ee.Number(m).format("%02d"))
        )

    return ee.ImageCollection.fromImages(ee.List.sequence(1, 12).map(month)).toBands()


def terrain():
    t = ee.Terrain.products(ee.Image("USGS/SRTMGL1_003"))
    a = t.select("aspect").multiply(np.pi / 180)
    return (
        t.select("elevation", "slope")
        .addBands(a.sin().rename("asin"))
        .addBands(a.cos().rename("acos"))
        .reduceResolution(ee.Reducer.mean(), maxPixels=2048)
        .unmask(-9999)
    )


def at(im, df):
    p = ee.FeatureCollection(
        [
            ee.Feature(ee.Geometry.Point(lon, lat), {"pixel_id": int(pid)})
            for lon, lat, pid in df[["longitude", "latitude", "pixel_id"]].values
        ]
    )
    return im.sampleRegions(collection=p, projection=proj, geometries=False)
