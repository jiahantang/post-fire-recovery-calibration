from src.data.gee import *
import requests, io, sys

if len(sys.argv) > 1:
    root = Path("data/raw") / sys.argv[1]
    cfg["tile"] = 6400

d = (
    pd.concat([pd.read_csv(root / f"{k}.csv") for k in ["forest", "plus8"]])
    .drop_duplicates("pixel_id")
    .reset_index(drop=True)
)
out = root / "annual"
out.mkdir(exist_ok=True)


def samples(im, g, scale):
    rows = ee.List(g[["longitude", "latitude", "pixel_id"]].values.tolist())

    def point(r):
        r = ee.List(r)
        return ee.Feature(ee.Geometry.Point(r.slice(0, 2)), {"pixel_id": r.get(2)})

    return im.sampleRegions(
        collection=ee.FeatureCollection(rows.map(point)),
        projection=proj,
        tileScale=scale,
    )


def download(job):
    tag, g, im = job
    path = out / f"{tag}.csv"
    if path.exists():
        assert sorted(pd.read_csv(path, usecols=["pixel_id"],engine="pyarrow").pixel_id) == sorted(
            g.pixel_id
        )
        return
    if tag.startswith("terrain") and root.name == "R6" and len(g) > 128:
        chunks = []
        for _, a in g.groupby([g.x // 192, g.y // 192]):
            chunks.extend(np.array_split(a.index, (len(a) + 899) // 900))

        def part(index):
            sub = g.loc[index]
            return ee.data.computeFeatures(
                dict(
                    expression=samples(im, sub, 12),
                    fileFormat="PANDAS_DATAFRAME",
                    pageSize=1000,
                )
            ).drop(columns=["geo", "system:index"], errors="ignore")

        if len(chunks) > 1:
            for attempt in range(3):
                try:
                    with ThreadPoolExecutor(6) as units:
                        table = pd.concat(list(units.map(part, chunks)))
                    assert sorted(table.pixel_id) == sorted(g.pixel_id)
                    table.to_csv(path.with_suffix(".tmp"), index=False)
                    path.with_suffix(".tmp").replace(path)
                    print(tag, len(table), flush=True)
                    return
                except Exception as e:
                    print(repr(e)[:100], flush=True)
                    time.sleep(4)
    fc = samples(im, g, 8 if tag.startswith("terrain") else 1)
    for attempt in range(3):
        try:
            response = requests.get(fc.getDownloadURL(filetype="CSV"), timeout=180)
            response.raise_for_status()
            table = pd.read_csv(io.BytesIO(response.content)).drop(
                columns=["system:index", ".geo"], errors="ignore"
            )
            assert sorted(table.pixel_id) == sorted(g.pixel_id)
            assert table.shape[1] == (
                5
                if tag.startswith("terrain")
                else (
                    1 + 12 * (cfg["end"] - cfg["start"] + 1)
                    if tag.startswith("qa")
                    else 109
                )
            )
            tmp = path.with_suffix(".tmp")
            table.to_csv(tmp, index=False)
            tmp.replace(path)
            print(tag, len(table), flush=True)
            return
        except Exception as e:
            print(tag, type(e).__name__, str(e).split("https:")[0][:100], flush=True)
            time.sleep(3 * 2**attempt)
    export(fc, path, g.pixel_id)


# Split spatial tiles along their longest axis until requests fit interactive limits.
def split(g, key):
    if len(g) <= cfg["tile"]:
        yield key, g
    else:
        g = g.sort_values("x" if np.ptp(g.x.values) > np.ptp(g.y.values) else "y")
        mid = len(g) // 2
        yield from split(g.iloc[:mid], key + "a")
        yield from split(g.iloc[mid:], key + "b")


tiles = list(split(d, "t"))
jobs = [
    (f"{y}_{k}", g, im)
    for y, im in [(y, stack(y)) for y in range(cfg["start"], cfg["end"] + 1)]
    + [("terrain", terrain())]
    for k, g in tiles
]
print(len(d), len(tiles), len(jobs), flush=True)
if len(sys.argv) > 2:
    jobs = [j for j in jobs if j[0].startswith(sys.argv[2])]
with ThreadPoolExecutor(
    2
) as pool:
    list(pool.map(download, jobs))
# BurnDate is masked on unburned cells even when the QA band is valid.
qa = (
    fire.filterDate(str(cfg["start"]), str(cfg["end"] + 1))
    .sort("system:time_start")
    .select("QA")
    .toBands()
    .toInt16()
    .unmask(-9999)
)
with ThreadPoolExecutor(2) as pool: list(pool.map(download, [(f"qa_{key}", g, qa) for key, g in tiles]))
