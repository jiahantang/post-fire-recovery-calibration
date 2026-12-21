import os
import ee, yaml, json

ee.Initialize(project=os.environ[yaml.safe_load(open("configs/gee.yaml"))["project_env"]])
d = {}
for k in ["MODIS/061/" + i for i in ["MCD64A1", "MOD13A1", "MOD09A1", "MCD12Q1"]] + [
    "ECMWF/ERA5_LAND/MONTHLY_AGGR"
]:
    c = ee.ImageCollection(k)
    d[k] = [
        c.sort("system:time_start", False).first().get("system:index"),
        c.filterDate("2025", "2026").size(),
        c.first().bandNames(),
    ]
a = ee.FeatureCollection("FAO/GAUL/2015/level1").filter(
    ee.Filter.eq("ADM0_NAME", "China")
)
d["names"] = a.aggregate_array("ADM1_NAME")
d["proj"] = (
    ee.ImageCollection("MODIS/061/MCD64A1").first().select(0).projection().getInfo()
)
print(json.dumps(ee.Dictionary(d).getInfo()))
