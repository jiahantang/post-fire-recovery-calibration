"""Cartographic context only. Does not redefine the study population."""

import requests, geopandas as gpd
from pathlib import Path

path = Path("data/interim/ne_admin1.zip")
if not path.exists():
    req = requests.get(
        "https://naturalearth.s3.amazonaws.com/10m_cultural/ne_10m_admin_1_states_provinces.zip",
        timeout=100,
    )
    req.raise_for_status()
    path.write_bytes(req.content)
d = gpd.read_file(path)
q = d[d.iso_3166_2.isin(["CN-YN", "CN-SC", "AU-NSW", "AU-VIC"])][
    ["name", "iso_3166_2", "geometry"]
].copy()
q = q[q.name != "Lord Howe Island"].copy()
print(q.name)
assert len(q) == 4
q.geometry = q.geometry.simplify(0.012)
q.to_file("paper/context.geojson", driver="GeoJSON")
