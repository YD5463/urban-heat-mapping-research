"""Downloads the Mediterranean coastline near Ramat Gan (OSM natural=coastline),
for src/coastal_features.py's distance-to-coast / sea-breeze-exposure feature.

Same Overpass pattern as fetch_validation.py::fetch_ramat_gan_osm_levels.
The query box is deliberately asymmetric: the coast sits several km west of
Ramat Gan, outside the +2km study-area buffer in data/raw/geo/ramat_gan/
boundary.geojson (built for raster downloads, not for finding a coastline),
so this widens well past the city to the west while staying tight elsewhere.

Usage: python scripts/fetch_coastline_ramat_gan.py
"""
from pathlib import Path

import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = REPO_ROOT / "data" / "raw" / "geo" / "ramat_gan" / "coastline.geojson"

# west, south, east, north -- generous westward margin to reach the coast.
BBOX = (34.70, 32.00, 34.86, 32.15)


def fetch_coastline(bbox=BBOX) -> bool:
    west, south, east, north = bbox
    query = f"""
    [out:json][timeout:60];
    (
      way["natural"="coastline"]({south},{west},{north},{east});
    );
    out geom;
    """
    resp = requests.post(
        "https://overpass-api.de/api/interpreter",
        data={"data": query},
        headers={"User-Agent": "urbansense-research/1.0"},
        timeout=90,
    )
    resp.raise_for_status()
    osm = resp.json()
    elements = osm.get("elements", [])

    features = []
    for el in elements:
        if "geometry" not in el:
            continue
        coords = [[pt["lon"], pt["lat"]] for pt in el["geometry"]]
        features.append({
            "type": "Feature",
            "properties": {"osm_id": el.get("id")},
            "geometry": {"type": "LineString", "coordinates": coords},
        })

    if not features:
        print("[coastline] no coastline ways returned - widen BBOX?")
        return False

    geojson = {"type": "FeatureCollection", "features": features}
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    import json
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(geojson, f)
    print(f"[coastline] wrote {len(features)} coastline segment(s) to {OUT_PATH}")
    return True


if __name__ == "__main__":
    fetch_coastline()
