"""Distance-to-coast / sea-breeze-exposure features (geo-features plan,
new family for Ramat Gan): tests the project's own stated hypothesis that
proximity to, and orientation toward, the Mediterranean coast dominates
Ramat Gan's microclimate -- unlike flat, inland Durham, where this family
doesn't apply at all.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import geopandas as gpd

from city_config import CityConfig

# Mean prevailing sea-breeze direction found in scripts/fetch_ims_ramat_gan.py's
# IMS Tel Aviv Coast data (afternoon wind clusters around 280-310 degrees).
WNW_BEARING_DEG = 292.5


def compute_coastal_features(
    city: CityConfig,
    sensors: gpd.GeoDataFrame,
    coastline_geom,
) -> pd.DataFrame:
    """sensors: GeoDataFrame indexed by Sensor_ID, geometry = point, crs == city.crs.
    coastline_geom: shapely (Multi)LineString, in city.crs already.

    Returns a DataFrame indexed by Sensor_ID with:
      dist_to_coast       straight-line distance to the nearest coastline point, metres
      bearing_to_coast_deg  compass bearing (0=N, 90=E) from sensor to that nearest point
      wnw_exposure         cos(bearing_to_coast_deg - WNW_BEARING_DEG), in [-1, 1] --
                            +1 means the coast sits exactly upwind of the
                            prevailing sea breeze from this sensor's position.
    """
    if sensors.crs is None or str(sensors.crs) != str(city.crs):
        sensors = sensors.to_crs(city.crs)

    rows = []
    for sensor_id, geom in sensors.geometry.items():
        nearest = coastline_geom.interpolate(coastline_geom.project(geom))
        dist = geom.distance(nearest)
        bearing = np.degrees(np.arctan2(nearest.x - geom.x, nearest.y - geom.y)) % 360
        exposure = np.cos(np.radians(bearing - WNW_BEARING_DEG))
        rows.append({
            "Sensor_ID": sensor_id,
            "dist_to_coast": dist,
            "bearing_to_coast_deg": bearing,
            "wnw_exposure": exposure,
        })

    return pd.DataFrame(rows).set_index("Sensor_ID")
