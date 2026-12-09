"""Postprocessing & metrics -- denoise, vectorize, geospatial metrics.

Single source of truth for all numeric metrics in the system. The cartography and report
stages must never recompute these -- only read them from here.
"""

from __future__ import annotations

from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import rasterio.features
from shapely.geometry import shape
from skimage.morphology import binary_opening, remove_small_objects


def denoise_mask(mask: np.ndarray, min_object_size_px: int = 150) -> np.ndarray:
    """Morphological opening + small-object removal (pipeline stage 4).

    min_object_size_px=150 is a v0 heuristic (at ~35 m/px this is ~0.18 km^2) chosen after visual
    QA on the first smoke-test case showed speckle noise scattered across non-event terrain
    (rock/snow) with the classical Otsu threshold. Revisit
    once ground truth is available to tune this properly instead of by eye.
    """
    opened = binary_opening(mask)
    return remove_small_objects(opened, min_size=min_object_size_px)


def polygonize(mask: np.ndarray, transform, crs) -> gpd.GeoDataFrame:
    """Raster mask -> vector polygons (pipeline stage 5), simplified for a clean outline."""
    shapes = rasterio.features.shapes(mask.astype(np.uint8), mask=mask, transform=transform)
    geoms = [shape(geom) for geom, value in shapes if value == 1]
    if not geoms:
        return gpd.GeoDataFrame({"geometry": []}, crs=crs)
    gdf = gpd.GeoDataFrame({"geometry": geoms}, crs=crs)
    # Simplify tolerance in degrees (~11 m at the equator) -- Douglas-Peucker.
    gdf["geometry"] = gdf["geometry"].simplify(0.0001, preserve_topology=True)
    return gdf


def estimate_utm_epsg(lon: float, lat: float) -> int:
    """Equal-area-enough projection for local area/perimeter math: UTM zone at (lon, lat)."""
    zone = int((lon + 180) // 6) + 1
    return (32600 if lat >= 0 else 32700) + zone


@dataclass
class GeospatialMetrics:
    area_km2: float
    perimeter_km: float
    centroid_lon: float
    centroid_lat: float
    crs_used_for_area: str
    n_polygons: int


def compute_metrics(gdf: gpd.GeoDataFrame) -> GeospatialMetrics | None:
    """Reproject to an equal-area-enough UTM CRS before measuring."""
    if gdf.empty:
        return None

    centroid_wgs84 = gdf.union_all().centroid
    epsg = estimate_utm_epsg(centroid_wgs84.x, centroid_wgs84.y)
    gdf_proj = gdf.to_crs(epsg=epsg)

    area_km2 = float(gdf_proj.geometry.area.sum() / 1e6)
    perimeter_km = float(gdf_proj.geometry.length.sum() / 1e3)

    return GeospatialMetrics(
        area_km2=area_km2,
        perimeter_km=perimeter_km,
        centroid_lon=float(centroid_wgs84.x),
        centroid_lat=float(centroid_wgs84.y),
        crs_used_for_area=f"EPSG:{epsg}",
        n_polygons=len(gdf),
    )


def compute_iou(pred_mask: np.ndarray, ground_truth_mask: np.ndarray) -> float:
    """IoU against ground truth, when data/cases/<id>/ground_truth/ is populated (none are yet)."""
    intersection = np.logical_and(pred_mask, ground_truth_mask).sum()
    union = np.logical_or(pred_mask, ground_truth_mask).sum()
    return float(intersection / union) if union > 0 else 0.0
