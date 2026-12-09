"""Postprocessing & metrics -- denoise, vectorize, geospatial metrics.

Single source of truth for all numeric metrics in the system. The cartography and report
stages must never recompute these -- only read them from here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import rasterio.features
from shapely.geometry import shape
from skimage.morphology import binary_opening, remove_small_objects


# v0 heuristic chosen by visual QA: removes speckle on non-event terrain (rock/snow) and
# shoreline noise on flood cases while keeping small real burn scars (a 0.35 km^2 heath fire).
# 0.05 km^2 already lets noise patches through on flood cases. Revisit once ground truth exists.
MIN_OBJECT_AREA_M2 = 100_000  # 0.1 km^2 (10 ha) minimum mapping unit


def denoise_mask(mask: np.ndarray, pixel_size_m: float,
                 min_object_area_m2: float = MIN_OBJECT_AREA_M2) -> np.ndarray:
    """Morphological opening + small-object removal (pipeline stage 4). The minimum object size
    is an area, so the result does not depend on the raster resolution."""
    opened = binary_opening(mask)
    min_px = max(int(round(min_object_area_m2 / pixel_size_m**2)), 1)
    return remove_small_objects(opened, min_size=min_px)


def polygonize(mask: np.ndarray, transform, crs) -> gpd.GeoDataFrame:
    """Raster mask -> vector polygons (pipeline stage 5), simplified for a clean outline."""
    shapes = rasterio.features.shapes(mask.astype(np.uint8), mask=mask, transform=transform)
    geoms = [shape(geom) for geom, value in shapes if value == 1]
    if not geoms:
        return gpd.GeoDataFrame({"geometry": []}, crs=crs)
    gdf = gpd.GeoDataFrame({"geometry": geoms}, crs=crs)
    # Douglas-Peucker with a tolerance of half a pixel, in the raster's own CRS units.
    gdf["geometry"] = gdf["geometry"].simplify(abs(transform.a) / 2, preserve_topology=True)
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

    centroid_wgs84 = gdf.to_crs(epsg=4326).union_all().centroid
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


def export_products(mask: np.ndarray, gdf: gpd.GeoDataFrame, transform, crs,
                    out_dir: Path) -> dict[str, Path]:
    """Write the operational vector/raster products: binary mask (GeoTIFF), event boundaries as
    GeoJSON (WGS84, per RFC 7946) and Shapefile (native CRS), each polygon with its own area."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "mask_geotiff": out_dir / "mask.tif",
        "geojson": out_dir / "detection.geojson",
        "shapefile": out_dir / "detection.shp",
    }
    with rasterio.open(
        paths["mask_geotiff"], "w", driver="GTiff", height=mask.shape[0], width=mask.shape[1],
        count=1, dtype="uint8", crs=crs, transform=transform, compress="deflate", nodata=None,
    ) as dst:
        dst.write(mask.astype(np.uint8), 1)

    gdf = gdf.copy()
    if not gdf.empty:
        centroid = gdf.to_crs(epsg=4326).union_all().centroid
        epsg = estimate_utm_epsg(centroid.x, centroid.y)
        gdf["area_km2"] = gdf.to_crs(epsg=epsg).geometry.area / 1e6
    gdf.to_crs(epsg=4326).to_file(paths["geojson"], driver="GeoJSON")
    gdf.to_file(paths["shapefile"])
    return paths


def compute_iou(pred_mask: np.ndarray, ground_truth_mask: np.ndarray) -> float:
    """IoU against ground truth, when data/cases/<id>/ground_truth/ is populated (none are yet)."""
    intersection = np.logical_and(pred_mask, ground_truth_mask).sum()
    union = np.logical_or(pred_mask, ground_truth_mask).sum()
    return float(intersection / union) if union > 0 else 0.0
