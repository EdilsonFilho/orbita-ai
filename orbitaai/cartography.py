"""Cartography -- annotated map (pipeline stage 7).

No external basemap tile dependency by design (no network calls needed to render) -- the event
scene's own true-color composite is the background, matching the ISTOP-style product in Figure 1
of the abstract (satellite image + anomaly outline + legend).
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
from rasterio.transform import array_bounds

from orbitaai.ingestion import Scene


def _percentile_stretch(band: np.ndarray, low: float = 2, high: float = 98) -> np.ndarray:
    lo, hi = np.nanpercentile(band, [low, high])
    if hi <= lo:
        return np.zeros_like(band, dtype=np.float32)
    stretched = (band - lo) / (hi - lo)
    return np.clip(stretched, 0, 1).astype(np.float32)


def true_color_rgb(scene: Scene) -> np.ndarray:
    rgb = np.dstack([scene["B04"], scene["B03"], scene["B02"]])
    return np.dstack([_percentile_stretch(rgb[:, :, i]) for i in range(3)])


def render_map(
    event_scene: Scene,
    detection_gdf: gpd.GeoDataFrame,
    title: str,
    out_path: Path,
    event_label: str = "Detected anomaly",
) -> Path:
    height, width = event_scene["B04"].shape
    left, bottom, right, top = array_bounds(height, width, event_scene.transform)

    fig, ax = plt.subplots(figsize=(8, 8), dpi=150)
    ax.imshow(true_color_rgb(event_scene), extent=(left, right, bottom, top), origin="upper")

    if not detection_gdf.empty:
        detection_gdf.boundary.plot(ax=ax, color="#ff3b30", linewidth=2)

    ax.set_title(title, fontsize=12, fontweight="bold")
    if event_scene.crs is not None and event_scene.crs.is_projected:
        epsg = event_scene.crs.to_epsg()
        ax.set_xlabel(f"Easting (m, EPSG:{epsg})")
        ax.set_ylabel("Northing (m)")
    else:
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
    ax.ticklabel_format(useOffset=False, style="plain")

    if not detection_gdf.empty:
        handles = [plt.Line2D([0], [0], color="#ff3b30", lw=2, label=event_label)]
        ax.legend(handles=handles, loc="lower right", framealpha=0.9)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
