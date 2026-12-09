"""Preprocessing (v0) -- cloud masking and spectral indices.

Operates on orbitaai.ingestion.Scene objects (already-loaded baseline/event rasters). Bands are
Sentinel-2 L2A reflectance (already atmospherically corrected, values in [0, 1]) except SCL,
which is a class-code layer (DN).
"""

from __future__ import annotations

import numpy as np

from orbitaai.ingestion import Scene

# Sentinel-2 SCL classes considered unusable for detection: no-data, saturated/defective,
# cloud shadow, cloud medium/high probability, thin cirrus.
SCL_INVALID_CLASSES = {0, 1, 3, 8, 9, 10}


def valid_mask(scene: Scene) -> np.ndarray:
    """Boolean array, True where the pixel is not cloud/shadow/no-data per SCL."""
    scl = scene["SCL"]
    invalid = np.isin(scl, list(SCL_INVALID_CLASSES))
    return ~invalid


def _safe_normalized_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    denom = a + b
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.where(denom != 0, (a - b) / denom, 0.0)
    return result.astype(np.float32)


def ndwi(scene: Scene) -> np.ndarray:
    """McFeeters NDWI = (Green - NIR) / (Green + NIR). Higher = more water-like."""
    return _safe_normalized_diff(scene["B03"], scene["B08"])


def mndwi(scene: Scene) -> np.ndarray:
    """Modified NDWI = (Green - SWIR1) / (Green + SWIR1). More robust than NDWI for
    distinguishing water from built-up/shadow -- preferred for flood mapping."""
    return _safe_normalized_diff(scene["B03"], scene["B11"])


def nbr(scene: Scene) -> np.ndarray:
    """Normalized Burn Ratio = (NIR - SWIR2) / (NIR + SWIR2). Lower after fire."""
    return _safe_normalized_diff(scene["B08"], scene["B12"])


def ndvi(scene: Scene) -> np.ndarray:
    """NDVI = (NIR - Red) / (NIR + Red)."""
    return _safe_normalized_diff(scene["B08"], scene["B04"])


def combined_valid_mask(baseline: Scene, event: Scene) -> np.ndarray:
    """Pixels usable in BOTH scenes -- required before any baseline-vs-event comparison."""
    return valid_mask(baseline) & valid_mask(event)
