"""Event detection -- the sole event-detection stage.

AOI and event_type are given as input (via the case's metadata) -- this module does not discover
or classify anything. It compares a baseline and event scene, already restricted to the given AOI
(both scenes were fetched for that specific AOI), and returns a raw mask + confidence for the
postprocessing stage to clean up and measure.

Classical baselines only in v0 -- no deep learning yet.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation, label
from skimage.filters import threshold_otsu

from orbitaai.ingestion import Scene
from orbitaai.preprocessing import combined_valid_mask, mndwi, nbr

# dNBR severity reference points (USGS FIREMON convention): >=0.66 ~ high severity burn.
# Used only to put a classical dNBR value on a roughly [0, 1] confidence scale.
DNBR_HIGH_SEVERITY_REF = 0.66

SUPPORTED_EVENT_TYPES = {"floods", "fires"}

# Flood detection parameters (v0 heuristics, set by visual QA on real cases; tune once ground
# truth exists).
MNDWI_WATER_DEFAULT = 0.0          # standard MNDWI water/non-water split (Xu, 2006)
MNDWI_WATER_RANGE = (-0.1, 0.4)    # plausible range for a data-driven water threshold
FLOOD_TILE_M = 1100                # tile size for split-based Otsu
FLOOD_MIN_BIMODAL_TILES = 3
FLOOD_MIN_VALID_FRACTION = 0.05    # below this, the AOI is too cloudy to say anything
FLOOD_MIN_DMNDWI = 0.1             # minimum MNDWI increase vs. baseline to count as new water
PERMANENT_WATER_BUFFER_M = 70
WATER_MAX_BLUE = 0.2               # reflectance; brighter = cloud/snow/sand, not water
WATER_MAX_NIR = 0.2
MNDWI_CONFIDENCE_SCALE = 0.3       # margin above threshold that maps to confidence 1.0
FLOOD_MIN_PATCH_M2 = 60_000        # 0.06 km^2; smaller patches count as incoherent for confidence


@dataclass
class DetectionResult:
    mask: np.ndarray          # boolean array, True = detected event pixel
    confidence: float         # heuristic, roughly in [0, 1]
    method: str               # e.g. "classical_threshold"
    index_name: str           # which index drove the detection (for QA/plots)
    index_array: np.ndarray   # the underlying index/difference raster (for QA/plots)
    threshold: float          # the threshold actually used
    note: str = ""            # how the threshold was chosen, or why nothing was detected


def water_threshold(index: np.ndarray, valid: np.ndarray, tile_px: int) -> tuple[float, str]:
    """Split-based (tiled) Otsu threshold for a water index (after Martinis et al., 2009).

    A single global Otsu split fails when water is a small minority of the scene: on real v0
    flood cases (water < 1% of the AOI) it landed between -0.35 and -0.77, i.e. it separated
    land-cover types, not water from land. Instead, Otsu is computed only on tiles that are
    clearly bimodal (both classes well represented and well separated), and the median of those
    tile thresholds is used. Falls back to the standard MNDWI water threshold of 0 (Xu, 2006)
    when too few bimodal tiles exist.
    """
    h, w = index.shape
    tile_thresholds = []
    for i in range(0, h, tile_px):
        for j in range(0, w, tile_px):
            tile_valid = valid[i:i + tile_px, j:j + tile_px]
            values = index[i:i + tile_px, j:j + tile_px][tile_valid]
            if tile_valid.mean() < 0.5 or values.size < 50 or np.ptp(values) == 0:
                continue
            t = threshold_otsu(values)
            low, high = values[values <= t], values[values > t]
            high_fraction = high.size / values.size
            if (
                0.1 <= high_fraction <= 0.9
                and high.mean() - low.mean() >= 0.3
                and t > -0.3
            ):
                tile_thresholds.append(t)
    if len(tile_thresholds) < FLOOD_MIN_BIMODAL_TILES:
        return MNDWI_WATER_DEFAULT, "fixed"
    t = float(np.clip(np.median(tile_thresholds), *MNDWI_WATER_RANGE))
    return t, f"tiled_otsu({len(tile_thresholds)} tiles)"


def _detect_flood(baseline: Scene, event: Scene, valid: np.ndarray) -> DetectionResult:
    # Snow/ice (SCL=11) has low SWIR reflectance, just like water -- MNDWI confuses the two.
    # A snow-covered baseline (common when the baseline search window reaches into winter)
    # otherwise reads as ~100% "water", making every event scene look like it lost water instead
    # of gained it. Observed on real v0 cases.
    snow = np.isin(baseline["SCL"], [11]) | np.isin(event["SCL"], [11])
    valid = valid & ~snow

    mndwi_baseline = mndwi(baseline)
    mndwi_event = mndwi(event)
    empty = np.zeros_like(valid, dtype=bool)

    valid_fraction = float(valid.mean())
    if valid_fraction < FLOOD_MIN_VALID_FRACTION:
        return DetectionResult(
            empty, 0.0, "classical_threshold", "mndwi", mndwi_event, float("nan"),
            note=f"insufficient clear pixels in AOI ({valid_fraction:.1%})",
        )

    px = event.pixel_size_m
    threshold, threshold_source = water_threshold(mndwi_event, valid, max(int(FLOOD_TILE_M / px), 8))

    # Water is dark in visible and NIR. Bright pixels with high MNDWI are cloud/snow missed by
    # SCL (observed: an undetected cloud in a real case read as ~0.5 km^2 of "new water").
    dark = (event["B02"] < WATER_MAX_BLUE) & (event["B08"] < WATER_MAX_NIR)
    water_event = (mndwi_event > threshold) & dark & valid

    # Permanent water (baseline water or SCL water class), dilated to absorb shoreline and
    # river-width jitter between dates. Without this, sea turbidity changes on a coastal AOI
    # read as tens of km^2 of "new" water.
    permanent = (mndwi_baseline > threshold) | (baseline["SCL"] == 6)
    permanent = binary_dilation(permanent, iterations=max(round(PERMANENT_WATER_BUFFER_M / px), 1))

    # Require a real increase against the baseline, not just an above-threshold event value.
    increased = (mndwi_event - mndwi_baseline) > FLOOD_MIN_DMNDWI
    new_flood = water_event & ~permanent & increased

    if new_flood.any():
        margin = mndwi_event[new_flood].mean() - threshold
        spectral = float(np.clip(margin / MNDWI_CONFIDENCE_SCALE, 0.0, 1.0))
        # Spatial coherence: share of new-water pixels in contiguous patches. Scattered isolated
        # pixels (mixed shoreline pixels, residual noise) are not evidence of a flood.
        labels, _ = label(new_flood)
        patch_sizes = np.bincount(labels.ravel())
        patch_sizes[0] = 0
        coherent = patch_sizes[labels] * px * px >= FLOOD_MIN_PATCH_M2
        coherence = float(coherent[new_flood].mean())
        confidence = spectral * coherence
    else:
        confidence = 0.0

    return DetectionResult(
        new_flood, confidence, "classical_threshold", "mndwi", mndwi_event, threshold,
        note=f"threshold={threshold_source}",
    )


def _detect_fire(baseline: Scene, event: Scene, valid: np.ndarray) -> DetectionResult:
    nbr_baseline = nbr(baseline)
    nbr_event = nbr(event)
    dnbr = nbr_baseline - nbr_event  # positive where burn severity increased

    # Water (SCL=6) and snow/ice (SCL=11) can't burn -- seasonal snowmelt between baseline and
    # event dates otherwise mimics a dNBR burn signature (observed in v0 visual QA).
    not_burnable = np.isin(baseline["SCL"], [6, 11]) | np.isin(event["SCL"], [6, 11])
    valid = valid & ~not_burnable

    valid_dnbr_vals = dnbr[valid]
    if valid_dnbr_vals.size < 100 or np.allclose(valid_dnbr_vals, valid_dnbr_vals[0]):
        empty = np.zeros_like(valid, dtype=bool)
        return DetectionResult(empty, 0.0, "classical_threshold", "dnbr", dnbr, float("nan"))

    threshold = float(threshold_otsu(valid_dnbr_vals))
    # Guard against Otsu picking a threshold in the negative/unburned range on a noisy scene.
    threshold = max(threshold, 0.1)
    burned = (dnbr > threshold) & valid

    if burned.any():
        confidence = float(np.clip(dnbr[burned].mean() / DNBR_HIGH_SEVERITY_REF, 0.0, 1.0))
    else:
        confidence = 0.0

    return DetectionResult(burned, confidence, "classical_threshold", "dnbr", dnbr, threshold)


def detect(event_type: str, baseline: Scene, event: Scene) -> DetectionResult:
    """Detector(aoi, event_type, baseline_scene, event_scene) -> {mask, confidence}.

    The AOI itself isn't a separate parameter here -- baseline/event are already scoped to the
    case's AOI by the ingestion stage, so detection just operates on the arrays it's given.
    """
    if event_type not in SUPPORTED_EVENT_TYPES:
        raise ValueError(
            f"event_type={event_type!r} not supported in v0 (Sentinel-2 only). "
            f"Supported: {sorted(SUPPORTED_EVENT_TYPES)}"
        )

    valid = combined_valid_mask(baseline, event)

    if event_type == "floods":
        return _detect_flood(baseline, event, valid)
    return _detect_fire(baseline, event, valid)
