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
from skimage.filters import threshold_otsu

from orbitaai.ingestion import Scene
from orbitaai.preprocessing import combined_valid_mask, mndwi, nbr

# dNBR severity reference points (USGS FIREMON convention): >=0.66 ~ high severity burn.
# Used only to put a classical dNBR value on a roughly [0, 1] confidence scale.
DNBR_HIGH_SEVERITY_REF = 0.66

SUPPORTED_EVENT_TYPES = {"floods", "fires"}


@dataclass
class DetectionResult:
    mask: np.ndarray          # boolean array, True = detected event pixel
    confidence: float         # heuristic, roughly in [0, 1]
    method: str               # e.g. "classical_threshold"
    index_name: str           # which index drove the detection (for QA/plots)
    index_array: np.ndarray   # the underlying index/difference raster (for QA/plots)
    threshold: float          # the Otsu threshold actually used


def _detect_flood(baseline: Scene, event: Scene, valid: np.ndarray) -> DetectionResult:
    # Snow/ice (SCL=11) has low SWIR reflectance, just like water -- MNDWI confuses the two.
    # A snow-covered baseline (common when the baseline search window reaches into winter)
    # otherwise reads as ~100% "water", making every event scene look like it lost water instead
    # of gained it. Observed on real v0 cases.
    snow = np.isin(baseline["SCL"], [11]) | np.isin(event["SCL"], [11])
    valid = valid & ~snow

    mndwi_baseline = mndwi(baseline)
    mndwi_event = mndwi(event)

    # Otsu needs a 1D sample of valid pixels; skip (return empty) if too few to threshold.
    valid_event_vals = mndwi_event[valid]
    if valid_event_vals.size < 100 or np.allclose(valid_event_vals, valid_event_vals[0]):
        empty = np.zeros_like(valid, dtype=bool)
        return DetectionResult(empty, 0.0, "classical_threshold", "mndwi", mndwi_event, float("nan"))

    threshold = float(threshold_otsu(valid_event_vals))
    water_event = (mndwi_event > threshold) & valid
    water_baseline = (mndwi_baseline > threshold) & valid
    new_flood = water_event & ~water_baseline

    if new_flood.any():
        margin = mndwi_event[new_flood].mean() - threshold
        confidence = float(np.clip(margin / max(1.0 - threshold, 1e-6), 0.0, 1.0))
    else:
        confidence = 0.0

    return DetectionResult(new_flood, confidence, "classical_threshold", "mndwi", mndwi_event, threshold)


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
