"""Scene ingestion (v0) -- SceneSource.

Serves scenes from the local case bank at data/cases/. AOI + event_type + occurrence_date are
already known (input), not discovered -- this module's only job is handing loaded rasters +
metadata to the detection stage (orbitaai.detection).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio

CASES_DIR = Path(__file__).resolve().parent.parent / "data" / "cases"

# Band order baked into every GeoTIFF fetched by scripts/fetch_case_imagery.py.
BAND_NAMES = ["B02", "B03", "B04", "B08", "B11", "B12", "SCL"]
# Integer GeoTIFFs store reflectance x 10000 (SCL stays as class codes). Float GeoTIFFs (older
# fetches) already hold reflectance in [0, 1].
DEFAULT_REFLECTANCE_SCALE = 10000


@dataclass
class Scene:
    """A single loaded raster (baseline or event) with named-band access."""

    bands: dict[str, np.ndarray]
    transform: object
    crs: object
    bbox: list[float]
    path: Path

    def __getitem__(self, band_name: str) -> np.ndarray:
        return self.bands[band_name]

    @property
    def pixel_size_m(self) -> float:
        """Side of a square with the same ground area as one pixel, in meters (for size-based
        parameters). Geographic-CRS pixels are not square on the ground, hence the mean."""
        res_x, res_y = abs(self.transform.a), abs(self.transform.e)
        if self.crs is not None and self.crs.is_geographic:
            height = self.bands[BAND_NAMES[0]].shape[0]
            lat = self.transform.f + self.transform.e * height / 2
            x_m = res_x * 111_320 * float(np.cos(np.radians(lat)))
            y_m = res_y * 110_574
            return float(np.sqrt(x_m * y_m))
        return float(np.sqrt(res_x * res_y))


class CaseNotFoundError(Exception):
    pass


class CaseNotReadyError(Exception):
    """Raised when a case is missing imagery or metadata needed to build a Scene."""


def _load_metadata(case_id: str) -> dict:
    meta_path = CASES_DIR / case_id / "metadata.json"
    if not meta_path.exists():
        raise CaseNotFoundError(f"No case '{case_id}' under {CASES_DIR}")
    return json.loads(meta_path.read_text())


def get_case_metadata(case_id: str) -> dict:
    """Full metadata.json content for a case (AOI/event_type/date/imagery_quality/etc.)."""
    return _load_metadata(case_id)


def _load_scene(case_id: str, subdir: str, files: list[str], bbox: list[float] | None,
                reflectance_scale: float = DEFAULT_REFLECTANCE_SCALE) -> Scene:
    if not files:
        raise CaseNotReadyError(
            f"Case '{case_id}' has no {subdir} file recorded in metadata.json -- "
            f"run scripts/fetch_case_imagery.py first."
        )
    path = CASES_DIR / case_id / subdir / files[0]
    if not path.exists():
        raise CaseNotReadyError(f"Case '{case_id}' metadata references missing file: {path}")

    with rasterio.open(path) as src:
        arr = src.read()
        transform = src.transform
        crs = src.crs

    if arr.shape[0] != len(BAND_NAMES):
        raise CaseNotReadyError(
            f"Case '{case_id}' {subdir} raster has {arr.shape[0]} bands, expected "
            f"{len(BAND_NAMES)} ({BAND_NAMES}). Was it fetched by a different script version?"
        )
    if np.issubdtype(arr.dtype, np.integer):
        bands = {
            name: arr[i] if name == "SCL" else (arr[i] / reflectance_scale).astype(np.float32)
            for i, name in enumerate(BAND_NAMES)
        }
    else:
        bands = {name: arr[i] for i, name in enumerate(BAND_NAMES)}
    return Scene(bands=bands, transform=transform, crs=crs, bbox=bbox, path=path)


def get_baseline(case_id: str) -> Scene:
    meta = _load_metadata(case_id)
    return _load_scene(case_id, "baseline", meta["baseline"]["files"], meta.get("bbox"),
                       meta.get("reflectance_scale", DEFAULT_REFLECTANCE_SCALE))


def get_event_scene(case_id: str) -> Scene:
    meta = _load_metadata(case_id)
    return _load_scene(case_id, "event", meta["event"]["files"], meta.get("bbox"),
                       meta.get("reflectance_scale", DEFAULT_REFLECTANCE_SCALE))


def list_cases(split: str | None = None, usable_only: bool = True) -> list[str]:
    """List case_ids under data/cases/, optionally filtered by split and imagery usability.

    usable_only=True (default) excludes cases flagged imagery_quality.usable_for_v0_optical=False
    or cases with no imagery fetched yet -- see data/cases/README.md.
    """
    case_ids = []
    for meta_path in sorted(CASES_DIR.glob("*/metadata.json")):
        meta = json.loads(meta_path.read_text())
        if split is not None and meta.get("split") != split:
            continue
        if usable_only:
            iq = meta.get("imagery_quality")
            if not iq or not iq.get("usable_for_v0_optical"):
                continue
        case_ids.append(meta["case_id"])
    return case_ids
