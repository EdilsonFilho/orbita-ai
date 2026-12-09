"""Fetch Sentinel-2 baseline + event scenes for cases in data/cases/, via the Copernicus Data
Space Ecosystem's Sentinel Hub API (Catalog + Process). v0 is Sentinel-2 only
(Sentinel-1 deferred).

Scene selection is based on cloud cover measured *inside the AOI* (from the L2A SCL layer, via a
cheap low-resolution probe per candidate date), not on the catalog's tile-level cloud cover,
which can say 5% for a tile whose small AOI is entirely clouded.

- Event scene:    earliest date in the event window with AOI invalid fraction <= EVENT_MAX_INVALID
                  (fallback: the date with the lowest invalid fraction).
- Baseline scene: latest date in the baseline window with AOI invalid fraction <=
                  BASELINE_MAX_INVALID (fallback: lowest invalid fraction).

Output: one GeoTIFF per scene in the local UTM zone at 20 m (native resolution of the SWIR bands
that drive MNDWI/NBR), square pixels, UINT16 reflectance x 10000 for B02..B12 + SCL class codes.

Auth: reads CDSE_CLIENT_ID / CDSE_CLIENT_SECRET from .env (OAuth2 client-credentials grant).

Usage:
    source .venv/bin/activate
    python scripts/fetch_case_imagery.py --case wildfire-in-argentina-activation-1010  # one case
    python scripts/fetch_case_imagery.py --all-train                                   # all train cases
    python scripts/fetch_case_imagery.py --all-train --force     # re-fetch cases that have imagery
    python scripts/fetch_case_imagery.py --all-train --dry-run   # select scenes, do not download
"""

import argparse
import io
import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import rasterio
import requests
from dateutil.parser import isoparse
from dotenv import load_dotenv
from pyproj import Transformer

CASES_DIR = Path(__file__).resolve().parent.parent / "data" / "cases"
TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
CATALOG_URL = "https://sh.dataspace.copernicus.eu/api/v1/catalog/1.0.0/search"
PROCESS_URL = "https://sh.dataspace.copernicus.eu/api/v1/process"

COLLECTION = "sentinel-2-l2a"
AOI_HALF_WIDTH_M = 9000   # AOI = 18 km x 18 km square around the activation's center point
RESOLUTION_M = 20         # native resolution of B11/B12/SCL
PROBE_RESOLUTION_M = 200  # SCL-only probe used to measure AOI cloud cover per candidate date
REFLECTANCE_SCALE = 10000

# Per event-type search windows around activation_date: (days_before, days_after) for the EVENT
# scene, and (days_before_max, days_before_min) for the BASELINE scene.
EVENT_WINDOWS = {
    "floods": (3, 7),
    "fires": (0, 30),
}
BASELINE_WINDOW = (90, 10)  # search from 90 days before down to 10 days before activation_date

# SCL classes that make a pixel unusable: no-data, saturated/defective, cloud shadow, cloud
# medium/high probability, thin cirrus, snow/ice. Must match orbitaai.preprocessing (+ snow).
SCL_INVALID = [0, 1, 3, 8, 9, 10, 11]
EVENT_MAX_INVALID = 0.30
BASELINE_MAX_INVALID = 0.10

BANDS = ["B02", "B03", "B04", "B08", "B11", "B12", "SCL"]

EVALSCRIPT = f"""
//VERSION=3
function setup() {{
  return {{
    input: [{{bands: {json.dumps(BANDS)}, units: ["REFLECTANCE","REFLECTANCE","REFLECTANCE",
             "REFLECTANCE","REFLECTANCE","REFLECTANCE","DN"]}}],
    output: {{ bands: 7, sampleType: "UINT16" }}
  }};
}}
function evaluatePixel(s) {{
  var k = {REFLECTANCE_SCALE};
  return [s.B02*k, s.B03*k, s.B04*k, s.B08*k, s.B11*k, s.B12*k, s.SCL];
}}
"""

PROBE_EVALSCRIPT = """
//VERSION=3
function setup() {
  return {input: [{bands: ["SCL"], units: "DN"}], output: {bands: 1, sampleType: "UINT8"}};
}
function evaluatePixel(s) { return [s.SCL]; }
"""


def get_token(client_id: str, client_secret: str) -> str:
    resp = requests.post(
        TOKEN_URL,
        data={
            "grant_type": "client_credentials",
            "client_id": client_id,
            "client_secret": client_secret,
        },
        timeout=20,
    )
    resp.raise_for_status()
    return resp.json()["access_token"]


def utm_epsg(lon: float, lat: float) -> int:
    zone = int((lon + 180) // 6) + 1
    return (32600 if lat >= 0 else 32700) + zone


def aoi_for(lat: float, lon: float) -> dict:
    """Square AOI in the local UTM zone, snapped to the 20 m grid, plus its WGS84 bbox."""
    epsg = utm_epsg(lon, lat)
    to_utm = Transformer.from_crs(4326, epsg, always_xy=True)
    to_wgs = Transformer.from_crs(epsg, 4326, always_xy=True)
    x, y = to_utm.transform(lon, lat)
    x, y = round(x / RESOLUTION_M) * RESOLUTION_M, round(y / RESOLUTION_M) * RESOLUTION_M
    bbox_utm = [x - AOI_HALF_WIDTH_M, y - AOI_HALF_WIDTH_M, x + AOI_HALF_WIDTH_M, y + AOI_HALF_WIDTH_M]
    bbox_wgs84 = list(to_wgs.transform_bounds(*bbox_utm))
    return {"epsg": epsg, "bbox_utm": bbox_utm, "bbox_wgs84": bbox_wgs84}


def search_dates(token: str, bbox_wgs84: list[float], start: datetime, end: datetime) -> list[dict]:
    """Catalog search; returns one entry per acquisition day (min tile cloud cover that day)."""
    body = {
        "collections": [COLLECTION],
        "datetime": f"{start.isoformat()}/{end.isoformat()}",
        "bbox": bbox_wgs84,
        "limit": 100,
    }
    resp = requests.post(
        CATALOG_URL, json=body, headers={"Authorization": f"Bearer {token}"}, timeout=30
    )
    resp.raise_for_status()
    by_day: dict[str, dict] = {}
    for f in resp.json().get("features", []):
        dt = f["properties"]["datetime"]
        cc = f["properties"].get("eo:cloud_cover", 100.0)
        day = dt[:10]
        if day not in by_day or cc < by_day[day]["tile_cloud_cover_pct"]:
            by_day[day] = {"datetime": dt, "tile_cloud_cover_pct": cc}
    return [by_day[d] for d in sorted(by_day)]


def _process_request(token: str, aoi: dict, scene_datetime: str, evalscript: str,
                     resolution_m: float) -> bytes:
    """Process API request for one acquisition day over the AOI, in the AOI's UTM CRS."""
    dt = isoparse(scene_datetime)
    body = {
        "input": {
            "bounds": {
                "bbox": aoi["bbox_utm"],
                "properties": {"crs": f"http://www.opengis.net/def/crs/EPSG/0/{aoi['epsg']}"},
            },
            "data": [
                {
                    "type": COLLECTION,
                    "dataFilter": {
                        "timeRange": {
                            "from": (dt - timedelta(hours=6)).isoformat(),
                            "to": (dt + timedelta(hours=6)).isoformat(),
                        },
                        "mosaickingOrder": "leastCC",
                    },
                }
            ],
        },
        "output": {
            "resx": resolution_m,
            "resy": resolution_m,
            "responses": [{"identifier": "default", "format": {"type": "image/tiff"}}],
        },
        "evalscript": evalscript,
    }
    resp = requests.post(
        PROCESS_URL, json=body, headers={"Authorization": f"Bearer {token}"}, timeout=120
    )
    resp.raise_for_status()
    return resp.content


def aoi_invalid_fraction(token: str, aoi: dict, scene_datetime: str) -> float:
    """Fraction of the AOI that is cloud/shadow/cirrus/snow/no-data on that date (SCL probe)."""
    content = _process_request(token, aoi, scene_datetime, PROBE_EVALSCRIPT, PROBE_RESOLUTION_M)
    with rasterio.open(io.BytesIO(content)) as src:
        scl = src.read(1)
    return float(np.isin(scl, SCL_INVALID).mean())


def select_scene(token: str, aoi: dict, start: datetime, end: datetime, max_invalid: float,
                 prefer: str) -> dict | None:
    """Probe every acquisition day in [start, end] and pick one per the policy in the module
    docstring. prefer='earliest' (event) or 'latest' (baseline)."""
    candidates = search_dates(token, aoi["bbox_wgs84"], start, end)
    for c in candidates:
        c["aoi_invalid_fraction"] = aoi_invalid_fraction(token, aoi, c["datetime"])
        time.sleep(0.3)
    if not candidates:
        return None
    ok = [c for c in candidates if c["aoi_invalid_fraction"] <= max_invalid]
    if ok:
        chosen = ok[0] if prefer == "earliest" else ok[-1]
    else:
        chosen = min(candidates, key=lambda c: c["aoi_invalid_fraction"])
    chosen["n_candidates"] = len(candidates)
    return chosen


def fetch_for_case(token: str, case_dir: Path, dry_run: bool = False, force: bool = False) -> bool:
    meta_path = case_dir / "metadata.json"
    meta = json.loads(meta_path.read_text())

    if meta.get("satellite") and not force:
        print(f"[skip] {meta['case_id']}: already has imagery recorded (use --force to re-fetch)")
        return False

    event_type = meta.get("event_type")
    if event_type not in EVENT_WINDOWS:
        print(f"[skip] {meta['case_id']}: event_type={event_type!r} not yet supported for S2-only v0")
        return False

    aoi = aoi_for(meta["center_lat"], meta["center_lon"])
    activation_date = datetime.fromisoformat(meta["activation_date"]).replace(tzinfo=timezone.utc)

    before, after = EVENT_WINDOWS[event_type]
    event = select_scene(
        token, aoi, activation_date - timedelta(days=before), activation_date + timedelta(days=after),
        EVENT_MAX_INVALID, prefer="earliest",
    )
    base_max, base_min = BASELINE_WINDOW
    baseline = select_scene(
        token, aoi, activation_date - timedelta(days=base_max),
        activation_date - timedelta(days=base_min), BASELINE_MAX_INVALID, prefer="latest",
    )

    if not event or not baseline:
        print(
            f"[warn] {meta['case_id']}: missing scene(s) "
            f"(event={'ok' if event else 'NONE'}, baseline={'ok' if baseline else 'NONE'})"
        )
        return False

    event_days = (isoparse(event["datetime"]) - activation_date).days
    usable = event["aoi_invalid_fraction"] <= EVENT_MAX_INVALID
    print(
        f"[found] {meta['case_id']}: event {event['datetime'][:10]} ({event_days:+d} d, "
        f"AOI invalid {event['aoi_invalid_fraction']:.0%}, tile cc {event['tile_cloud_cover_pct']:.0f}%, "
        f"{event['n_candidates']} dates) | baseline {baseline['datetime'][:10]} "
        f"(AOI invalid {baseline['aoi_invalid_fraction']:.0%}) | usable={usable}"
    )

    if dry_run:
        return True

    event_file, baseline_file = "event_s2.tif", "baseline_s2.tif"
    for scene, sub, fname in ((event, "event", event_file), (baseline, "baseline", baseline_file)):
        out = case_dir / sub / fname
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(_process_request(token, aoi, scene["datetime"], EVALSCRIPT, RESOLUTION_M))

    meta["satellite"] = "Sentinel-2"
    meta["sensor_mode"] = "L2A (bands: B02,B03,B04,B08,B11,B12,SCL)"
    meta["crs"] = f"EPSG:{aoi['epsg']}"
    meta["resolution_m"] = RESOLUTION_M
    meta["reflectance_scale"] = REFLECTANCE_SCALE
    meta["bbox"] = aoi["bbox_wgs84"]
    meta["bbox_utm"] = aoi["bbox_utm"]
    meta["event"]["files"] = [event_file]
    meta["event"]["acquired"] = event["datetime"]
    meta["event"]["days_after_activation"] = event_days
    meta["event"]["notes"] = "Fetched via CDSE Sentinel Hub (AOI-level cloud selection)."
    meta["baseline"]["files"] = [baseline_file]
    meta["baseline"]["dates"] = [baseline["datetime"]]
    meta["baseline"]["notes"] = "Fetched via CDSE Sentinel Hub (AOI-level cloud selection)."
    meta["imagery_quality"] = {
        "event_aoi_invalid_pct": round(100 * event["aoi_invalid_fraction"], 2),
        "baseline_aoi_invalid_pct": round(100 * baseline["aoi_invalid_fraction"], 2),
        "event_tile_cloud_cover_pct": event["tile_cloud_cover_pct"],
        "baseline_tile_cloud_cover_pct": baseline["tile_cloud_cover_pct"],
        "event_candidate_dates": event["n_candidates"],
        "usable_for_v0_optical": usable,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--case", help="Fetch imagery for a single case_id")
    group.add_argument("--all-train", action="store_true", help="Fetch imagery for all train-split cases")
    parser.add_argument("--dry-run", action="store_true", help="Select scenes only, do not download")
    parser.add_argument("--force", action="store_true", help="Re-fetch cases that already have imagery")
    args = parser.parse_args()

    load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env")
    token = get_token(os.environ["CDSE_CLIENT_ID"], os.environ["CDSE_CLIENT_SECRET"])
    token_time = time.time()

    if args.case:
        case_dirs = [CASES_DIR / args.case]
    else:
        case_dirs = []
        for d in sorted(p for p in CASES_DIR.iterdir() if p.is_dir()):
            meta_path = d / "metadata.json"
            if meta_path.exists() and json.loads(meta_path.read_text()).get("split") == "train":
                case_dirs.append(d)

    done = 0
    for case_dir in case_dirs:
        if time.time() - token_time > 240:  # CDSE tokens expire after ~10 min
            token = get_token(os.environ["CDSE_CLIENT_ID"], os.environ["CDSE_CLIENT_SECRET"])
            token_time = time.time()
        try:
            if fetch_for_case(token, case_dir, dry_run=args.dry_run, force=args.force):
                done += 1
        except requests.HTTPError as e:
            print(f"[error] {case_dir.name}: {e} -- {e.response.text[:300]}")
        time.sleep(1)  # be polite to the API

    print(f"\nDone: {done}/{len(case_dirs)} cases processed.")


if __name__ == "__main__":
    main()
