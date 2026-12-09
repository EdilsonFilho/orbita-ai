"""Fetch Sentinel-2 baseline + event scenes for cases in data/cases/, via the Copernicus Data
Space Ecosystem's Sentinel Hub API (Catalog + Process). v0 is Sentinel-2 only
(Sentinel-1 deferred).

Auth: reads CDSE_CLIENT_ID / CDSE_CLIENT_SECRET from .env (OAuth2 client-credentials grant).

Usage:
    source .venv/bin/activate
    python scripts/fetch_case_imagery.py --case wildfire-in-argentina-activation-1010  # one case
    python scripts/fetch_case_imagery.py --all-train                                   # all train cases
"""

import argparse
import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests
from dateutil.parser import isoparse
from dotenv import load_dotenv

CASES_DIR = Path(__file__).resolve().parent.parent / "data" / "cases"
TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
CATALOG_URL = "https://sh.dataspace.copernicus.eu/api/v1/catalog/1.0.0/search"
PROCESS_URL = "https://sh.dataspace.copernicus.eu/api/v1/process"

COLLECTION = "sentinel-2-l2a"
BBOX_BUFFER_DEG = 0.08  # ~9 km half-width around the activation's center point
OUTPUT_SIZE = 512       # pixels, square output

# Per event-type search windows around activation_date: (days_before, days_after) for the EVENT
# scene, and (days_before_min, days_before_max) for the BASELINE scene.
EVENT_WINDOWS = {
    "floods": (3, 7),
    "fires": (0, 30),
}
DEFAULT_EVENT_WINDOW = (5, 15)
BASELINE_WINDOW = (90, 10)  # search from 90 days before down to 10 days before activation_date

EVALSCRIPT = """
//VERSION=3
function setup() {
  return {
    input: [{
      bands: ["B02","B03","B04","B08","B11","B12","SCL"],
      units: ["REFLECTANCE","REFLECTANCE","REFLECTANCE","REFLECTANCE","REFLECTANCE","REFLECTANCE","DN"]
    }],
    output: { bands: 7, sampleType: "FLOAT32" }
  };
}
function evaluatePixel(sample) {
  return [sample.B02, sample.B03, sample.B04, sample.B08, sample.B11, sample.B12, sample.SCL];
}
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


def bbox_for(lat: float, lon: float, buffer_deg: float = BBOX_BUFFER_DEG) -> list[float]:
    return [lon - buffer_deg, lat - buffer_deg, lon + buffer_deg, lat + buffer_deg]


def search_best_scene(token: str, bbox: list[float], start: datetime, end: datetime) -> dict | None:
    """Return the lowest-cloud-cover scene (as a STAC feature dict) in [start, end], or None."""
    body = {
        "collections": [COLLECTION],
        "datetime": f"{start.isoformat()}/{end.isoformat()}",
        "bbox": bbox,
        "limit": 100,
    }
    resp = requests.post(
        CATALOG_URL, json=body, headers={"Authorization": f"Bearer {token}"}, timeout=30
    )
    resp.raise_for_status()
    features = resp.json().get("features", [])
    if not features:
        return None
    return min(features, key=lambda f: f["properties"].get("eo:cloud_cover", 100))


def download_geotiff(token: str, bbox: list[float], scene_datetime: str, out_path: Path) -> None:
    """Download a multi-band GeoTIFF for the exact scene via the Process API, pinned to a
    tight time window around the chosen scene's acquisition datetime."""
    dt = isoparse(scene_datetime)
    window_start = (dt - timedelta(hours=6)).isoformat()
    window_end = (dt + timedelta(hours=6)).isoformat()

    body = {
        "input": {
            "bounds": {
                "bbox": bbox,
                "properties": {"crs": "http://www.opengis.net/def/crs/EPSG/0/4326"},
            },
            "data": [
                {
                    "type": COLLECTION,
                    "dataFilter": {
                        "timeRange": {"from": window_start, "to": window_end},
                        "mosaickingOrder": "leastCC",
                    },
                }
            ],
        },
        "output": {
            "width": OUTPUT_SIZE,
            "height": OUTPUT_SIZE,
            "responses": [{"identifier": "default", "format": {"type": "image/tiff"}}],
        },
        "evalscript": EVALSCRIPT,
    }
    resp = requests.post(
        PROCESS_URL, json=body, headers={"Authorization": f"Bearer {token}"}, timeout=60
    )
    resp.raise_for_status()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(resp.content)


def fetch_for_case(token: str, case_dir: Path, dry_run: bool = False) -> bool:
    meta_path = case_dir / "metadata.json"
    meta = json.loads(meta_path.read_text())

    if meta.get("satellite"):
        print(f"[skip] {meta['case_id']}: already has imagery recorded")
        return False

    event_type = meta.get("event_type")
    if event_type not in EVENT_WINDOWS and event_type != "fires" and event_type != "floods":
        print(f"[skip] {meta['case_id']}: event_type={event_type!r} not yet supported for S2-only v0")
        return False

    lat, lon = meta["center_lat"], meta["center_lon"]
    bbox = bbox_for(lat, lon)
    activation_date = datetime.fromisoformat(meta["activation_date"]).replace(tzinfo=timezone.utc)

    before, after = EVENT_WINDOWS.get(event_type, DEFAULT_EVENT_WINDOW)
    event_start = activation_date - timedelta(days=before)
    event_end = activation_date + timedelta(days=after)
    event_scene = search_best_scene(token, bbox, event_start, event_end)

    base_max, base_min = BASELINE_WINDOW
    baseline_start = activation_date - timedelta(days=base_max)
    baseline_end = activation_date - timedelta(days=base_min)
    baseline_scene = search_best_scene(token, bbox, baseline_start, baseline_end)

    if not event_scene or not baseline_scene:
        print(
            f"[warn] {meta['case_id']}: missing scene(s) "
            f"(event={'ok' if event_scene else 'NONE'}, baseline={'ok' if baseline_scene else 'NONE'})"
        )
        return False

    event_cc = event_scene["properties"].get("eo:cloud_cover")
    baseline_cc = baseline_scene["properties"].get("eo:cloud_cover")
    print(
        f"[found] {meta['case_id']}: event {event_scene['properties']['datetime']} "
        f"(cc={event_cc}%), baseline {baseline_scene['properties']['datetime']} (cc={baseline_cc}%)"
    )

    if dry_run:
        return True

    event_file = "event_s2.tif"
    baseline_file = "baseline_s2.tif"
    download_geotiff(token, bbox, event_scene["properties"]["datetime"], case_dir / "event" / event_file)
    download_geotiff(
        token, bbox, baseline_scene["properties"]["datetime"], case_dir / "baseline" / baseline_file
    )

    meta["satellite"] = "Sentinel-2"
    meta["sensor_mode"] = "L2A (bands: B02,B03,B04,B08,B11,B12,SCL)"
    meta["bbox"] = bbox
    meta["event"]["files"] = [event_file]
    meta["event"]["notes"] = f"Fetched via CDSE Sentinel Hub. Cloud cover {event_cc}%."
    meta["baseline"]["files"] = [baseline_file]
    meta["baseline"]["dates"] = [baseline_scene["properties"]["datetime"]]
    meta["baseline"]["notes"] = f"Fetched via CDSE Sentinel Hub. Cloud cover {baseline_cc}%."
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--case", help="Fetch imagery for a single case_id")
    group.add_argument("--all-train", action="store_true", help="Fetch imagery for all train-split cases")
    parser.add_argument("--dry-run", action="store_true", help="Search only, do not download")
    args = parser.parse_args()

    load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env")
    token = get_token(os.environ["CDSE_CLIENT_ID"], os.environ["CDSE_CLIENT_SECRET"])

    if args.case:
        case_dirs = [CASES_DIR / args.case]
    else:
        case_dirs = []
        for d in sorted(CASES_DIR.iterdir()):
            meta_path = d / "metadata.json"
            if meta_path.exists() and json.loads(meta_path.read_text()).get("split") == "train":
                case_dirs.append(d)

    done = 0
    for case_dir in case_dirs:
        try:
            if fetch_for_case(token, case_dir, dry_run=args.dry_run):
                done += 1
        except requests.HTTPError as e:
            print(f"[error] {case_dir.name}: {e} -- {e.response.text[:300]}")
        time.sleep(1)  # be polite to the API

    print(f"\nDone: {done}/{len(case_dirs)} cases processed.")


if __name__ == "__main__":
    main()
