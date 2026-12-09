"""One-time backfill: populate data/cases/<case_id>/metadata.json from the International
Charter's activations API (only the ~38 most recent activations are reachable).

This script only writes metadata (WHERE/WHEN/WHAT KIND). It does not fetch any satellite
imagery -- that is a separate step (see scripts/fetch_case_imagery.py).

Usage:
    source .venv/bin/activate
    python scripts/backfill_charter_cases.py
"""

import json
import random
from datetime import datetime, timezone
from pathlib import Path

import requests

ACTIVATIONS_URL = "https://disasterscharter.org/api-proxy/cos-api/api/public/library/activations"
CASES_DIR = Path(__file__).resolve().parent.parent / "data" / "cases"
HOLDOUT_FRACTION = 0.2
RANDOM_SEED = 42  # fixed for reproducibility -- report this seed in the paper's methodology


def fetch_recent_activations() -> list[dict]:
    resp = requests.get(
        ACTIVATIONS_URL,
        headers={"Accept": "application/json", "User-Agent": "orbitaai-research-backfill/1.0"},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()["activations"]


def case_id_from_slug(slug: str) -> str:
    return slug.rstrip("-")


def assign_splits(activation_ids: list[str]) -> dict[str, str]:
    rng = random.Random(RANDOM_SEED)
    shuffled = activation_ids[:]
    rng.shuffle(shuffled)
    n_holdout = max(1, round(len(shuffled) * HOLDOUT_FRACTION))
    holdout = set(shuffled[:n_holdout])
    return {aid: ("holdout" if aid in holdout else "train") for aid in activation_ids}


def build_metadata(activation: dict, split: str) -> dict:
    disaster_types = activation.get("disasterTypes") or []
    date_iso = datetime.fromtimestamp(
        activation["dateAsTimestamp"] / 1000, tz=timezone.utc
    ).date().isoformat()

    return {
        "case_id": case_id_from_slug(activation["slug"]),
        "event_type": disaster_types[0] if disaster_types else None,
        "description": activation["title"],
        "source_reference": f"https://disasterscharter.org/activations/{activation['slug']}",
        "satellite": None,
        "sensor_mode": None,
        "crs": "EPSG:4326",
        "bbox": None,
        "baseline": {
            "dates": [],
            "files": [],
            "notes": "Not yet fetched. Requires a Copernicus Data Space Ecosystem (CDSE) STAC "
            "search for a cloud-free scene before this case's activation_date.",
        },
        "event": {
            "date": date_iso,
            "files": [],
            "notes": "Not yet fetched. Requires a Copernicus Data Space Ecosystem (CDSE) STAC "
            "search around this case's activation_date and center coordinates.",
        },
        "ground_truth": {
            "available": False,
            "files": [],
            "notes": "No ground truth digitized yet.",
        },
        # Extended fields
        "activation_id": activation["activationId"],
        "charter_title": activation["title"],
        "teaser": None,
        "event_types": disaster_types,
        "country": activation.get("country"),
        "center_lat": float(activation["centerPointLatitude"]),
        "center_lon": float(activation["centerPointLongitude"]),
        "activation_date": date_iso,
        "charter_slug": activation["slug"],
        "split": split,
    }


def main() -> None:
    activations = fetch_recent_activations()
    print(f"Fetched {len(activations)} activations from the Charter API.")

    splits = assign_splits([a["activationId"] for a in activations])
    n_train = sum(1 for s in splits.values() if s == "train")
    n_holdout = sum(1 for s in splits.values() if s == "holdout")
    print(f"Split assignment (seed={RANDOM_SEED}): {n_train} train / {n_holdout} holdout.")

    written, skipped = 0, 0
    for activation in activations:
        case_id = case_id_from_slug(activation["slug"])
        case_dir = CASES_DIR / case_id

        if case_dir.exists():
            skipped += 1
            continue

        for sub in ("baseline", "event", "ground_truth"):
            (case_dir / sub).mkdir(parents=True, exist_ok=True)

        metadata = build_metadata(activation, splits[activation["activationId"]])
        (case_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        written += 1

    print(f"Done: {written} new case folders written, {skipped} already existed and were skipped.")


if __name__ == "__main__":
    main()
