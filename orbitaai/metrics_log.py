"""Shared metrics logging -- appends to data/metrics/runs.jsonl.

Every stage's slice of the record is optional here (defaults to null/false) so a partial run
(e.g., no Ollama text yet) still produces a valid, flat-table-loadable row.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

METRICS_PATH = Path(__file__).resolve().parent.parent / "data" / "metrics" / "runs.jsonl"


def new_record(case_id: str, split: str, event_type: str) -> dict:
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
    return {
        "run_id": f"{timestamp}_{case_id}",
        "timestamp": timestamp,
        "case_id": case_id,
        "split": split,
        "event_type": event_type,
        "stage_timings_s": {
            "detection": None,
            "postprocessing": None,
            "cartography": None,
            "report": None,
        },
        "detection": {"method": None, "confidence": None},
        "metrics": {
            "area_km2": None,
            "perimeter_km": None,
            "centroid": None,
            "crs_used_for_area": None,
        },
        "accuracy": {"ground_truth_available": False, "iou_vs_ground_truth": None},
        "ollama": {
            "used": False,
            "model": None,
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_duration_ms": None,
            "load_duration_ms": None,
            "numbers_validated_ok": None,
        },
        "resources": {"peak_memory_mb": None, "host": "local-dev-machine"},
    }


def append_run_record(record: dict) -> None:
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(METRICS_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")
