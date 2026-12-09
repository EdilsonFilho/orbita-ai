"""End-to-end pipeline assembly -- calls each stage's module in sequence.

This is the thin orchestration layer the end-to-end notebook (notebooks/00_run_pipeline.ipynb)
calls per case. It contains no detection/metrics/report logic of its own -- only composition and
timing/logging.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from orbitaai import cartography, detection, metrics_log, postprocessing, report
from orbitaai.ingestion import get_baseline, get_case_metadata, get_event_scene

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "outputs"


@dataclass
class PipelineResult:
    case_id: str
    detected: bool
    confidence: float
    area_km2: float | None
    pdf_path: Path | None
    record: dict


def run_case(
    case_id: str,
    use_ollama: bool = False,
    ollama_host: str | None = None,
    ollama_model: str = "llama3.1:8b",
    min_confidence: float = 0.15,
) -> PipelineResult:
    meta = get_case_metadata(case_id)
    event_type = meta["event_type"]
    record = metrics_log.new_record(case_id, meta["split"], event_type)

    baseline = get_baseline(case_id)
    event = get_event_scene(case_id)

    # --- Detection (stage 3) ---
    t0 = time.perf_counter()
    result = detection.detect(event_type, baseline, event)
    record["stage_timings_s"]["detection"] = time.perf_counter() - t0
    record["detection"] = {"method": result.method, "confidence": result.confidence}

    detected = result.mask.any() and result.confidence >= min_confidence
    if not detected:
        metrics_log.append_run_record(record)
        return PipelineResult(case_id, False, result.confidence, None, None, record)

    # --- Spatial post-processing + vectorization + geospatial analysis (stages 4-6) ---
    t0 = time.perf_counter()
    clean_mask = postprocessing.denoise_mask(result.mask)
    gdf = postprocessing.polygonize(clean_mask, event.transform, event.crs)
    geo_metrics = postprocessing.compute_metrics(gdf)
    record["stage_timings_s"]["postprocessing"] = time.perf_counter() - t0

    if geo_metrics is None:
        metrics_log.append_run_record(record)
        return PipelineResult(case_id, False, result.confidence, None, None, record)

    record["metrics"] = {
        "area_km2": geo_metrics.area_km2,
        "perimeter_km": geo_metrics.perimeter_km,
        "centroid": [geo_metrics.centroid_lon, geo_metrics.centroid_lat],
        "crs_used_for_area": geo_metrics.crs_used_for_area,
    }

    # --- Cartographic composition (stage 7) ---
    case_dir = OUTPUT_DIR / case_id
    t0 = time.perf_counter()
    map_path = cartography.render_map(
        event, gdf, title=meta["charter_title"], out_path=case_dir / "map.png"
    )
    record["stage_timings_s"]["cartography"] = time.perf_counter() - t0

    # --- Report generation (stage 8) ---
    t0 = time.perf_counter()
    narrative, ollama_usage = report.generate_narrative(
        event_type,
        geo_metrics.area_km2,
        result.confidence,
        use_ollama=use_ollama,
        ollama_host=ollama_host,
        ollama_model=ollama_model,
    )
    record["ollama"] = ollama_usage.__dict__

    context = {
        "event_type_label": report.EVENT_TYPE_LABELS.get(event_type, event_type),
        "issued_at": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        "charter_title": meta["charter_title"],
        "occurrence_date": meta["activation_date"],
        "satellite": meta["satellite"],
        "sensor_mode": meta["sensor_mode"],
        "country": meta["country"],
        "center_lat": round(meta["center_lat"], 4),
        "center_lon": round(meta["center_lon"], 4),
        "area_km2": round(geo_metrics.area_km2, 2),
        "perimeter_km": round(geo_metrics.perimeter_km, 2),
        "confidence": round(result.confidence, 2),
        "source_reference": meta["source_reference"],
        "map_image_path": map_path.name,
        "narrative_text": narrative,
        "case_id": case_id,
        "split": meta["split"],
    }
    pdf_path = report.render_pdf(context, case_dir / "report.pdf")
    record["stage_timings_s"]["report"] = time.perf_counter() - t0

    metrics_log.append_run_record(record)
    return PipelineResult(case_id, True, result.confidence, geo_metrics.area_km2, pdf_path, record)
