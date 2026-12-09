"""Builds notebooks/00_run_pipeline.ipynb programmatically (kept as a script so the notebook's
structure is reproducible/diffable, rather than hand-edited JSON)."""

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

cells.append(nbf.v4.new_markdown_cell(
"""# ORBITAAI v0 — end-to-end pipeline

Receives a **case** (an AOI + event type + occurrence date, already known)
and runs it through the full 8-stage pipeline: scene acquisition → preprocessing → **event
detection** → spatial post-processing → vectorization → geospatial analysis → cartographic
composition → **report generation (PDF)**.

Each stage is implemented in `orbitaai/`; this notebook only composes them, via `orbitaai.pipeline.run_case()`. If nothing is detected above the
confidence threshold, no report is generated for that case (conservative publication)."""
))

cells.append(nbf.v4.new_code_cell(
"""import sys
from pathlib import Path

# Find the repo root (the directory containing orbitaai/) regardless of Jupyter's cwd.
_candidates = [Path.cwd(), Path.cwd().parent]
_root = next(p for p in _candidates if (p / "orbitaai").exists())
sys.path.insert(0, str(_root))
import os
os.chdir(_root)  # so relative paths (data/, notebooks/) resolve the same as in scripts/

import pandas as pd
from IPython.display import Image, display

from orbitaai import ingestion
from orbitaai.pipeline import run_case

# Ollama runs on a remote server (no local install) via an SSH tunnel. Set to None to fall back to fixed-template text.
OLLAMA_HOST = "http://127.0.0.1:11435"
OLLAMA_MODEL = "llama3.1:8b"
USE_OLLAMA = True"""
))

cells.append(nbf.v4.new_markdown_cell("## 1. Cases available for this run"))

cells.append(nbf.v4.new_code_cell(
"""cases = ingestion.list_cases(split="train", usable_only=True)
print(f"{len(cases)} usable train-split cases:")
for c in cases:
    meta = ingestion.get_case_metadata(c)
    print(f"  - {c}  ({meta['event_type']}, {meta['country']}, {meta['activation_date']})")"""
))

cells.append(nbf.v4.new_markdown_cell(
"""## 2. Run the pipeline on every case

For each case: detection compares baseline vs. event scene, postprocessing
denoises/vectorizes/measures, and the report stage renders the map and PDF (with the local
LLM drafting the narrative text, numbers validated after generation)."""
))

cells.append(nbf.v4.new_code_cell(
"""results = []
for case_id in cases:
    r = run_case(case_id, use_ollama=USE_OLLAMA, ollama_host=OLLAMA_HOST, ollama_model=OLLAMA_MODEL)
    results.append(r)
    status = f"DETECTED area={r.area_km2:.1f} km2 conf={r.confidence:.2f}" if r.detected else "no significant event above threshold"
    print(f"{case_id:70s} {status}")"""
))

cells.append(nbf.v4.new_markdown_cell("## 3. Results summary (from `data/metrics/runs.jsonl`)"))

cells.append(nbf.v4.new_code_cell(
"""import json

records = [json.loads(l) for l in open("data/metrics/runs.jsonl")]
df = pd.DataFrame(records)
summary = pd.json_normalize(records)
cols = [
    "case_id", "event_type", "detection.method", "detection.confidence",
    "metrics.area_km2", "metrics.perimeter_km",
    "stage_timings_s.detection", "stage_timings_s.postprocessing",
    "stage_timings_s.cartography", "stage_timings_s.report",
    "ollama.used", "ollama.prompt_tokens", "ollama.completion_tokens", "ollama.numbers_validated_ok",
]
summary[cols].sort_values("metrics.area_km2", ascending=False)"""
))

cells.append(nbf.v4.new_markdown_cell(
"""## 4. Visual check: one generated report

Full PDFs are under `data/outputs/<case_id>/report.pdf`. Below is the annotated map for the
case with the largest detected area, embedded inline for a quick sanity check."""
))

cells.append(nbf.v4.new_code_cell(
"""detected_results = [r for r in results if r.detected]
best = max(detected_results, key=lambda r: r.area_km2)
print(f"Case: {best.case_id}  |  area: {best.area_km2:.1f} km2  |  confidence: {best.confidence:.2f}")
print(f"PDF: {best.pdf_path}")
display(Image(filename=str(best.pdf_path.parent / "map.png")))"""
))

cells.append(nbf.v4.new_markdown_cell(
"""## Next steps

- Compare this classical index-threshold detector against a deep learning model (Phase 4) on the
  same cases.
- Populate `data/cases/*/ground_truth/` for a few cases to get real IoU accuracy numbers instead
  of visual QA.
- Extend to Sentinel-1, unblocking oil-spill-type cases and cloud-covered flood cases.
- Turn this run's `data/metrics/runs.jsonl` into a results table."""
))

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3 (orbitaai)", "language": "python", "name": "orbitaai"},
    "language_info": {"name": "python"},
}

Path = __import__("pathlib").Path
out_path = Path(__file__).resolve().parent.parent / "notebooks" / "00_run_pipeline.ipynb"
out_path.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, out_path)
print(f"Wrote {out_path}")
