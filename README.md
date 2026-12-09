# ORBITAAI

Automated generation of disaster products (maps, vectors, metrics, PDF report) from Sentinel-2
imagery, given an area of interest, event type and occurrence date. Results are compared against
International Charter: Space and Major Disasters activations.

Research prototype (v0) — extends DADOS (Filho et al., IEEE JSTARS 2025).

## Pipeline

Scene acquisition → preprocessing → event detection → denoising → vectorization →
geospatial metrics → annotated map → PDF report.

- Wildfires: dNBR + Otsu threshold
- Floods: MNDWI with tiled Otsu threshold, permanent-water mask and change check vs. baseline

## Data

- Cases: International Charter public activations API (event type, date, center point).
- Imagery: Sentinel-2 L2A from the Copernicus Data Space Ecosystem, 18 × 18 km AOI around the
  center point, 20 m pixels in the local UTM zone. Baseline and event scenes are chosen by cloud
  cover measured inside the AOI (SCL layer), not by tile-level cloud cover.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy scipy pandas rasterio pyproj geopandas shapely scikit-image matplotlib \
            jinja2 weasyprint ollama requests python-dotenv python-dateutil jupyterlab
```

Create a `.env` with Copernicus Data Space Ecosystem credentials:

```
CDSE_CLIENT_ID=...
CDSE_CLIENT_SECRET=...
```

## Usage

```bash
python scripts/backfill_charter_cases.py                  # build case bank from Charter activations
python scripts/fetch_case_imagery.py --all-train --dry-run  # select scenes only
python scripts/fetch_case_imagery.py --all-train          # download baseline + event scenes
python scripts/fetch_case_imagery.py --all-train --force  # re-download cases that already have imagery
```

Then run the pipeline from `notebooks/00_run_pipeline.ipynb`, or directly:

```python
from orbitaai.pipeline import run_case
run_case("wildfire-in-kazakhstan-activation-1044")
```

Outputs per detected case, in `data/outputs/<case_id>/`:

| File | Content |
|---|---|
| `mask.tif` | Binary event mask (GeoTIFF, UTM) |
| `detection.geojson` | Event boundaries (WGS84), with per-polygon area |
| `detection.shp` | Event boundaries (UTM), with per-polygon area |
| `map.png` | Annotated map |
| `report.pdf` | Standardized report |

Report text can optionally be drafted by a local Ollama model (`use_ollama=True`). All numbers
come from the computed metrics, and the generated text is checked against them.

Each run appends one record to `data/metrics/runs.jsonl`: stage timings, detection confidence,
geospatial metrics, imagery dates and cloud cover, and LLM usage.

## Comparison with Charter products

34 Charter map products built from Sentinel-2 (9 activations, 6 producers) were transcribed by hand:
printed areas and dates, a 21-element report completeness rubric, and errors observed on the maps.
The comparison measures disagreement between producers mapping the same site from the same
Sentinel-2 date, area consistency over time, human errors and inconsistencies (typos, wrong dates,
coordinate-system labels that do not match the grid, portal metadata vs. map), publication delay,
and report completeness, with ORBITAAI scored on the same rubric.

```bash
python scripts/compare_charter_reports.py   # inputs/ -> results/*.csv, results/summary.json
```

`notebooks/02_charter_report_comparison.ipynb` reads only the CSVs in `results/` and writes the
figures (PDF, PNG) to `figures/` and LaTeX tables to `results/`.

| Folder (`experiments/charter_comparison/`) | Content |
|---|---|
| `inputs/charter_maps.csv` | One row per map: producer, site, dates, CRS label, grid values |
| `inputs/area_statements.csv` | Every area figure printed on a map |
| `inputs/report_rubric.csv` | Completeness rubric (Charter maps + ORBITAAI) |
| `inputs/observed_issues.csv` | Errors read on the maps or in the portal metadata |
| `results/` | Generated tables (catalog, divergence, issues, timeliness, completeness) |
| `figures/` | Generated figures |

## Layout

```
orbitaai/   pipeline modules (ingestion, preprocessing, detection, postprocessing,
            cartography, report, metrics logging)
scripts/    case backfill, imagery download, evaluation scripts
notebooks/  end-to-end run; comparison with Charter products
experiments/ Charter product comparison (inputs, results, figures)
data/       local case bank, outputs and metrics (not tracked)
```
