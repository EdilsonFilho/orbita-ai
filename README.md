# ORBITAAI

Automated generation of disaster products (maps, vectors, metrics, PDF report) from Sentinel-2
imagery, given an area of interest, event type and occurrence date. Results are compared against
International Charter: Space and Major Disasters activations.

Research prototype (v0) — extends DADOS (Filho et al., IEEE JSTARS 2025).

## Pipeline

Scene acquisition → preprocessing → event detection → denoising → vectorization →
geospatial metrics → annotated map → PDF report.

- Wildfires: dNBR + Otsu threshold
- Floods: MNDWI + Otsu threshold (experimental, low recall)

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy pandas rasterio geopandas shapely scikit-image matplotlib \
            jinja2 weasyprint ollama requests python-dotenv python-dateutil jupyterlab
```

Create a `.env` with Copernicus Data Space Ecosystem credentials:

```
CDSE_CLIENT_ID=...
CDSE_CLIENT_SECRET=...
```

## Usage

```bash
python scripts/backfill_charter_cases.py               # build case bank from Charter activations
python scripts/fetch_case_imagery.py --all-train       # download baseline + event scenes
```

Then run the pipeline from `notebooks/00_run_pipeline.ipynb`, or directly:

```python
from orbitaai.pipeline import run_case
run_case("wildfire-in-kazakhstan-activation-1044")
```

Outputs go to `data/outputs/<case_id>/`. Report text can optionally be drafted by a local
Ollama model (`use_ollama=True`); all numbers come from the computed metrics.

## Layout

```
orbitaai/   pipeline modules (ingestion, preprocessing, detection, postprocessing,
            cartography, report, metrics logging)
scripts/    case backfill and imagery download
notebooks/  end-to-end run
data/       local case bank, outputs and metrics (not tracked)
```
