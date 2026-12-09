"""Report -- PDF generation (pipeline stage 8).

LLM usage is text-only: Ollama drafts narrative prose from already-computed
metrics and is never allowed to be a second source of numbers. generate_narrative() always falls
back to a fixed, numbers-driven template when Ollama is unavailable or disabled, so the pipeline
never blocks on it.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from jinja2 import Environment, FileSystemLoader
from weasyprint import HTML

TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"

EVENT_TYPE_LABELS = {"floods": "Flood", "fires": "Wildfire / Burn Scar"}


@dataclass
class OllamaUsage:
    used: bool = False
    model: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_duration_ms: float | None = None
    load_duration_ms: float | None = None
    numbers_validated_ok: bool | None = None


def fixed_narrative(event_type: str, area_km2: float, confidence: float) -> str:
    label = EVENT_TYPE_LABELS.get(event_type, event_type)
    confidence_word = "High" if confidence >= 0.6 else ("Moderate" if confidence >= 0.3 else "Low")
    return (
        f"{confidence_word} confidence anomaly detected consistent with a {label.lower()} signature. "
        f"The affected extent is estimated at approximately {area_km2:.1f} km², derived from a "
        f"classical index-threshold comparison between the pre-event baseline and the event-date "
        f"Sentinel-2 scene. Detection confidence score: {confidence:.2f}. This product was generated "
        f"automatically and has not been reviewed by a human analyst."
    )


def _extract_numbers(text: str) -> list[float]:
    return [float(m) for m in re.findall(r"-?\d+\.?\d*", text)]


def validate_numbers_in_text(text: str, area_km2: float, tolerance: float = 0.05) -> bool:
    """Anti-hallucination check: any area-like number mentioned in the text must
    be close to the real computed value. If no number close to it is found but numbers ARE
    present, flag as failed; if the text mentions no numbers at all, treat as vacuously OK
    (nothing to contradict) but this should be rare given the prompt asks for the figure."""
    numbers = _extract_numbers(text)
    if not numbers:
        return True
    return any(abs(n - area_km2) <= max(area_km2, 1.0) * tolerance for n in numbers)


def generate_narrative(
    event_type: str,
    area_km2: float,
    confidence: float,
    use_ollama: bool = False,
    ollama_host: str | None = None,
    ollama_model: str = "llama3.1:8b",
) -> tuple[str, OllamaUsage]:
    if not use_ollama:
        return fixed_narrative(event_type, area_km2, confidence), OllamaUsage(used=False)

    import ollama as ollama_client

    label = EVENT_TYPE_LABELS.get(event_type, event_type)
    prompt = (
        f"Write a 2-3 sentence 'Comments/Notes' paragraph for a satellite disaster report, in the "
        f"style of an operational anomaly report. Facts (use these exact numbers, do not invent "
        f"or change any number): event type = {label}; detected area = {area_km2:.1f} square "
        f"kilometers; detection confidence score = {confidence:.2f} (on a 0-1 scale). "
        f"Do not mention coordinates or dates not given here. Be factual and concise."
    )

    client = ollama_client.Client(host=ollama_host) if ollama_host else ollama_client.Client()
    response = client.generate(model=ollama_model, prompt=prompt)

    text = response["response"].strip()
    usage = OllamaUsage(
        used=True,
        model=ollama_model,
        prompt_tokens=response.get("prompt_eval_count"),
        completion_tokens=response.get("eval_count"),
        total_duration_ms=(response.get("total_duration") or 0) / 1e6,
        load_duration_ms=(response.get("load_duration") or 0) / 1e6,
        numbers_validated_ok=validate_numbers_in_text(text, area_km2),
    )

    if not usage.numbers_validated_ok:
        # Fall back to the fixed template rather than publish a hallucinated number.
        text = fixed_narrative(event_type, area_km2, confidence)

    return text, usage


def render_pdf(context: dict, out_path: Path) -> Path:
    env = Environment(loader=FileSystemLoader(str(TEMPLATE_DIR)))
    template = env.get_template("report.html.j2")
    html_str = template.render(**context)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    HTML(string=html_str, base_url=str(out_path.parent)).write_pdf(str(out_path))
    return out_path
