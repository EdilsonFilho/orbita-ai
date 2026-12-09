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
    unsupported_numbers: list[float] = field(default_factory=list)
    raw_text: str | None = None  # LLM output before any fallback, kept for auditing
    format_ok: bool | None = None
    format_issues: list[str] = field(default_factory=list)
    prompt_version: str | None = None


# v1: free-text generation (2026-08). v2: structured JSON output, low temperature, confidence level
# given as a fact (2026-12-09) -- after v1 put meta-text ("Here is the paragraph:") in 62% of texts.
PROMPT_VERSION = "v2-structured"
NARRATIVE_SCHEMA = {
    "type": "object",
    "properties": {"comments": {"type": "string"}},
    "required": ["comments"],
}
_META_TEXT = re.compile(
    r"^\s*(here is|here's|sure|certainly|below is|comments?\s*/\s*notes)|paragraph:", re.IGNORECASE
)


def confidence_level(confidence: float) -> str:
    return "High" if confidence >= 0.6 else ("Moderate" if confidence >= 0.3 else "Low")


def format_issues(text: str) -> list[str]:
    """Publishability check for report prose: no meta-text/preamble, no markdown or wrapping
    quotes, 1-4 sentences."""
    issues = []
    if not text.strip():
        return ["empty"]
    if _META_TEXT.search(text):
        issues.append("meta_text")
    if "**" in text or text.lstrip().startswith(("#", "-", '"')):
        issues.append("markup_or_quotes")
    n_sentences = len(re.findall(r"[.!?](\s|$)", text.strip()))
    if not 1 <= n_sentences <= 4:
        issues.append(f"sentences={n_sentences}")
    return issues


def fixed_narrative(event_type: str, area_km2: float, confidence: float) -> str:
    label = EVENT_TYPE_LABELS.get(event_type, event_type)
    confidence_word = confidence_level(confidence)
    return (
        f"{confidence_word} confidence anomaly detected consistent with a {label.lower()} signature. "
        f"The affected extent is estimated at approximately {area_km2:.1f} km², derived from a "
        f"classical index-threshold comparison between the pre-event baseline and the event-date "
        f"Sentinel-2 scene. Detection confidence score: {confidence:.2f}. This product was generated "
        f"automatically and has not been reviewed by a human analyst."
    )


# Tokens that contain digits but are not quantities: sensor/band names and unit exponents (km2, m^2).
_NON_QUANTITY_TOKENS = re.compile(r"Sentinel-?\s?[12]|L2A|\bS2\b|\bB\d{2}\b|(?<=[a-z])[23]\b|\^[23]", re.IGNORECASE)


def _extract_numbers(text: str) -> list[float]:
    text = _NON_QUANTITY_TOKENS.sub(" ", text)
    return [float(m.replace(",", "")) for m in re.findall(r"\d[\d,]*\.?\d*", text)]


def unsupported_numbers(text: str, area_km2: float, confidence: float,
                        tolerance: float = 0.05) -> list[float]:
    """Strict anti-hallucination check: every number in the text must match a fact given in the
    prompt -- the area (within 5%), the confidence score (as 0-1 or as a percentage), or the
    0-1 scale bounds. Returns the numbers that match nothing (empty list = text is supported)."""
    allowed = [(area_km2, max(area_km2, 1.0) * tolerance), (confidence, 0.011),
               (confidence * 100, 1.1), (0.0, 0.0), (1.0, 0.0)]
    return [n for n in _extract_numbers(text)
            if not any(abs(n - v) <= tol for v, tol in allowed)]


def validate_numbers_in_text(text: str, area_km2: float, confidence: float) -> bool:
    return not unsupported_numbers(text, area_km2, confidence)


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
    system = (
        "You write the comments section of operational satellite disaster reports. Return JSON "
        "with a single field 'comments' holding only the report prose: 2-3 sentences, no "
        "introduction, no heading, no quotes. Use only the facts given; never add numbers, "
        "places, dates, causes or impacts that are not given."
    )
    prompt = (
        f"Facts: event type = {label}; detected area = {area_km2:.1f} square kilometers; "
        f"detection confidence score = {confidence:.2f} on a 0-1 scale (confidence level: "
        f"{confidence_level(confidence)}); method = automated comparison of pre-event and "
        f"event Sentinel-2 imagery; the product has not been reviewed by a human analyst."
    )

    client = ollama_client.Client(host=ollama_host) if ollama_host else ollama_client.Client()
    response = client.generate(
        model=ollama_model, system=system, prompt=prompt, format=NARRATIVE_SCHEMA,
        options={"temperature": 0.2},
    )

    import json

    try:
        text = str(json.loads(response["response"]).get("comments", "")).strip()
    except (json.JSONDecodeError, AttributeError):
        text = response["response"].strip()
    usage = OllamaUsage(
        used=True,
        model=ollama_model,
        prompt_tokens=response.get("prompt_eval_count"),
        completion_tokens=response.get("eval_count"),
        total_duration_ms=(response.get("total_duration") or 0) / 1e6,
        load_duration_ms=(response.get("load_duration") or 0) / 1e6,
        unsupported_numbers=unsupported_numbers(text, area_km2, confidence),
        raw_text=text,
        format_issues=format_issues(text),
        prompt_version=PROMPT_VERSION,
    )
    usage.numbers_validated_ok = not usage.unsupported_numbers
    usage.format_ok = not usage.format_issues

    if not (usage.numbers_validated_ok and usage.format_ok):
        # Fall back to the fixed template rather than publish an unsupported number or meta-text.
        text = fixed_narrative(event_type, area_km2, confidence)

    return text, usage


def render_pdf(context: dict, out_path: Path) -> Path:
    env = Environment(loader=FileSystemLoader(str(TEMPLATE_DIR)))
    template = env.get_template("report.html.j2")
    html_str = template.render(**context)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    HTML(string=html_str, base_url=str(out_path.parent)).write_pdf(str(out_path))
    return out_path
