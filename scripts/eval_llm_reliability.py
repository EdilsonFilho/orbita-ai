"""LLM reliability experiment: how often does the local LLM's report text contain numbers that are
not supported by the computed metrics?

For every detected case (latest record with metrics in data/metrics/runs.jsonl), generate the
report narrative N times with the same prompt the pipeline uses, and check each text with the
strict validator (orbitaai.report.unsupported_numbers). One JSON line per generation is appended to
data/metrics/llm_reliability.jsonl.

Usage:
    python scripts/eval_llm_reliability.py --host http://127.0.0.1:11435 --model llama3.1:8b --n 10
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from orbitaai.report import generate_narrative  # noqa: E402

RUNS = ROOT / "data" / "metrics" / "runs.jsonl"
OUT = ROOT / "data" / "metrics" / "llm_reliability.jsonl"


def detected_cases() -> dict[str, dict]:
    """Cases whose latest run record has geospatial metrics (i.e., a current detection)."""
    latest = {}
    for line in RUNS.read_text().splitlines():
        r = json.loads(line)
        latest[r["case_id"]] = r
    return {c: r for c, r in latest.items() if r.get("metrics", {}).get("area_km2") is not None}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="http://127.0.0.1:11435")
    parser.add_argument("--model", default="llama3.1:8b")
    parser.add_argument("--n", type=int, default=10, help="Generations per case")
    args = parser.parse_args()

    cases = detected_cases()
    print(f"{len(cases)} detected cases x {args.n} generations, model={args.model}")
    n_ok = n_total = 0
    with OUT.open("a") as out:
        for case_id, r in sorted(cases.items()):
            for i in range(args.n):
                text, usage = generate_narrative(
                    r["event_type"], r["metrics"]["area_km2"], r["detection"]["confidence"],
                    use_ollama=True, ollama_host=args.host, ollama_model=args.model,
                )
                rec = {
                    "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "case_id": case_id,
                    "event_type": r["event_type"],
                    "area_km2": r["metrics"]["area_km2"],
                    "confidence": r["detection"]["confidence"],
                    "repeat": i,
                    **usage.__dict__,
                    "published_text_is_fallback": not (usage.numbers_validated_ok and usage.format_ok),
                    "raw_text": usage.raw_text,
                }
                out.write(json.dumps(rec) + "\n")
                out.flush()
                n_total += 1
                n_ok += bool(usage.numbers_validated_ok and usage.format_ok)
                print(f"  {case_id[-40:]} #{i}: numbers_ok={usage.numbers_validated_ok} "
                      f"format_ok={usage.format_ok} unsupported={usage.unsupported_numbers} "
                      f"issues={usage.format_issues} {usage.total_duration_ms:.0f} ms", flush=True)
                time.sleep(0.2)
    print(f"\nPublishable rate (numbers + format): {n_ok}/{n_total} = {n_ok / max(n_total, 1):.1%}")


if __name__ == "__main__":
    main()
