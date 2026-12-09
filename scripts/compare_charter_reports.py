"""Compare International Charter (IC-SMD) map products with each other and with ORBITAAI reports.

Reads the hand-transcribed readings in experiments/charter_comparison/inputs/ and writes
publishable CSV tables to experiments/charter_comparison/results/:

  maps_catalog.csv              one row per Charter map, with publication lag, rubric score, issues
  area_statements_ha.csv        every area figure printed on a map, normalised to hectares
  inter_producer_divergence.csv same site + same Sentinel-2 date, different producers
  intra_producer_series.csv     area time series per producer and site (temporal consistency)
  issues_all.csv                manually observed issues + automatic consistency checks
  issues_by_producer.csv        issue counts per producer and class, normalised per map
  rubric_long.csv               completeness rubric in long format (Charter maps + ORBITAAI)
  completeness_by_producer.csv  rubric score per producer
  timeliness_by_producer.csv    days from Sentinel-2 acquisition to publication
  orbitaai_runs.csv             latest ORBITAAI run per case (from data/metrics/runs.jsonl)
  summary.json                  headline numbers quoted in the paper

Usage:  python scripts/compare_charter_reports.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "charter_comparison"
INPUTS = EXP / "inputs"
RESULTS = EXP / "results"
RUNS = ROOT / "data" / "metrics" / "runs.jsonl"

UNIT_TO_HA = {"ha": 1.0, "km2": 100.0}
UTM_EASTING_MAX = 1_000_000  # UTM eastings stay within ~166 000-834 000 m
EARTH_RADIUS_M = 6_378_137.0
BREAKDOWN_TOLERANCE_PCT = 0.5
SEVERITY_RANK = {"high": 3, "medium": 2, "low": 1}
ISSUE_FAMILY = {
    "typo_text": "typographic", "typo_year": "typographic", "typo_number": "typographic",
    "typo_coordinate": "typographic", "duplicated_text": "typographic",
    "stale_field": "dates & metadata", "metadata_date_mismatch": "dates & metadata",
    "undeclared_date": "dates & metadata", "as_of_after_image": "dates & metadata",
    "credit_year_incomplete": "dates & metadata", "published_before_image": "dates & metadata",
    "crs_label_mismatch": "coordinate system",
    "method_label_mismatch": "method & semantics", "terminology_inconsistency": "method & semantics",
    "non_monotonic_area": "method & semantics", "component_sum": "method & semantics",
    "breakdown_sum": "method & semantics",
    "legend_ambiguity": "cartographic", "layer_name_leak": "cartographic",
    "placeholder_left": "cartographic",
}


def _dates(cell) -> list[str]:
    if pd.isna(cell) or cell == "":
        return []
    return [d for d in str(cell).split("|") if d]


def load_inputs():
    maps = pd.read_csv(INPUTS / "charter_maps.csv", dtype={"doc_id": str})
    areas = pd.read_csv(INPUTS / "area_statements.csv", dtype={"doc_id": str})
    issues = pd.read_csv(INPUTS / "observed_issues.csv", dtype={"doc_id": str})
    rubric = pd.read_csv(INPUTS / "report_rubric.csv", dtype={"doc_id": str})
    return maps, areas, issues, rubric


# --------------------------------------------------------------------------- areas
def normalise_areas(areas: pd.DataFrame, maps: pd.DataFrame) -> pd.DataFrame:
    a = areas.copy()
    a["area_ha"] = a["area_value"] * a["area_unit"].map(UNIT_TO_HA)
    a = a.merge(maps[["doc_id", "producer", "activation", "method_family"]], on="doc_id", how="left")
    return a


def site_totals(a: pd.DataFrame) -> pd.DataFrame:
    """One area per (map, site, date): totals as printed, increments summed up to their last date."""
    rows = []
    for (doc, site), g in a.groupby(["doc_id", "site_key"], sort=False):
        first = g.iloc[0]
        inc = g[g["component"] == "increment"]
        if len(inc):
            date = inc["basis_s2_date"].dropna().max()
            rows.append({**_ident(first), "site_key": site, "date": date,
                         "area_ha": inc["area_ha"].sum(), "derived_from": f"sum of {len(inc)} increments"})
        for _, r in g[g["component"].isin(["total", "part"])].iterrows():
            rows.append({**_ident(r), "site_key": site, "date": r["basis_s2_date"],
                         "area_ha": r["area_ha"], "derived_from": r["component"]})
    return pd.DataFrame(rows)


def _ident(r) -> dict:
    return {"doc_id": r["doc_id"], "producer": r["producer"], "activation": r["activation"],
            "method_family": r["method_family"]}


def inter_producer(totals: pd.DataFrame) -> pd.DataFrame:
    t = totals.dropna(subset=["date"])
    rows = []
    for (site, date), g in t.groupby(["site_key", "date"]):
        g = g.drop_duplicates(subset=["producer"])
        if g["producer"].nunique() < 2:
            continue
        recs = g.to_dict("records")
        for i in range(len(recs)):
            for j in range(i + 1, len(recs)):
                a, b = recs[i], recs[j]
                hi, lo = max(a["area_ha"], b["area_ha"]), min(a["area_ha"], b["area_ha"])
                rows.append({
                    "site_key": site, "s2_date": date,
                    "producer_a": a["producer"], "doc_a": a["doc_id"], "area_a_ha": a["area_ha"],
                    "method_a": a["method_family"],
                    "producer_b": b["producer"], "doc_b": b["doc_id"], "area_b_ha": b["area_ha"],
                    "method_b": b["method_family"],
                    "abs_diff_ha": hi - lo,
                    "sym_pct_diff": 100 * (hi - lo) / ((hi + lo) / 2),
                    "ratio_max_min": hi / lo,
                    "note": "same Sentinel-2 date; map extents not verified to be identical",
                })
    return pd.DataFrame(rows)


def intra_producer(totals: pd.DataFrame) -> pd.DataFrame:
    t = totals.dropna(subset=["date"]).sort_values("date")
    out = []
    for (producer, site), g in t.groupby(["producer", "site_key"]):
        g = g.drop_duplicates(subset=["date", "area_ha"])
        if len(g) < 2:
            continue
        prev = None
        for _, r in g.iterrows():
            d = {"producer": producer, "site_key": site, "date": r["date"], "doc_id": r["doc_id"],
                 "area_ha": r["area_ha"], "method_family": r["method_family"],
                 "delta_ha": None, "printed_method_changed": None, "decrease": None}
            if prev is not None:
                d["delta_ha"] = r["area_ha"] - prev["area_ha"]
                d["printed_method_changed"] = r["method_family"] != prev["method_family"]
                d["decrease"] = r["area_ha"] < prev["area_ha"]
            out.append(d)
            prev = r
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- checks
def automatic_checks(maps: pd.DataFrame, areas: pd.DataFrame, series: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add(doc, cls, sev, field, printed, expected, evidence, source="map"):
        rows.append({"doc_id": doc, "source": source, "issue_class": cls, "severity": sev,
                     "field": field, "printed": printed, "expected": expected,
                     "evidence": evidence, "detected_by": "automatic"})

    for _, m in maps.iterrows():
        # CRS label vs grid values: Web Mercator numbers under a "UTM" label.
        x = m["grid_x_example"]
        if isinstance(m["crs_label"], str) and "UTM" in m["crs_label"] and pd.notna(x) \
                and abs(float(x)) > UTM_EASTING_MAX:
            lon = math.degrees(float(x) / EARTH_RADIUS_M)
            add(m["doc_id"], "crs_label_mismatch", "medium", "coordinate system", m["crs_label"],
                "EPSG:3857 (Web Mercator)",
                f"grid x = {float(x):.0f} is outside the UTM easting range; as Web Mercator it is "
                f"{lon:.2f}° longitude, consistent with the mapped place")
        # Portal metadata vs the imagery date printed on the map.
        api = _dates(m["api_s2_dates"])
        if isinstance(m["map_event_date"], str) and api and m["map_event_date"] not in api:
            add(m["doc_id"], "metadata_date_mismatch", "medium", "Sentinel-2 acquisition date",
                "|".join(api), m["map_event_date"],
                "the portal's source-acquisition date differs from the post-event date on the map"
                + (" (it is the pre-event date)" if m["map_pre_date"] in api else ""),
                source="portal_metadata")
        # Publication before the image it uses.
        if isinstance(m["map_event_date"], str) and m["api_published"] < m["map_event_date"]:
            add(m["doc_id"], "published_before_image", "high", "publication date",
                m["api_published"], f">= {m['map_event_date']}", "", source="portal_metadata")
        # Land-cover percentages must add up to 100.
        if isinstance(m["breakdown_pct"], str):
            s = sum(float(v) for v in m["breakdown_pct"].split("|"))
            if abs(s - 100) > BREAKDOWN_TOLERANCE_PCT:
                add(m["doc_id"], "breakdown_sum", "medium", "land-cover pie", f"{s:.2f}%", "100%", "")

    # "Area as of" printed later than the image the area was measured on.
    for _, a in areas.iterrows():
        if isinstance(a["printed_as_of"], str) and isinstance(a["basis_s2_date"], str) \
                and a["component"] != "increment" and a["printed_as_of"] > a["basis_s2_date"]:
            add(a["doc_id"], "as_of_after_image", "low", "area date", a["printed_as_of"],
                a["basis_s2_date"], "the area is labelled with a date after the image it was measured on")

    # Parts must add up to the printed total.
    for doc, g in areas.groupby("doc_id"):
        parts, total = g[g["component"] == "part"], g[g["component"] == "total"]
        if len(parts) and len(total):
            ps, ts = parts["area_ha"].sum(), total["area_ha"].iloc[0]
            if abs(ps - ts) > 1:
                add(doc, "component_sum", "high", "total area", f"{ts:g} ha", f"{ps:g} ha",
                    "printed parts do not add up to the printed total")

    # A burnt area cannot shrink over time for the same producer and site.
    if len(series):
        for _, r in series[series["decrease"] == True].iterrows():  # noqa: E712
            add(r["doc_id"], "non_monotonic_area", "medium", "burnt area over time",
                f"{r['area_ha']:g} ha on {r['date']}", f">= {r['area_ha'] - r['delta_ha']:g} ha",
                "area decreased versus the producer's previous map"
                + ("; the method changed between the two maps" if r["printed_method_changed"] else ""))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- orbitaai
def orbitaai_runs() -> pd.DataFrame | None:
    if not RUNS.exists():
        return None
    latest = {}
    for line in RUNS.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            latest[r["case_id"]] = r
    rows = []
    for case, r in latest.items():
        img = r.get("imagery") or {}
        met = r.get("metrics") or {}
        oll = r.get("ollama") or {}
        rows.append({
            "case_id": case, "event_type": r.get("event_type"), "split": r.get("split"),
            "event_acquired": (img.get("event_acquired") or "")[:10] or None,
            "baseline_acquired": (img.get("baseline_acquired") or "")[:10] or None,
            "detected": met.get("area_km2") is not None, "area_km2": met.get("area_km2"),
            "confidence": (r.get("detection") or {}).get("confidence"),
            "total_runtime_s": r.get("total_runtime_s"),
            "report_s": (r.get("stage_timings_s") or {}).get("report"),
            "llm_text_published": (oll.get("used") and oll.get("numbers_validated_ok")
                                   and oll.get("format_ok", True)) if oll else None,
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- main
def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    maps, areas_in, issues_in, rubric = load_inputs()

    areas = normalise_areas(areas_in, maps)
    totals = site_totals(areas)
    pairs = inter_producer(totals)
    series = intra_producer(totals)

    issues_in = issues_in.assign(detected_by="manual")
    auto = automatic_checks(maps, areas, series)
    issues = pd.concat([issues_in, auto], ignore_index=True)
    issues = issues.merge(maps[["doc_id", "producer", "activation"]], on="doc_id", how="left")
    issues["severity_rank"] = issues["severity"].map(SEVERITY_RANK)
    issues["issue_family"] = issues["issue_class"].map(ISSUE_FAMILY)
    assert issues["issue_family"].notna().all(), "unmapped issue class"

    # Rubric.
    elements = [c for c in rubric.columns if c != "doc_id"]
    rlong = rubric.melt(id_vars="doc_id", var_name="element", value_name="present")
    prod = dict(zip(maps["doc_id"], maps["producer"]))
    prod["ORBITAAI"] = "ORBITAAI"
    rlong["producer"] = rlong["doc_id"].map(prod)
    score = rubric.set_index("doc_id")[elements].sum(axis=1).rename("rubric_score")

    # Catalog.
    cat = maps.copy()
    first_api = cat["api_s2_dates"].map(lambda c: (_dates(c) or [None])[0])
    cat["s2_date_used"] = cat["map_event_date"].fillna(first_api)
    cat["s2_date_source"] = cat["map_event_date"].notna().map({True: "map", False: "portal"})
    cat["publication_lag_days"] = (pd.to_datetime(cat["api_published"])
                                   - pd.to_datetime(cat["s2_date_used"])).dt.days
    cat["production_lag_days"] = (pd.to_datetime(cat["printed_production_date"])
                                  - pd.to_datetime(cat["s2_date_used"])).dt.days
    cat["rubric_score"] = cat["doc_id"].map(score)
    cat["rubric_max"] = len(elements)
    n_iss = issues.groupby("doc_id").size()
    cat["n_issues"] = cat["doc_id"].map(n_iss).fillna(0).astype(int)
    cat["n_issues_high"] = cat["doc_id"].map(
        issues[issues["severity"] == "high"].groupby("doc_id").size()).fillna(0).astype(int)
    cat["has_area_figure"] = cat["doc_id"].isin(areas["doc_id"])

    n_maps = maps.groupby("producer").size().rename("n_maps")
    by_prod = (issues.groupby(["producer", "issue_family", "issue_class"]).size().rename("n").reset_index()
               .merge(n_maps, on="producer"))
    by_prod["per_map"] = by_prod["n"] / by_prod["n_maps"]

    comp = (rlong.groupby("producer")["present"].agg(["mean", "count"]).rename(
        columns={"mean": "share_present", "count": "n_judgements"}).reset_index())
    comp["n_products"] = comp["producer"].map(rlong.groupby("producer")["doc_id"].nunique())
    comp["mean_score"] = comp["share_present"] * len(elements)

    tl = (cat.groupby("producer")["publication_lag_days"]
          .agg(["count", "median", "min", "max"]).reset_index())

    # Write.
    cat.to_csv(RESULTS / "maps_catalog.csv", index=False)
    areas.to_csv(RESULTS / "area_statements_ha.csv", index=False)
    pairs.to_csv(RESULTS / "inter_producer_divergence.csv", index=False, float_format="%.2f")
    series.to_csv(RESULTS / "intra_producer_series.csv", index=False)
    issues.sort_values(["severity_rank", "producer", "doc_id"], ascending=[False, True, True]) \
        .to_csv(RESULTS / "issues_all.csv", index=False)
    by_prod.to_csv(RESULTS / "issues_by_producer.csv", index=False, float_format="%.3f")
    rlong.to_csv(RESULTS / "rubric_long.csv", index=False)
    comp.to_csv(RESULTS / "completeness_by_producer.csv", index=False, float_format="%.3f")
    tl.to_csv(RESULTS / "timeliness_by_producer.csv", index=False)
    runs = orbitaai_runs()
    if runs is not None:
        runs.to_csv(RESULTS / "orbitaai_runs.csv", index=False, float_format="%.4f")

    charter_scores = cat["rubric_score"]
    summary = {
        "n_maps": int(len(maps)), "n_activations": int(maps["activation"].nunique()),
        "n_producers": int(maps["producer"].nunique()),
        "n_maps_with_area": int(cat["has_area_figure"].sum()),
        "n_issues": int(len(issues)), "n_issues_manual": int(len(issues_in)),
        "n_issues_automatic": int(len(auto)),
        "n_maps_with_issue": int((cat["n_issues"] > 0).sum()),
        "n_maps_with_high_issue": int((cat["n_issues_high"] > 0).sum()),
        "issues_by_class": issues["issue_class"].value_counts().to_dict(),
        "issues_by_family": issues["issue_family"].value_counts().to_dict(),
        "inter_producer_pairs": pairs[["site_key", "s2_date", "producer_a", "area_a_ha", "producer_b",
                                       "area_b_ha", "sym_pct_diff"]].round(1).to_dict("records"),
        "publication_lag_days_median": float(cat["publication_lag_days"].median()),
        "rubric_max": len(elements),
        "rubric_charter_median": float(charter_scores.median()),
        "rubric_charter_range": [int(charter_scores.min()), int(charter_scores.max())],
        "rubric_orbitaai": int(score["ORBITAAI"]),
    }
    if runs is not None and runs["detected"].any():
        det = runs[runs["detected"]]
        summary["orbitaai_runtime_s_median_detected"] = float(det["total_runtime_s"].median())
        summary["orbitaai_report_s_median_detected"] = float(det["report_s"].median())
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
