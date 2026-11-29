"""Scientific calculations on chamber-specific time series and topic cells."""

from itertools import combinations
from math import sqrt
from statistics import median
from typing import TYPE_CHECKING

from .metrics import MIN_SAMPLE, Moments, interval

if TYPE_CHECKING:
    from .analytics import Analytics, Filters, Row

MIN_TREND_YEARS = 5
SPIKE_CUTOFF = 3.0
MAD_SCALE = 1.4826


def theil_sen(points: list[tuple[int, float]]) -> tuple[float, float, float] | None:
    """Return slope, intercept and signed concordance of all year pairs."""
    points = sorted(points)
    slopes = [(second - first) / (later - earlier) for (earlier, first), (later, second) in combinations(points, 2)
              if later > earlier]
    if not slopes:
        return None
    slope = median(slopes)
    intercept = median([value - slope * year for year, value in points])
    concordance = sum((value > 0) - (value < 0) for value in slopes) / len(slopes)
    return slope, intercept, concordance


def detect_spikes(rows: list["Row"], metric: str) -> list["Row"]:
    """Find large robust departures from a chamber's selected annual trend."""
    chambers: dict[tuple[str, str], list["Row"]] = {}
    for row in rows:
        if row["eligible"]:
            chambers.setdefault((row["country"], row["parliament"]), []).append(row)
    spikes = []
    for (country, parliament), years in chambers.items():
        if len(years) < MIN_TREND_YEARS:
            continue
        fit = theil_sen([(row["year"], row["mean"]) for row in years])
        if fit is None:
            continue
        slope, intercept, _ = fit
        expected = [intercept + slope * row["year"] for row in years]
        residuals = [row["mean"] - trend for row, trend in zip(years, expected)]
        center = median(residuals)
        scale = MAD_SCALE * median([abs(residual - center) for residual in residuals])
        if scale <= 1e-12:
            continue
        for row, trend, residual in zip(years, expected, residuals):
            robust_z = (residual - center) / scale
            if abs(robust_z) < SPIKE_CUTOFF:
                continue
            spikes.append({
                "country": country,
                "parliament": parliament,
                "year": row["year"],
                "mean": row["mean"],
                "expected": trend + center,
                "robust_z": robust_z,
                "direction": "above" if robust_z > 0 else "below",
                "n": row["n"],
                "years_used": len(years),
                "metric": metric,
                "limitation": "Exploratory screening of selected annual means. The threshold does not represent "
                "a p-value, and an unusual score cannot establish what caused it.",
            })
    return sorted(spikes, key=lambda row: abs(row["robust_z"]), reverse=True)


def topic_adjusted(engine: "Analytics", filters: "Filters | None", metric: str) -> list["Row"]:
    """Apply fixed baseline weights with an explicit gap for missing topic support."""
    engine._definition(metric)
    if not engine.get_available_filters()["topics"]:
        return []
    start, end = engine.metadata["base_years"]
    selected = engine.validate_filters(filters)
    reference_filters = {
        **{key: selected[key] for key in ("countries", "parliaments", "topics") if key in selected},
        "year_start": start,
        "year_end": end,
    }
    reference_rows = engine._compare_categories("topic", metric, reference_filters)
    reference: dict[tuple[str, str], dict[str, int]] = {}
    for row in reference_rows:
        if row["eligible"]:
            reference.setdefault((row["country"], row["parliament"]), {})[row["topic"]] = row["n"]
    annual_topics = engine._grouped(
        metric, selected, ("country", "parliament", "year", "topic"), ("year IS NOT NULL", "topic IS NOT NULL")
    )
    cells = {
        (row["country"], row["parliament"], row["year"], row["topic"]): engine._moments(row)
        for row in annual_topics
    }

    output = []
    for annual in engine.get_temporal_trends(metric, selected):
        country, parliament, year = annual["country"], annual["parliament"], annual["year"]
        key = country, parliament
        reference_counts = reference.get(key, {})
        reference_total = sum(reference_counts.values())
        weights = {topic: n / reference_total for topic, n in reference_counts.items()}
        available = {
            topic: cells.get((*key, year, topic), Moments())
            for topic in weights
        }
        raw = Moments()
        for moments in available.values():
            raw += moments
        supported = {topic: moments for topic, moments in available.items() if moments.n >= MIN_SAMPLE}
        coverage = sum(weights[topic] for topic in supported)
        complete = bool(weights) and len(supported) == len(weights)
        estimate = sum(weights[topic] * moments.mean for topic, moments in supported.items()) if complete else None
        se = sqrt(sum((weights[topic] * moments.se) ** 2 for topic, moments in supported.items())) if complete else None
        low, high = interval(estimate, se)
        output.append({
            "country": country,
            "parliament": parliament,
            "year": year,
            "raw": raw.mean if raw.n >= MIN_SAMPLE else None,
            "raw_all": annual["mean"] if annual["eligible"] else None,
            "adjusted": estimate,
            "topic_coverage": min(coverage, 1.0),
            "n": raw.n,
            "raw_all_n": annual["n"],
            "adjusted_n": sum(moments.n for moments in supported.values()) if complete else None,
            "speech_count": annual["speech_count"],
            "reference_topics": weights,
            "baseline_n": reference_total,
            "baseline_year_start": start,
            "baseline_year_end": end,
            "ci_low": low,
            "ci_high": high,
            "eligible": complete,
            "metric": metric,
            "limitation": "Fixed chamber baseline weights. Every reference topic must have at least 50 annual "
            "scores. Missing cells leave a gap. The comparison uses the same reference topic universe.",
        })
    return output
