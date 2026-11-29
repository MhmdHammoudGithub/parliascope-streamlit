"""Screen aggregate results for noteworthy descriptive patterns."""

from collections import defaultdict
from itertools import combinations
from statistics import mean
from typing import TYPE_CHECKING

from .statistical_analysis import MIN_TREND_YEARS, theil_sen

if TYPE_CHECKING:
    from .analytics import Analytics, Filters, Row

MIN_SHARED_YEARS = 3
MIN_CONCORDANCE = 0.70


def _by_chamber(rows: list["Row"]) -> dict[tuple[str, str], list["Row"]]:
    groups: dict[tuple[str, str], list["Row"]] = defaultdict(list)
    for row in rows:
        groups[row["country"], row["parliament"]].append(row)
    return dict(groups)


def _group_gaps(rows: list["Row"], column: str) -> list["Row"]:
    output = []
    for (country, parliament), chamber in _by_chamber(rows).items():
        categories: dict[str, dict[int, "Row"]] = defaultdict(dict)
        for row in chamber:
            if row["eligible"]:
                categories[row[column]][row["year"]] = row
        best = None
        for (a, a_years), (b, b_years) in combinations(categories.items(), 2):
            shared = sorted(a_years.keys() & b_years.keys())
            if len(shared) < MIN_SHARED_YEARS:
                continue
            gap = mean(a_years[year]["mean"] - b_years[year]["mean"] for year in shared)
            if best is not None and abs(gap) <= abs(best["gap"]):
                continue
            best = {
                "country": country,
                "parliament": parliament,
                "category": column,
                "group_a": a,
                "group_b": b,
                "gap": gap,
                "common_years": shared,
                "n_a": sum(a_years[year]["n"] for year in shared),
                "n_b": sum(b_years[year]["n"] for year in shared),
            }
        if best:
            output.append({**best, "n": best["n_a"] + best["n_b"]})
    return output


def discover(engine: "Analytics", filters: "Filters", metric: str, *, include_factors: bool = True) -> list["Row"]:
    """Return evidence-bearing findings from the same filtered queries as the dashboard."""
    result: list["Row"] = []
    definition = engine._definition(metric)
    unit = definition.get("unit", "score units")

    def add(kind: str, title: str, summary: str, evidence: "Row", limitation: str) -> None:
        result.append({
            "kind": kind,
            "title": title,
            "summary": summary,
            "n": evidence["n"],
            "metric": metric,
            "definition": definition,
            "filters": filters,
            "evidence": evidence,
            "limitation": limitation,
        })

    temporal = engine.get_temporal_trends(metric, filters)
    for (_, parliament), rows in _by_chamber(temporal).items():
        changes = [row for row in rows if row["yoy_change"] is not None]
        for direction, sign in (("increase", 1), ("decrease", -1)):
            matching = [row for row in changes if sign * row["yoy_change"] > 0]
            if not matching:
                continue
            row = max(matching, key=lambda row: sign * row["yoy_change"])
            year = row["year"]
            add(
                f"largest_{direction}",
                f"{parliament} recorded its largest annual {direction} in {year}",
                f"The mean changed by {row['yoy_change']:+.4f} {unit} from {year - 1} to {year}, "
                f"with {row['previous_n']:,} and {row['n']:,} scored speeches, respectively.",
                {**row, "n": row["n"] + row["previous_n"], "current_n": row["n"], "previous_year": year - 1},
                "Largest observed eligible consecutive change in this selection. The comparison is descriptive "
                "and speech volume, coverage, topic mix and transcription may change with time.",
            )

    for _, rows in _by_chamber(engine.detect_emotional_spikes(filters, metric)).items():
        row = max(rows, key=lambda item: abs(item["robust_z"]))
        add(
            "spike",
            f"{row['parliament']} showed an unusual reading in {row['year']}",
            f"The annual mean was {row['mean']:.4f}, {abs(row['robust_z']):.1f} robust SD "
            f"{row['direction']} its trend, based on {row['n']:,} scored speeches.",
            row,
            row["limitation"],
        )

    topics = engine._compare_categories("topic", metric, filters, yearly=True)
    groups = engine._compare_categories("political_group", metric, filters, yearly=True)
    for column, observations in (("topic", topics), ("political_group", groups)):
        for row in _group_gaps(observations, column):
            shared = len(row["common_years"])
            noun = "topics" if column == "topic" else "political groups"
            add(
                f"largest_{column}_gap",
                f"Largest matched-year difference between {noun} in {row['parliament']}",
                f"{row['group_a']} averaged {row['gap']:+.4f} {unit} relative to {row['group_b']} "
                f"over {shared} shared eligible years, with {row['n_a']:,} and {row['n_b']:,} scored speeches.",
                row,
                "Average of within-year gaps in the same chamber. Calendar years have equal weight. Group "
                "composition, speech length and other factors can vary within a year.",
            )

    topic_trends = []
    for (country, parliament), chamber in _by_chamber(topics).items():
        by_topic: dict[str, list["Row"]] = defaultdict(list)
        for row in chamber:
            if row["eligible"]:
                by_topic[row["topic"]].append(row)
        for topic, rows in by_topic.items():
            if len(rows) < MIN_TREND_YEARS:
                continue
            fit = theil_sen([(row["year"], row["mean"]) for row in rows])
            if fit is None:
                continue
            slope, _, concordance = fit
            if abs(concordance) >= MIN_CONCORDANCE and slope:
                topic_trends.append({
                    "country": country,
                    "parliament": parliament,
                    "topic": topic,
                    "slope": slope,
                    "concordance": concordance,
                    "years": [row["year"] for row in rows],
                    "n": sum(row["n"] for row in rows),
                })
    for _, rows in _by_chamber(topic_trends).items():
        for direction, sign in (("increase", 1), ("decrease", -1)):
            matching = [row for row in rows if sign * row["slope"] > 0]
            if not matching:
                continue
            row = max(matching, key=lambda row: sign * row["slope"])
            add(
                "sustained_topic_change",
                f"A sustained {direction} for {row['topic']} in {row['parliament']}",
                f"The robust slope was {row['slope']:+.4f} {unit} per year over "
                f"{len(row['years'])} eligible years and {row['n']:,} scored speeches.",
                row,
                "Years have equal weight. Topic assignment and within-topic speech composition can change over time.",
            )

    adjusted = engine.get_topic_adjusted_trends(filters, metric)
    for (country, parliament), chamber in _by_chamber(adjusted).items():
        paired = [row for row in chamber if row["adjusted"] is not None and row["raw"] is not None]
        comparable_changes = []
        for previous, current in zip(paired, paired[1:]):
            if current["year"] - previous["year"] != 1:
                continue
            raw_change = current["raw"] - previous["raw"]
            adjusted_change = current["adjusted"] - previous["adjusted"]
            if raw_change * adjusted_change > 0 and abs(adjusted_change) >= 0.5 * abs(raw_change):
                comparable_changes.append((raw_change, adjusted_change, previous, current))
        if comparable_changes:
            raw_change, adjusted_change, previous, current = max(comparable_changes, key=lambda item: abs(item[0]))
            n = previous["adjusted_n"] + current["adjusted_n"]
            add(
                "persistent_adjusted_annual_change",
                f"The {previous['year']}–{current['year']} change survives topic adjustment in {parliament}",
                f"The mean changed by {raw_change:+.4f} {unit} before adjustment and "
                f"{adjusted_change:+.4f} under fixed topic weights. The two years contained "
                f"{previous['adjusted_n']:,} and {current['adjusted_n']:,} scored speeches on the same topic support.",
                {
                    "country": country,
                    "parliament": parliament,
                    "n": n,
                    "previous_year": previous["year"],
                    "year": current["year"],
                    "previous_n": previous["adjusted_n"],
                    "current_n": current["adjusted_n"],
                    "raw_change": raw_change,
                    "adjusted_change": adjusted_change,
                    "reference_topics": current["reference_topics"],
                    "baseline_year_start": current["baseline_year_start"],
                    "baseline_year_end": current["baseline_year_end"],
                },
                "Largest consecutive raw change among complete adjustments retaining the same direction and at "
                "least half the raw magnitude. This measures sensitivity to fixed topic weights.",
            )
        if len(paired) < MIN_TREND_YEARS:
            continue
        raw_fit = theil_sen([(row["year"], row["raw"]) for row in paired])
        adjusted_fit = theil_sen([(row["year"], row["adjusted"]) for row in paired])
        if raw_fit is None or adjusted_fit is None:
            continue
        raw_slope, _, raw_concordance = raw_fit
        adjusted_slope, _, adjusted_concordance = adjusted_fit
        if raw_slope * adjusted_slope <= 0 or abs(adjusted_slope) < 0.5 * abs(raw_slope):
            continue
        if min(abs(raw_concordance), abs(adjusted_concordance)) < MIN_CONCORDANCE:
            continue
        n = sum(row["adjusted_n"] for row in paired)
        add(
            "persistent_adjusted_trend",
            f"The trend persists after topic adjustment in {parliament}",
            f"Across the same {len(paired)} years and {n:,} scored speeches, the raw slope was "
            f"{raw_slope:+.4f} and the topic-adjusted slope was {adjusted_slope:+.4f} {unit} per year.",
            {
                "country": country,
                "parliament": parliament,
                "n": n,
                "years": [row["year"] for row in paired],
                "raw_slope": raw_slope,
                "adjusted_slope": adjusted_slope,
                "raw_concordance": raw_concordance,
                "adjusted_concordance": adjusted_concordance,
                "reference_topics": paired[0]["reference_topics"],
                "baseline_year_start": paired[0]["baseline_year_start"],
                "baseline_year_end": paired[0]["baseline_year_end"],
            },
            "This descriptive rule requires the same direction, at least half the raw slope magnitude, "
            "and directional concordance of at least 0.70. Years without full reference coverage are omitted.",
        )

    factors = engine.get_explanatory_factors(filters, metric) if include_factors else []
    for _, rows in _by_chamber(factors).items():
        row = rows[0]
        if abs(row["correlation"]) < 0.10:
            continue
        add(
            "association",
            f"{row['factor_label']} was associated with the score in {row['parliament']}",
            f"The strongest eligible measured association had r = {row['correlation']:+.3f} "
            f"across {row['n']:,} complete speech-feature pairs.",
            row,
            row["limitation"],
        )
    return result
