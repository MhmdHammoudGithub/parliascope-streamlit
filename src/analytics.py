"""Validated, read-only access to the observatory's aggregate analytics."""

from array import array
from contextlib import closing
from functools import lru_cache
import json
from math import hypot, sqrt
from pathlib import Path
import sqlite3
from statistics import median, stdev
from typing import Any

from .methodology import methodology
from .metrics import INTERVAL_NOTE, MIN_SAMPLE, Moments, fisher_interval, interval, pearson, summarize

Filters = dict[str, Any]
Row = dict[str, Any]

METRICS = ("valence", "arousal", "model_valence", "model_arousal")
DIMENSIONS = {
    "countries": "country",
    "parliaments": "parliament",
    "topics": "topic",
    "political_groups": "political_group",
}
FACTORS = {
    "word_count": ("Speech length in words", False),
    "exclamation": ("Exclamation marker present", True),
    "exclamation_density": ("Exclamation punctuation density", False),
    "interruption": ("Interruption marker present", True),
    "applause": ("Applause marker present", True),
    "laughter": ("Laughter marker present", True),
    "stage_density": ("Bracketed stage-direction density", False),
    "lexical_coverage": ("Share of words matched by NRC", False),
    "topic_probability": ("Source topic classification confidence", False),
}
CHAMBER = ("country", "parliament")


def precompute_default_medians(connection: sqlite3.Connection, metric_names: tuple[str, ...]) -> None:
    """Materialize exact full-period and dated-only chamber medians during preparation."""
    if set(metric_names) - set(METRICS):
        raise ValueError("Cannot precompute medians for an unknown metric.")
    if not metric_names:
        return
    selected = ", ".join(metric_names)
    dated_scores: dict[tuple[str, str, str], array] = {}
    undated_scores: dict[tuple[str, str, str], array] = {}
    for country, parliament, dated, *scores in connection.execute(
        f"SELECT country, parliament, year IS NOT NULL, {selected} FROM speeches"
    ):
        collection = dated_scores if dated else undated_scores
        for key, score in zip(metric_names, scores):
            if score is not None:
                group = country, parliament, key
                if group not in collection:
                    collection[group] = array("d")
                collection[group].append(score)
    connection.execute(
        "CREATE TABLE IF NOT EXISTS kpi_medians (country TEXT, parliament TEXT, metric TEXT, "
        "dated_only INTEGER, median REAL, PRIMARY KEY (country, parliament, metric, dated_only))"
    )
    connection.execute("DELETE FROM kpi_medians")
    rows = []
    for group in dated_scores.keys() | undated_scores.keys():
        dated = dated_scores.get(group)
        undated = undated_scores.get(group)
        dated_median = median(dated) if dated else None
        whole_median = dated_median
        if undated:
            whole_median = median(dated + undated if dated else undated)
        rows.extend([(*group, 0, whole_median), (*group, 1, dated_median)])
    connection.executemany("INSERT INTO kpi_medians VALUES (?, ?, ?, ?, ?)", rows)


class Analytics:
    """Open a prepared profile and expose parameterized, aggregate-only calculations."""

    def __init__(self, db_path: str | Path):
        self.path = Path(db_path).resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f"Prepared ParliaScope data was not found at {self.path}. Run prepare_data.py.")
        self.metadata = {row["key"]: json.loads(row["value"]) for row in self._fetch("SELECT key, value FROM metadata")}
        if not isinstance(self.metadata.get("metrics"), dict):
            raise ValueError("The analytics store has no metric definitions. Re-run prepare_data.py.")

    @lru_cache(maxsize=128)
    def _fetch(self, sql: str, parameters: tuple[Any, ...] = ()) -> tuple[Row, ...]:
        with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)) as connection:
            connection.row_factory = sqlite3.Row
            return tuple(dict(row) for row in connection.execute(sql, parameters))

    def get_dataset_schema(self) -> Row:
        """Return the prepared analytic schema and provenance without speech-level data."""
        column_notes = {
            "speech_id": "Scoped row identifier for validation and exact joins",
            "country": "Country associated with the source parliament",
            "parliament": "Source chamber or parliamentary corpus",
            "language": "Language of the recorded discourse",
            "speech_date": "Speech date in ISO calendar format",
            "year": "Calendar year extracted from speech date",
            "topic": "Source-provided topic annotation, where available",
            "political_group": "Source-provided political affiliation, where available",
            **{field: label for field, (label, _) in FACTORS.items()},
        }
        return {
            "profile": self.metadata.get("profile"),
            "partial": self.metadata.get("partial", False),
            "columns": [
                {
                    "name": column["name"],
                    "type": column["type"],
                    "meaning": column_notes.get(column["name"], self.metadata["metrics"].get(column["name"], {}).get("label")),
                }
                for column in self._fetch("PRAGMA table_info(speeches)")
            ],
            "metrics": self.metadata["metrics"],
            "source_column_mapping": self.metadata.get("column_mapping", {}),
            "prediction_column_mapping": self.metadata.get("prediction_mapping"),
            "feature_definitions": self.metadata.get("feature_definitions", {}),
            "sources": self.metadata.get("sources", []),
            "warnings": self.metadata.get("warnings", []),
        }

    @lru_cache(maxsize=1)
    def get_available_filters(self) -> Row:
        """Return filter values observed in the active profile."""
        dimensions = {**DIMENSIONS, "languages": "language"}
        options = {
            key: [row["value"] for row in self._fetch(
                f"SELECT DISTINCT {column} AS value FROM cells WHERE {column} IS NOT NULL ORDER BY value"
            )]
            for key, column in dimensions.items()
        }
        options.update(self._fetch("SELECT MIN(year) AS year_start, MAX(year) AS year_end FROM cells")[0])
        options["metrics"] = self.metadata["metrics"]
        return options

    def validate_filters(self, filters: Filters | None) -> Filters:
        """Validate field names, types and supported categorical values."""
        if filters is None:
            return {}
        if not isinstance(filters, dict):
            raise ValueError("Filters must be an object.")
        unknown = filters.keys() - (DIMENSIONS.keys() | {"year_start", "year_end"})
        if unknown:
            raise ValueError(f"Unsupported filter fields: {', '.join(str(key) for key in unknown)}")
        available = self.get_available_filters()
        validated: Filters = {}
        for key in DIMENSIONS:
            if key not in filters:
                continue
            values = filters[key]
            if not isinstance(values, (list, tuple)) or not all(isinstance(value, str) for value in values):
                raise ValueError(f"{key} must be an array of names.")
            choices = set(available[key])
            if any(value not in choices for value in values):
                raise ValueError(f"At least one {key} value is absent from the active dataset.")
            if values:
                validated[key] = sorted(set(values))
        for key in ("year_start", "year_end"):
            if key not in filters or filters[key] is None:
                continue
            if type(filters[key]) is not int or not 1 <= filters[key] <= 9999:
                raise ValueError(f"{key} must be an integer calendar year.")
            validated[key] = filters[key]
        if validated.get("year_start", 1) > validated.get("year_end", 9999):
            raise ValueError("The starting year must precede or equal the ending year.")
        return validated

    def _where(self, filters: Filters | None) -> tuple[str, tuple[Any, ...]]:
        filters = self.validate_filters(filters)
        clauses: list[str] = []
        parameters: list[Any] = []
        for key, column in DIMENSIONS.items():
            values = filters.get(key, [])
            if values:
                clauses.append(f"{column} IN ({', '.join('?' for _ in values)})")
                parameters.extend(values)
        for key, comparison in (("year_start", ">="), ("year_end", "<=")):
            if key in filters:
                clauses.append(f"year {comparison} ?")
                parameters.append(filters[key])
        return " AND ".join(clauses) or "1 = 1", tuple(parameters)

    def _definition(self, metric: str) -> Row:
        if metric not in METRICS or metric not in self.metadata["metrics"]:
            raise ValueError(f"Metric '{metric}' is unavailable in this dataset profile.")
        return self.metadata["metrics"][metric]

    def _grouped(
        self, metric: str, filters: Filters | None, group: tuple[str, ...], conditions: tuple[str, ...] = ()
    ) -> tuple[Row, ...]:
        self._definition(metric)
        where, params = self._where(filters)
        where = " AND ".join([where, *conditions])
        groups = ", ".join(group)
        return self._fetch(
            f"SELECT {groups}, SUM(speech_count) AS speech_count, SUM({metric}_n) AS n, "
            f"SUM({metric}_sum) AS total, SUM({metric}_sum_sq) AS total_sq, SUM({metric}_high) AS high "
            f"FROM cells WHERE {where} GROUP BY {groups} ORDER BY {groups}",
            params,
        )

    @staticmethod
    def _moments(row: Row) -> Moments:
        return Moments(row["n"] or 0, row["total"] or 0.0, row["total_sq"] or 0.0)

    def _summary(self, row: Row, metric: str, dimensions: tuple[str, ...]) -> Row:
        return {
            **{key: row[key] for key in dimensions},
            **summarize(row["speech_count"], self._moments(row), self._definition(metric).get("high_threshold"), row["high"]),
            "metric": metric,
        }

    def _comparison_summary(self, row: Row, metric: str, dimensions: tuple[str, ...]) -> Row:
        summary = self._summary(row, metric, dimensions)
        if not summary["eligible"]:
            for field in ("mean", "std", "high_count", "high_share"):
                summary[field] = None
        return summary

    def get_coverage(self, filters: Filters | None = None) -> list[Row]:
        """Return speech counts and observed time, topic and group coverage by chamber."""
        where, params = self._where(filters)
        return list(self._fetch(
            "SELECT country, parliament, language, MIN(year) AS year_start, MAX(year) AS year_end, "
            "SUM(speech_count) AS speech_count, COUNT(DISTINCT topic) AS topic_count, "
            "COUNT(DISTINCT political_group) AS political_group_count, "
            "SUM(CASE WHEN year IS NULL THEN speech_count ELSE 0 END) AS missing_dates, "
            "SUM(CASE WHEN topic IS NULL THEN speech_count ELSE 0 END) AS missing_topics, "
            "SUM(CASE WHEN political_group IS NULL THEN speech_count ELSE 0 END) AS missing_groups "
            f"FROM cells WHERE {where} "
            "GROUP BY country, parliament, language ORDER BY country, parliament, language",
            params,
        ))

    def has_precomputed_medians(self, filters: Filters | None = None) -> bool:
        """Check whether the selected years and categories can use full-period exact medians."""
        selected = self.validate_filters(filters)
        options = self.get_available_filters()
        return (
            not any(key in selected for key in ("topics", "political_groups"))
            and selected.get("year_start", 1) <= (options["year_start"] or 1)
            and selected.get("year_end", 9999) >= (options["year_end"] or 9999)
            and bool(self._fetch("SELECT name FROM sqlite_master WHERE name = 'kpi_medians'"))
        )

    @lru_cache(maxsize=32)
    def _exact_medians(self, metric: str, where: str, params: tuple[Any, ...]) -> dict[tuple[str, str], float]:
        scores: dict[tuple[str, str], array] = {}
        with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)) as connection:
            query = f"SELECT country, parliament, {metric} FROM speeches WHERE {where} AND {metric} IS NOT NULL"
            for country, parliament, score in connection.execute(query, params):
                group = country, parliament
                if group not in scores:
                    scores[group] = array("d")
                scores[group].append(score)
        return {group: median(values) for group, values in scores.items()}

    def get_kpis(self, filters: Filters | None = None, metric: str = "valence", *, include_median: bool = True) -> Row:
        """Summarize coverage and exact score distributions by chamber."""
        definition = self._definition(metric)
        grouped = self._grouped(metric, filters, CHAMBER)
        medians = {}
        if include_median and grouped:
            if self.has_precomputed_medians(filters):
                dated_only = int(any(key in self.validate_filters(filters) for key in ("year_start", "year_end")))
                medians = {
                    (row["country"], row["parliament"]): row["median"]
                    for row in self._fetch(
                        "SELECT country, parliament, median FROM kpi_medians WHERE metric = ? AND dated_only = ?",
                        (metric, dated_only),
                    )
                }
            else:
                medians = self._exact_medians(metric, *self._where(filters))
        by_parliament = [
            {**self._summary(row, metric, CHAMBER), "median": medians.get((row["country"], row["parliament"]))}
            for row in grouped
        ]
        speech_count = sum(row["speech_count"] for row in by_parliament)
        n = sum(row["n"] for row in by_parliament)
        result = summarize(speech_count, Moments(), definition.get("high_threshold"))
        result["median"] = None
        if len(by_parliament) == 1:
            result.update(by_parliament[0])
        result.update({
            "metric": metric,
            "definition": definition,
            "speech_count": speech_count,
            "n": n,
            "missing": speech_count - n,
            "missing_share": (speech_count - n) / speech_count if speech_count else None,
            "by_parliament": by_parliament,
            "comparison": "Score summaries are shown within each parliament. Coverage counts span the selection.",
            "median_included": include_median,
            "interval_note": INTERVAL_NOTE,
        })
        return result

    def get_temporal_trends(self, metric: str = "valence", filters: Filters | None = None) -> list[Row]:
        """Return chamber-year score summaries, consecutive changes and volatility."""
        dimensions = (*CHAMBER, "year")
        rows = [
            self._comparison_summary(row, metric, dimensions)
            for row in self._grouped(metric, filters, dimensions, ("year IS NOT NULL",))
        ]
        previous: dict[tuple[str, str], Row] = {}
        changes: dict[tuple[str, str], list[float]] = {}
        for row in rows:
            key = row["country"], row["parliament"]
            earlier = previous.get(key)
            change = low = high = previous_n = None
            if row["eligible"] and earlier and earlier["eligible"] and row["year"] - earlier["year"] == 1:
                change = row["mean"] - earlier["mean"]
                low, high = interval(change, hypot(row["se"], earlier["se"]))
                previous_n = earlier["n"]
                changes.setdefault(key, []).append(change)
            row.update(yoy_change=change, yoy_ci_low=low, yoy_ci_high=high, previous_n=previous_n)
            previous[key] = row
        volatility = {key: stdev(values) for key, values in changes.items() if len(values) >= 2}
        for row in rows:
            row["volatility"] = volatility.get((row["country"], row["parliament"]))
        return rows

    def compare_parliaments(self, metric: str = "valence", filters: Filters | None = None) -> list[Row]:
        """Compare within-chamber changes using fixed local baseline mean and SD."""
        self._definition(metric)
        start, end = self.metadata["base_years"]
        validated = self.validate_filters(filters)
        base_filters = {**validated, "year_start": start, "year_end": end}
        baseline = {
            (row["country"], row["parliament"]): self._moments(row)
            for row in self._grouped(metric, base_filters, CHAMBER)
        }
        output = []
        for row in self.get_temporal_trends(metric, filters):
            base = baseline.get((row["country"], row["parliament"]), Moments())
            value = low = high = None
            base_sd = sqrt(base.variance) if base.variance is not None else None
            if row["eligible"] and base.n >= MIN_SAMPLE and base_sd:
                value = (row["mean"] - base.mean) / base_sd
                low, high = interval(value, row["se"] / base_sd)
            output.append({
                **{key: row[key] for key in (*CHAMBER, "year", "speech_count", "n", "missing", "eligible")},
                "metric": metric,
                "standardized": value,
                "standardized_ci_low": low,
                "standardized_ci_high": high,
                "baseline_mean": base.mean,
                "baseline_sd": base_sd,
                "baseline_n": base.n,
                "baseline_year_start": start,
                "baseline_year_end": end,
                "limitation": "Within-chamber baseline SD units. The index does not establish measurement invariance. "
                "Intervals treat baseline moments as fixed.",
            })
        return output

    def _compare_categories(
        self, column: str, metric: str, filters: Filters | None, yearly: bool = False
    ) -> list[Row]:
        dimensions = (*CHAMBER, column, "year") if yearly else (*CHAMBER, column)
        conditions = (f"{column} IS NOT NULL", "year IS NOT NULL") if yearly else (f"{column} IS NOT NULL",)
        return [
            self._comparison_summary(row, metric, dimensions)
            for row in self._grouped(metric, filters, dimensions, conditions)
        ]

    def compare_topics(self, metric: str = "valence", filters: Filters | None = None) -> list[Row]:
        """Compare topic score distributions separately within each chamber."""
        return self._compare_categories("topic", metric, filters)

    def compare_political_groups(self, metric: str = "valence", filters: Filters | None = None) -> list[Row]:
        """Compare source-specific political groups within their own chamber."""
        return self._compare_categories("political_group", metric, filters)

    def get_explanatory_factors(self, filters: Filters | None = None, metric: str = "valence") -> list[Row]:
        """Use complete pairs to estimate observed chamber-level feature associations."""
        self._definition(metric)
        where, params = self._where(filters)
        known = {column["name"] for column in self._fetch("PRAGMA table_info(speeches)")}
        coverage = self.metadata.get("coverage", [])
        factors = {
            field: spec for field, spec in FACTORS.items()
            if field in known and (not coverage or any((row.get(f"{field}_observed") or 0) >= MIN_SAMPLE for row in coverage))
        }
        if not factors:
            return []
        terms = []
        for key in factors:
            y = f"CASE WHEN {key} IS NOT NULL THEN {metric} END"
            terms.extend([
                f"COUNT({key}) AS {key}_n", f"SUM({key}) AS {key}_x", f"SUM({y}) AS {key}_y",
                f"SUM({key} * {key}) AS {key}_xx", f"SUM(({y}) * ({y})) AS {key}_yy",
                f"SUM({key} * {metric}) AS {key}_xy",
            ])
        rows = self._fetch(
            f"SELECT country, parliament, {', '.join(terms)} FROM speeches "
            f"WHERE {where} AND {metric} IS NOT NULL GROUP BY country, parliament ORDER BY country, parliament", params
        )
        output = []
        for row in rows:
            for key, (label, binary) in factors.items():
                n = row[f"{key}_n"]
                if n < MIN_SAMPLE:
                    continue
                sx = row[f"{key}_x"]
                if binary and min(sx, n - sx) < 10:
                    continue
                r = pearson(n, sx, *(row[f"{key}_{field}"] for field in ("y", "xx", "yy", "xy")))
                if r is None:
                    continue
                low, high = fisher_interval(r, n)
                output.append({
                    **{name: row[name] for name in CHAMBER},
                    "metric": metric,
                    "factor": key,
                    "factor_label": label,
                    "correlation": r,
                    "ci_low": low,
                    "ci_high": high,
                    "n": n,
                    "prevalence": sx / n if binary else None,
                    "limitation": "Pairwise association within one chamber. Shared lexical or stylistic features "
                    "and omitted factors can account for the pattern. Fisher intervals assume independent speeches.",
                })
        return sorted(output, key=lambda row: abs(row["correlation"]), reverse=True)

    def get_topic_adjusted_trends(self, filters: Filters | None = None, metric: str = "valence") -> list[Row]:
        """Estimate annual means under fixed, within-chamber reference topic shares."""
        from .statistical_analysis import topic_adjusted

        return topic_adjusted(self, filters, metric)

    def detect_emotional_spikes(self, filters: Filters | None = None, metric: str = "valence") -> list[Row]:
        """Screen eligible annual means for robust departures from their chamber trend."""
        from .statistical_analysis import detect_spikes

        self._definition(metric)
        return detect_spikes(self.get_temporal_trends(metric, filters), metric)

    def get_key_findings(
        self, filters: Filters | None = None, metric: str = "valence", *, include_factors: bool = True
    ) -> list[Row]:
        """Discover a small set of data-supported, filter-specific patterns."""
        from .insight_discovery import discover

        return discover(self, self.validate_filters(filters), metric, include_factors=include_factors)

    def get_methodology(self, metric: str | None = None) -> Row:
        """Return the provenance and interpretation of the active profile."""
        if metric is not None:
            self._definition(metric)
        return methodology(self.metadata, metric)
