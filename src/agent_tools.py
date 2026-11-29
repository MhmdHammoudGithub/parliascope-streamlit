"""Validated aggregate analytics available to the conversational assistant."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from plotly.graph_objects import Figure

    from .analytics import Analytics


FILTER_LISTS = ("countries", "parliaments", "topics", "political_groups")
FILTER_YEARS = ("year_start", "year_end")
VIEWS = ("overview", "temporal", "year_over_year", "international", "topics", "adjusted", "insights", "methodology", "assistant")
METRICS = ("valence", "arousal", "model_valence", "model_arousal")
CHARTS = ("temporal", "international", "topic_adjusted", "topics", "political_groups")
_FILTER_SCHEMA = {
    "type": "object",
    "properties": {
        **{key: {"type": "array", "items": {"type": "string"}, "maxItems": 20} for key in FILTER_LISTS},
        **{key: {"type": "integer"} for key in FILTER_YEARS},
    },
    "additionalProperties": False,
}
_METRIC_SCHEMA = {"type": "string", "enum": list(METRICS)}
_QUERY_PROPERTIES = {"metric": _METRIC_SCHEMA, "filters": _FILTER_SCHEMA}
_CHART_SCHEMA = {
    "type": "object",
    "properties": {"kind": {"type": "string", "enum": list(CHARTS)}, **_QUERY_PROPERTIES},
    "required": ["kind"],
    "additionalProperties": False,
}

_DESCRIPTIONS = {
    "get_dataset_schema": "Get the data source, measurement definitions, and available structured fields. No speech text or identifiers.",
    "get_available_filters": "List supported countries, parliaments, years, topics, political groups, and emotionality measures.",
    "get_kpis": "Compute speech counts, missingness, mean, standard deviation, intervals, and the high-arousal share where supported. Request include_median for an exact median.",
    "get_coverage": "Get speech counts and date and metadata coverage by parliament.",
    "get_temporal_trends": "Get annual means, sample sizes, descriptive intervals, volatility and year-over-year changes by parliament.",
    "compare_parliaments": "Compare parliamentary changes on a standardized within-parliament scale. Raw country levels are not comparable.",
    "compare_topics": "Get emotionality by topic, separately for each parliament.",
    "compare_political_groups": "Get emotionality by political group within each parliament where observed group labels exist.",
    "get_topic_adjusted_trends": "Get annual original and topic-adjusted means, sample sizes and topic coverage for each parliament.",
    "detect_emotional_spikes": "Retrieve unusual annual changes flagged by the deterministic robust spike analysis.",
    "get_explanatory_factors": "Retrieve descriptive within-parliament associations with interruption, exclamation or other available cues.",
    "get_key_findings": "Retrieve validated exploratory signals with values, sample sizes, scope and limitations.",
    "get_methodology": "Retrieve the scientific definitions, units, thresholds and limitations for a measure or for the whole observatory.",
    "generate_chart": "Display an interactive Plotly chart from validated aggregates. Chart graphics are generated locally.",
}
_PROPERTIES = {
    "get_dataset_schema": {},
    "get_available_filters": {},
    "get_coverage": {"filters": _FILTER_SCHEMA},
    "get_kpis": {**_QUERY_PROPERTIES, "include_median": {"type": "boolean"}},
    "get_methodology": {"metric": _METRIC_SCHEMA},
    "generate_chart": {"chart_specification": _CHART_SCHEMA},
}
QUANTITATIVE_TOOLS = frozenset(_DESCRIPTIONS) - {"get_dataset_schema", "get_available_filters", "get_methodology"}


class ToolInputError(ValueError):
    """A tool call has an invalid argument or requests unavailable data."""


@dataclass(frozen=True)
class ToolResult:
    """An aggregated tool result and an optional locally rendered figure."""

    data: Any
    chart: Figure | None = None


def tool_definitions() -> list[dict[str, Any]]:
    """Return the OpenAI-compatible tool declarations."""
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": {
                    "type": "object",
                    "properties": _PROPERTIES.get(name, _QUERY_PROPERTIES),
                    "required": ["chart_specification"] if name == "generate_chart" else [],
                    "additionalProperties": False,
                },
            },
        }
        for name, description in _DESCRIPTIONS.items()
    ]


def _strict_keys(value: Any, expected: Any, label: str) -> None:
    if not isinstance(value, dict) or set(value) - set(expected):
        raise ToolInputError(f"{label} must be an object using only supported fields.")


def _sample_counts(row: dict[str, Any]) -> list[float]:
    """Read totals and per-component sample counts without treating missingness as n."""
    return [
        value
        for key, value in row.items()
        if (key == "n" or key.startswith("n_") or key.endswith("_n") or key == "speech_count")
        and type(value) in {int, float}
        and math.isfinite(value)
    ]


def _safe_aggregates(value: Any, minimum_n: int, *, check_row: bool = True) -> Any:
    """Release only finite aggregate rows with sufficient supporting observations."""
    if isinstance(value, list):
        results = [_safe_aggregates(item, minimum_n) for item in value]
        return [result for result in results if result is not None]
    if isinstance(value, dict):
        counts = _sample_counts(value)
        evidence = value.get("evidence")
        if isinstance(evidence, dict):
            counts.extend(_sample_counts(evidence))
        prevalence = value.get("prevalence")
        if type(prevalence) in {int, float} and type(value.get("n")) is int:
            counts.extend((prevalence * value["n"], (1 - prevalence) * value["n"]))
        if check_row and (not counts or min(counts) < minimum_n):
            if isinstance(value.get("by_parliament"), list):
                return {"by_parliament": _safe_aggregates(value["by_parliament"], minimum_n)}
            return None
        high = value.get("high_count")
        small_high_bucket = isinstance(high, int) and isinstance(value.get("n"), int) and 0 < min(high, value["n"] - high) < minimum_n
        chambers = value.get("by_parliament")
        safe_chambers = _safe_aggregates(chambers, minimum_n) if isinstance(chambers, list) else None
        if safe_chambers is not None and len(safe_chambers) != len(chambers):
            return {"by_parliament": safe_chambers, "coverage_note": "Some chambers do not meet the aggregate release floor."}
        result = {}
        for key, item in value.items():
            if key in {"id", "ids", "speech_id", "speaker_id", "clean_text", "raw_text", "raw_speech", "path", "file"}:
                continue
            if isinstance(item, (dict, list)):
                if key == "filters" and isinstance(item, dict):
                    result[key] = {name: val for name, val in item.items() if name in (*FILTER_LISTS, *FILTER_YEARS)}
                elif key == "by_parliament":
                    result[key] = safe_chambers
                elif key in {"evidence", "definition", "reference_topics"} and isinstance(item, dict):
                    result[key] = _safe_aggregates(item, minimum_n, check_row=False)
                else:
                    result[key] = _safe_aggregates(item, minimum_n)
            elif key.startswith("high_") and small_high_bucket:
                continue
            elif key in {"missing", "missing_share"} and 0 < (value.get("missing") or 0) < minimum_n:
                continue
            elif item is None or type(item) in {str, bool, int} or type(item) is float and math.isfinite(item):
                result[key] = item
        return result
    if value is None or type(value) in {str, bool, int} or type(value) is float and math.isfinite(value):
        return value
    return None


class AgentTools:
    """The assistant's allowlisted, parameter-validated interface to read-only analytics."""

    def __init__(self, analytics: Analytics, filters: dict[str, Any] | None = None, metric: str | None = None):
        self.analytics = analytics
        self.options = analytics.get_available_filters()
        metrics = self.options.get("metrics") or analytics.metadata.get("metrics") or []
        self.metrics = tuple(key for key in METRICS if key in metrics)
        self.metric = metric if metric in self.metrics else next(iter(self.metrics), "valence")
        self.filters = self.validate_filters(filters or {})
        self.minimum_n = max(50, int(analytics.metadata.get("display_minimum", 50)))

    def validate_filters(self, filters: dict[str, Any]) -> dict[str, Any]:
        """Normalize exact filter values and check against the dataset's available scope."""
        _strict_keys(filters, (*FILTER_LISTS, *FILTER_YEARS), "Filters")
        normalized: dict[str, Any] = {}
        for name in FILTER_LISTS:
            if name not in filters:
                continue
            values = filters[name]
            if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
                raise ToolInputError(f"{name} must be a list of available labels.")
            known = set(self.options.get(name, []))
            if any(value not in known for value in values):
                raise ToolInputError(f"An unavailable {name} label was selected. Use get_available_filters for exact labels.")
            if values:
                normalized[name] = list(dict.fromkeys(values))
        for name in FILTER_YEARS:
            if name not in filters:
                continue
            year = filters[name]
            if type(year) is not int or not 1000 <= year <= 9999:
                raise ToolInputError(f"{name} must be a four-digit year.")
            normalized[name] = year
        if normalized.get("year_start", 1000) > normalized.get("year_end", 9999):
            raise ToolInputError("The start year must be no later than the end year.")
        try:
            return self.analytics.validate_filters(normalized)
        except ValueError as exc:
            raise ToolInputError("These filters are unsupported by the active dataset.") from exc

    def clean_context(self, chart_context: dict[str, Any] | None) -> dict[str, Any]:
        """Pass chart labels and filters to the model without Plotly traces or row data."""
        raw = chart_context or {}
        view = raw.get("view")
        metric = raw.get("metric")
        return {
            "view": view if view in VIEWS else "overview",
            "metric": metric if metric in self.metrics else self.metric,
            "filters": self.filters,
        }

    def execute(self, name: str, arguments: dict[str, Any], *, external: bool = False) -> ToolResult:
        """Run the selected named tool. External callers receive release-screened aggregates."""
        if name not in _DESCRIPTIONS:
            raise ToolInputError("This tool is not available.")
        if external and self.analytics.metadata.get("profile") != "public":
            raise ToolInputError("External analytics require the public dataset profile.")
        _strict_keys(arguments, _PROPERTIES.get(name, _QUERY_PROPERTIES), "Tool arguments")
        if name == "generate_chart":
            return self._generate_chart(arguments.get("chart_specification"), external=external)
        if name == "get_available_filters":
            return ToolResult({key: self.options[key] for key in (*FILTER_LISTS, *FILTER_YEARS, "languages", "metrics") if key in self.options})
        if name == "get_dataset_schema":
            if external:
                return ToolResult({
                    "profile": "public",
                    "source": "ParlaCAP speech-level corpus",
                    "dimensions": ["country", "parliament", "year", "topic", "political group", "language"],
                    "metrics": self.metrics,
                    "availability": "Check coverage for supported dimensions and measures.",
                })
            return ToolResult(self.analytics.get_dataset_schema())
        if name == "get_methodology":
            methodology = self.analytics.get_methodology(self._metric(arguments) if "metric" in arguments else None)
            if external:
                methodology = {key: value for key, value in methodology.items() if key != "sources"}
            return ToolResult(methodology)
        filters = self._filters(arguments)
        metric = self._metric(arguments)
        if name == "get_kpis":
            include_median = arguments.get("include_median", False)
            if type(include_median) is not bool:
                raise ToolInputError("include_median must be true or false.")
            data = self.analytics.get_kpis(filters, metric=metric, include_median=include_median)
        else:
            data = self._query(name, metric, filters)
        if external:
            data = _safe_aggregates(data, self.minimum_n)
        return ToolResult(data if data is not None else {"available": False, "reason": "Insufficient data for this scope."})

    def _metric(self, arguments: dict[str, Any]) -> str:
        metric = arguments.get("metric", self.metric)
        if not isinstance(metric, str) or metric not in self.metrics:
            raise ToolInputError("This measure is unavailable for the selected dataset. Use get_available_filters.")
        return metric

    def _filters(self, arguments: dict[str, Any]) -> dict[str, Any]:
        overrides = arguments.get("filters", {})
        _strict_keys(overrides, (*FILTER_LISTS, *FILTER_YEARS), "Filters")
        if any(isinstance(value, list) and len(value) > 20 for value in overrides.values()):
            raise ToolInputError("Choose up to 20 values for each overridden filter.")
        return self.validate_filters({**self.filters, **overrides})

    def _query(self, name: str, metric: str, filters: dict[str, Any]) -> Any:
        analytics = self.analytics
        if name == "get_coverage":
            return analytics.get_coverage(filters)
        if name == "get_temporal_trends":
            return analytics.get_temporal_trends(metric, filters)
        if name == "compare_parliaments":
            return analytics.compare_parliaments(metric, filters)
        if name == "compare_topics":
            return analytics.compare_topics(metric, filters)
        if name == "compare_political_groups":
            return analytics.compare_political_groups(metric, filters)
        if name == "get_topic_adjusted_trends":
            return analytics.get_topic_adjusted_trends(filters, metric=metric)
        if name == "detect_emotional_spikes":
            return analytics.detect_emotional_spikes(filters, metric=metric)
        if name == "get_explanatory_factors":
            return analytics.get_explanatory_factors(filters, metric=metric)
        return analytics.get_key_findings(filters, metric=metric)

    def _generate_chart(self, specification: dict[str, Any], *, external: bool) -> ToolResult:
        from .charts import bar_chart, line_chart

        _strict_keys(specification, _CHART_SCHEMA["properties"], "Chart specification")
        kind = specification.get("kind")
        if kind not in CHARTS:
            raise ToolInputError("Select a supported chart kind.")
        metric = self._metric(specification)
        filters = self._filters(specification)
        query = {
            "temporal": "get_temporal_trends",
            "international": "compare_parliaments",
            "topic_adjusted": "get_topic_adjusted_trends",
            "topics": "compare_topics",
            "political_groups": "compare_political_groups",
        }[kind]
        rows = self._query(query, metric, filters)
        if external:
            rows = _safe_aggregates(rows, self.minimum_n)
        if not rows:
            return ToolResult({"available": False, "reason": "There are no eligible observations for this chart."})
        label = self.options.get("metrics", {}).get(metric, {}).get("label", metric.replace("_", " ").capitalize())
        chart_data: list[dict[str, Any]]
        if kind == "topic_adjusted":
            chart_data = [
                {
                    **row, "series": f"{row['parliament']} · {series}", "value": row[field],
                    "n": row.get("adjusted_n") if field == "adjusted" else row.get("n"),
                    "plot_ci_low": row.get("ci_low") if field == "adjusted" else None,
                    "plot_ci_high": row.get("ci_high") if field == "adjusted" else None,
                }
                for row in rows
                for series, field in (("Observed", "raw"), ("Topic adjusted", "adjusted"))
                if row.get(field) is not None
            ]
            if len({row["parliament"] for row in chart_data}) > 1:
                return ToolResult({"available": False, "reason": "Select one parliament for raw and adjusted score levels."})
            fig = line_chart(chart_data, x="year", y="value", group="series", n="n", ci_low="plot_ci_low", ci_high="plot_ci_high", title=f"Observed and topic-adjusted {label}", x_label="Year", y_label=label)
        elif kind in {"topics", "political_groups"}:
            if len({row["parliament"] for row in rows}) > 1:
                return ToolResult({"available": False, "reason": "Select one parliament for comparisons of raw score levels."})
            dimension = "topic" if kind == "topics" else "political_group"
            chart_data = [row for row in rows if row.get("eligible") and row.get("mean") is not None][:25]
            fig = bar_chart(chart_data, x=dimension, y="mean", n="n", title=f"{label} by {dimension.replace('_', ' ')}", y_label=label)
        else:
            if kind == "temporal" and len({row["parliament"] for row in rows}) > 1:
                return ToolResult({"available": False, "reason": "Select one parliament for raw trends, or choose an international standardized chart."})
            y = "standardized" if kind == "international" else "mean"
            chart_data = [row for row in rows if row.get("eligible") and row.get(y) is not None]
            ci_prefix = "standardized_" if kind == "international" else ""
            fig = line_chart(chart_data, x="year", y=y, group="parliament", n="n", ci_low=ci_prefix + "ci_low", ci_high=ci_prefix + "ci_high", title=f"{label} over time", x_label="Year", y_label="Within-parliament baseline SDs" if kind == "international" else label, baseline=kind == "international")
        if not fig.data:
            return ToolResult({"available": False, "reason": "The selected scope has no supported chart values."})
        return ToolResult({"available": True, "kind": kind, "metric": metric, "filters": filters, "rows": chart_data}, fig)
