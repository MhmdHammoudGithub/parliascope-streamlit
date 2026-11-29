"""Interactive chart builder backed by the dashboard's aggregate queries."""

from collections.abc import Callable
from csv import DictWriter
from dataclasses import dataclass
from io import StringIO
from typing import Any
from uuid import uuid4

import streamlit as st
from plotly.graph_objects import Figure

from src.charts import bar_chart, heatmap_chart, line_chart


@dataclass(frozen=True)
class Analysis:
    label: str
    query: str
    dimension: str
    measures: dict[str, str]
    note: str
    single_chamber: bool = True
    requires: str | None = None


ANALYSES = (
    Analysis("Score coverage", "kpis", "parliament",
             {"speech_count": "Speeches", "n": "Scored speeches", "missing": "Unscored speeches"},
             "Counts include speeches without a date when the year filter is open.", single_chamber=False),
    Analysis("Annual trends", "temporal", "year",
             {"mean": "Average score", "yoy_change": "Year-over-year change", "speech_count": "Speeches"},
             "Annual changes compare consecutive years with enough scored speeches."),
    Analysis("Compare parliaments", "international", "year",
             {"standardized": "Change from own baseline (SD units)"},
             "Each parliament is compared with its own reference period.", single_chamber=False),
    Analysis("Topic-adjusted trends", "adjusted", "year",
             {"adjusted": "Fixed topic weights", "raw": "Unadjusted, reference topics",
              "raw_all": "Unadjusted, all topics"},
             "The fixed-weight series has gaps when reference topics lack enough annual scores.",
             requires="topics"),
    Analysis("Topics", "topics", "topic", {"mean": "Average score", "n": "Scored speeches"},
             "Topic averages require enough scored speeches within the selected parliament.", requires="topics"),
    Analysis("Political groups", "groups", "political_group",
             {"mean": "Average score", "n": "Scored speeches"},
             "Group averages describe the measured tone within one parliament.", requires="political_groups"),
    Analysis("Unusual years", "spikes", "year", {"robust_z": "Robust deviation"},
             "Only years passing the sample and deviation thresholds appear."),
    Analysis("Feature associations", "factors", "factor_label", {"correlation": "Correlation"},
             "Correlations describe associations between speech features and the selected score."),
)
DIMENSION_LABELS = {
    "parliament": "Parliament", "year": "Year", "topic": "Topic",
    "political_group": "Political group", "factor_label": "Speech feature",
}
COUNT_FIELDS = {"speech_count", "n", "missing"}
INTERVALS = {
    "mean": ("ci_low", "ci_high"),
    "yoy_change": ("yoy_ci_low", "yoy_ci_high"),
    "standardized": ("standardized_ci_low", "standardized_ci_high"),
    "adjusted": ("ci_low", "ci_high"),
}
ZERO_REFERENCE = {"yoy_change", "standardized", "robust_z", "correlation"}
RenderFigure = Callable[[Figure, str], None]


def _build_figure(rows: list[dict], analysis: Analysis, field: str, chart_type: str, unit: str) -> Figure:
    dimension = analysis.dimension
    by_year = dimension == "year"
    group = "parliament" if analysis.query == "international" else None
    sample = {"adjusted": "adjusted_n", "raw_all": "raw_all_n"}.get(field, "n")
    if field in COUNT_FIELDS:
        sample = None
    if chart_type == "Heatmap":
        return heatmap_chart(rows, x=dimension, y="parliament", z=field, n=sample, z_label=unit)

    opts = dict(x=dimension, y=field, group=group, n=sample, x_label=DIMENSION_LABELS[dimension],
                y_label=unit, baseline=field in ZERO_REFERENCE, value_format=",d" if field in COUNT_FIELDS else ".3f")
    if chart_type == "Line":
        low, high = INTERVALS.get(field, (None, None))
        return line_chart(rows, **opts, ci_low=low, ci_high=high,
                          range_slider=len({row[dimension] for row in rows}) > 1)
    return bar_chart(rows, **opts, horizontal=not by_year)


def _describe_scope(filters: dict, metric_label: str) -> str:
    years = f"{filters['year_start']}–{filters['year_end']}" if "year_start" in filters else "All years"
    scope = [metric_label, years]
    for key in ("countries", "parliaments", "topics", "political_groups"):
        if filters.get(key):
            scope.append(", ".join(filters[key]))
    return " · ".join(scope)


def _display_data(chart: dict, key: str) -> None:
    with st.expander("Chart data"):
        rows = chart["data"]
        st.dataframe(rows, hide_index=True)
        output = StringIO()
        writer = DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({
            field: f"'{value}" if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@"))
            else value for field, value in row.items()
        } for row in rows)
        st.download_button("Download CSV", output.getvalue().encode("utf-8-sig"),
                           file_name="parliascope-chart.csv", mime="text/csv", key=f"{key}_csv")


def _preview(
    fetch: Callable[[str, dict, str], Any], filters: dict, metric: str, metric_label: str,
    available: dict, parliaments: list[str], render: RenderFigure,
) -> dict | None:
    choices = {item.label: item for item in ANALYSES if item.requires is None or available.get(item.requires)}
    source, value, style = st.columns([2, 2, 1])
    with source:
        analysis = choices[st.selectbox("Analysis", tuple(choices), key="studio_analysis")]
    with value:
        field = st.selectbox("Measure to plot", list(analysis.measures),
                             format_func=analysis.measures.__getitem__, key=f"studio_measure_{analysis.query}")
    by_year = analysis.dimension == "year"
    formats = ("Line", "Bars") if by_year and analysis.query != "spikes" else ("Bars",)
    if analysis.query == "international":
        formats += ("Heatmap",)
    with style:
        chart_type = st.selectbox("Chart type", formats, key=f"studio_type_{analysis.query}")

    effective = filters
    if analysis.single_chamber:
        chamber = st.selectbox("Parliament", parliaments, key="studio_parliament")
        effective = {**filters, "parliaments": [chamber]}
    elif len(parliaments) > 1:
        selected = st.multiselect("Parliaments in this chart", parliaments,
                                  placeholder="All filtered parliaments", key="studio_parliaments")
        if selected:
            effective = {**filters, "parliaments": selected}

    if analysis.query == "factors" and not st.checkbox("Calculate feature associations", key="studio_factors"):
        st.caption("Calculating associations scans the selected speech features.")
        return None
    with st.spinner("Loading analysis…"):
        result = fetch(analysis.query, effective, metric)
    rows = result["by_parliament"] if analysis.query == "kpis" else result
    if not any(row.get(field) is not None for row in rows):
        st.info("This analysis has no values for the current selection.")
        return None

    if by_year:
        rows = sorted(rows, key=lambda row: (row["year"], row["parliament"]))
    else:
        order, maximum = st.columns(2)
        with order:
            sort = st.selectbox("Sort values", ("Highest first", "Lowest first"), key="studio_sort")
        with maximum:
            limit = st.selectbox("Maximum categories", (10, 5, 20, 30), key="studio_limit")
        eligible = [row for row in rows if row.get(field) is not None]
        rows = sorted(eligible, key=lambda row: row[field], reverse=sort == "Highest first")[:limit]

    unit = analysis.measures[field]
    if field == "mean":
        unit = metric_label
    title = f"{analysis.label} · {analysis.measures[field]}"
    headers = {analysis.dimension: DIMENSION_LABELS[analysis.dimension], field: unit}
    if analysis.query == "international":
        headers["parliament"] = "Parliament"
    if field != "n" and all("n" in row for row in rows):
        sample = {"adjusted": "adjusted_n", "raw_all": "raw_all_n"}.get(field, "n")
        headers[sample] = "Scored speeches"
    low, high = INTERVALS.get(field, (None, None))
    if low and any(row.get(low) is not None for row in rows):
        headers.update({low: "95% CI lower", high: "95% CI upper"})
    chart = {
        "title": title, "scope": _describe_scope(effective, metric_label), "note": analysis.note,
        "figure": _build_figure(rows, analysis, field, chart_type, unit),
        "data": [{label: row.get(column) for column, label in headers.items()} for row in rows],
    }
    st.subheader(title)
    st.caption(chart["scope"])
    render(chart["figure"], "studio_preview")
    st.caption(chart["note"])
    _display_data(chart, "studio_preview")
    return chart


def render_chart_studio(
    fetch: Callable[[str, dict, str], Any], filters: dict, metric: str, metric_label: str,
    available: dict, coverage: list[dict], profile: str, render: RenderFigure,
) -> None:
    """Build a preview and collect snapshots for the active profile and session."""
    saved = st.session_state.setdefault(f"studio_saved_{profile}", {})
    parliaments = sorted({row["parliament"] for row in coverage})

    if parliaments:
        preview = _preview(fetch, filters, metric, metric_label, available, parliaments, render)
        if preview and st.button("Add to dashboard", type="primary", key="studio_add"):
            saved[uuid4().hex] = preview
            st.success("Chart added to your dashboard.")
    else:
        st.info("No parliaments match the sidebar filters.")

    st.divider()
    st.subheader("Your dashboard")
    if not saved:
        st.caption("Add charts to compare them here during this session.")
        return
    side_by_side = len(saved) > 1 and st.toggle("Side by side", value=True, key="studio_grid")
    for index, (key, chart) in enumerate(reversed(saved.items())):
        if side_by_side:
            if index % 2 == 0:
                columns = st.columns(2)
            parent = columns[index % 2]
        else:
            parent = st
        with parent.container(border=True):
            st.markdown(f"**{chart['title']}**")
            st.caption(chart["scope"])
            render(chart["figure"], f"studio_chart_{key}")
            st.caption(chart["note"])
            _display_data(chart, key)
            st.button("Remove", key=f"studio_remove_{key}", on_click=saved.pop, args=(key,))
