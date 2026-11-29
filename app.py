"""ParliaScope AI Streamlit entry point."""

from __future__ import annotations

from collections.abc import Callable
from html import escape
import os
from pathlib import Path
import sqlite3
from typing import Any

from dotenv import load_dotenv
import streamlit as st

from src.agent import PREDEFINED_QUESTIONS, provider_available, run_assistant
from src.analytics import Analytics
from src.chart_studio import render_chart_studio
from src.charts import CHART_CONFIG, bar_chart, heatmap_chart, line_chart, speech_coverage_chart
from src.cloud_data import PublicDatabaseDownloadError, download_public_database
from src.live_demo import render_live_demo

ROOT = Path(__file__).resolve().parent
PROFILES = {"public": "ParlaCAP public corpus", "competition": "Competition research data"}
SERVER_SETTINGS = (
    "LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL", "LLM_ALLOW_EXTERNAL_AGGREGATES",
    "PARLIASCOPE_DATA_DIR", "PARLIASCOPE_PUBLIC_DB_URL",
)
VIEWS = {
    "Overview": "overview", "Over time": "temporal", "Compare parliaments": "international",
    "Insights": "insights", "Chart studio": "studio", "Live demo": "live",
    "Methodology": "methodology", "AI assistant": "assistant",
}
Fetch = Callable[[str, dict, str], Any]
CORPUS_FILTERS = (("countries", "Countries"), ("parliaments", "Parliaments"),
                  ("topics", "Topics"), ("political_groups", "Political groups"))
STYLE = """
<style>
    :root { --scope-ink: #182d46; --scope-muted: #53667a; --scope-grid: #dce6f0; }
    .stAppDeployButton, [data-testid="stAppDeployButton"], [data-testid="stDeployButton"] { display: none; }
    [data-testid="stMainBlockContainer"] { padding: 2.9rem 3.2rem 2.5rem; max-width: 1440px; }
    [data-testid="stSidebar"] { border-right: 1px solid #dce6f0; }
    [data-testid="stSidebar"] .scope-brand { margin: .6rem 0 1.8rem; }
    [data-testid="stSidebar"] .scope-brand strong { font-size: 1.32rem; letter-spacing: -.04em; }
    .scope-brand .scope-icon {
      display: inline-flex; width: 2rem; height: 2rem; border-radius: 7px; margin-right: .5rem;
      background: #116b64; color: white; align-items: center; justify-content: center;
      font-family: Georgia, serif; font-weight: bold; font-size: 1.25rem;
    }
    .scope-brand small { display: block; margin-top: .4rem; color: var(--scope-muted); }
    .scope-hero { background: linear-gradient(118deg,#152c46 2%,#123652 76%,#104c58 100%);
      color: #f7fbff; border-radius: 17px; padding: clamp(1.55rem, 4vw, 3rem); position: relative;
      overflow: hidden; box-shadow: 0 14px 32px -28px #064c58; }
    .scope-hero::after { content: ''; position: absolute; right: -5%; top: -18%; width: 44%; height: 156%;
      background: repeating-linear-gradient(128deg, transparent, transparent 22px, #b4f7f215 23px, transparent 25px);
      transform: rotate(-6deg); pointer-events: none; }
    .scope-hero p,.scope-hero h1 { color: inherit; position: relative; z-index: 1; margin: 0; }
    .scope-hero h1 { padding: .34rem 0 .48rem; font-size: clamp(2rem, 5vw, 3.6rem); line-height: 1.1;
      font-weight: 770; letter-spacing: -.05em; }
    .scope-hero p:last-child { max-width: 59ch; color: #deedf5; font-size: clamp(1rem, 1.7vw, 1.13rem); }
    .scope-hero .scope-eyebrow { color: #a4ded7; font-size: .79rem; letter-spacing: .12em; font-weight: 720; }
    .scope-context { color: var(--scope-muted); font-size: .84rem; line-height: 1.5; margin: .35rem 0; }
    div[data-testid="stVerticalBlockBorderWrapper"] > div { border-color: #dce6f0; border-radius: 12px; }
    [data-testid="stMetric"] { background: #fff; border: 1px solid #dce6f0; padding: 1rem 1rem .9rem;
      border-radius: 11px; min-height: 6.2rem; box-shadow: 0 12px 20px -26px #183b57; }
    [data-testid="stMetricValue"] { font-weight: 740; letter-spacing: -.035em; }
    [data-testid="stPlotlyChart"] { background: white; border: 1px solid #e0e8f0; border-radius: 11px; overflow: hidden; }
    [data-testid="stDataFrame"] { border-radius: 8px; }
    @media (max-width: 950px) { [data-testid="stMainBlockContainer"] { padding-left: 1.5rem; padding-right: 1.5rem; } }
    @media (max-width: 600px) {
      [data-testid="stMainBlockContainer"] { padding: 3.1rem 1rem 1.75rem; }
      .scope-hero { border-radius: 12px; }
    }
</style>
"""


@st.cache_resource
def _analytics(path: str, version: int) -> Analytics:
    return Analytics(path)


@st.cache_resource(show_spinner="Downloading and checking the public ParlaCAP database…")
def _provision_public_database(data_dir: Path, drive_url: str) -> Path:
    return download_public_database(data_dir, drive_url)


@st.cache_data(show_spinner=False, max_entries=160)
def _data(path: str, version: int, task: str, filters: dict, metric: str) -> Any:
    analytics = _analytics(path, version)
    calls = {
        "coverage": lambda: analytics.get_coverage(filters),
        "kpis": lambda: analytics.get_kpis(filters, metric, include_median=False),
        "exact_kpis": lambda: analytics.get_kpis(filters, metric),
        "temporal": lambda: analytics.get_temporal_trends(metric, filters),
        "international": lambda: analytics.compare_parliaments(metric, filters),
        "topics": lambda: analytics.compare_topics(metric, filters),
        "groups": lambda: analytics.compare_political_groups(metric, filters),
        "adjusted": lambda: analytics.get_topic_adjusted_trends(filters, metric),
        "findings": lambda: analytics.get_key_findings(filters, metric, include_factors=False),
        "spikes": lambda: analytics.detect_emotional_spikes(filters, metric),
        "factors": lambda: analytics.get_explanatory_factors(filters, metric),
    }
    return calls[task]()


def _format(value: int | float | None, decimals: int = 3) -> str:
    if isinstance(value, int):
        return f"{value:,}"
    return f"{value:,.{decimals}f}" if value is not None else "—"


def _metric_label(metric: str, definitions: dict) -> str:
    item = definitions.get(metric, {})
    return item.get("label", metric.replace("_", " ").capitalize()) if isinstance(item, dict) else str(item)


def _figure(figure: Any, key: str) -> None:
    st.plotly_chart(figure, use_container_width=True, theme=None, config=CHART_CONFIG, key=key)


def _table(rows: list[dict], labels: dict[str, str]) -> None:
    if rows:
        st.dataframe(
            [{label: row.get(field) for field, label in labels.items()} for row in rows],
            hide_index=True, use_container_width=True,
        )


def _has_values(rows: list[dict], field: str) -> bool:
    return any(row.get(field) is not None for row in rows)


def _hero(title: str, deck: str) -> None:
    st.markdown(
        '<section class="scope-hero"><p class="scope-eyebrow">PARLIAMENTARY EMOTION OBSERVATORY</p>'
        f'<h1>{escape(title)}</h1><p>{escape(deck)}</p></section>',
        unsafe_allow_html=True,
    )


def _filters(profile: str, available: dict) -> dict:
    with st.sidebar:
        st.markdown("**Explore the corpus**")
        results = {}
        for key, label in CORPUS_FILTERS:
            options = available.get(key, [])
            if options:
                results[key] = st.multiselect(
                    label, options, placeholder=f"All {label.lower()}", key=f"{profile}_{key}"
                )
        start, end = available.get("year_start"), available.get("year_end")
        if start is not None and end is not None:
            if start == end:
                years = (start, end)
                st.caption(f"Year covered · {start}")
            else:
                years = st.slider("Year range", int(start), int(end), (int(start), int(end)), key=f"{profile}_years")
            if tuple(years) != (start, end):
                results.update(year_start=years[0], year_end=years[1])
        st.caption("Selections apply to the dashboard and assistant. Leave a field empty to include every value.")
    return results


def _context(coverage: list[dict], filters: dict) -> str:
    years = f"{filters['year_start']}–{filters['year_end']}" if "year_start" in filters else "All years"
    parliaments = len({row["parliament"] for row in coverage})
    countries = len({row["country"] for row in coverage})
    topic = len(filters.get("topics", []))
    groups = len(filters.get("political_groups", []))
    text = f"{years}  ·  {parliaments} {'parliament' if parliaments == 1 else 'parliaments'}  ·  {countries} {'country' if countries == 1 else 'countries'}"
    if topic:
        text += f"  ·  {topic} selected {'topic' if topic == 1 else 'topics'}"
    if groups:
        text += f"  ·  {groups} selected {'group' if groups == 1 else 'groups'}"
    return text


def _load_server_settings() -> None:
    """Read local development settings and root-level Streamlit secrets server-side."""
    load_dotenv(ROOT / ".env", override=False)
    try:
        for key in SERVER_SETTINGS:
            value = st.secrets.get(key)
            if isinstance(value, (str, bool, int, float)):
                os.environ.setdefault(key, str(value))
    except FileNotFoundError:
        pass


def _finding_cards(findings: list[dict], limit: int) -> None:
    if not findings:
        st.info("No discovery passed the evidence and sample-size checks for this selection.")
        return
    for finding in findings[:limit]:
        with st.container(border=True):
            st.markdown(f"**{finding['title']}**")
            st.write(finding["summary"])
            sample = finding.get("n")
            note = finding.get("limitation", "")
            st.caption(f"{_format(sample)} scored speeches · {note}" if sample is not None else note)


def _overview(fetch: Fetch, filters: dict, metric: str, label: str, coverage: list[dict]) -> None:
    _hero("ParliaScope AI", "How has the emotional tone of parliamentary debate changed across countries and topics, and what is associated with those changes?")
    kpis = fetch("kpis", filters, metric)
    context = _context(coverage, filters)
    st.markdown(f'<p class="scope-context">CURRENT SELECTION &nbsp; · &nbsp; {escape(context)}</p>', unsafe_allow_html=True)
    cards = st.columns(4)
    cards[0].metric("Speeches", _format(kpis.get("speech_count")))
    cards[1].metric("Scored speeches", _format(kpis.get("n")))
    cards[2].metric("Unscored speeches", _format(kpis.get("missing")))
    if len(coverage) == 1:
        cards[3].metric("Average score", _format(kpis.get("mean")), help=label)
    else:
        cards[3].metric("Parliaments", _format(len(coverage)))

    st.button("Build a chart", on_click=_open_chart_studio)

    st.subheader("Score coverage by parliament")
    coverage_rows = sorted(kpis.get("by_parliament", []), key=lambda row: row["speech_count"], reverse=True)
    if coverage_rows:
        unit = st.radio("Coverage display", ("Speech count", "Percentage"), horizontal=True, key="coverage_unit")
        _figure(speech_coverage_chart(coverage_rows, category="parliament", as_share=unit == "Percentage"),
                "overview_score_coverage")
    else:
        st.info("No speeches match the active filters.")

    st.subheader("Patterns worth exploring")
    findings = fetch("findings", filters, metric)
    featured = []
    for kind in ("persistent_adjusted_trend", "persistent_adjusted_annual_change", "spike",
                 "sustained_topic_change", "largest_increase", "largest_decrease"):
        item = next((finding for finding in findings if finding["kind"] == kind), None)
        if item:
            featured.append(item)
    _finding_cards(featured or findings, 3)

    st.subheader("Dataset coverage")
    _table(coverage, {"country": "Country", "parliament": "Parliament", "language": "Language",
                      "year_start": "First year", "year_end": "Last year", "speech_count": "Speeches",
                      "topic_count": "Topics", "political_group_count": "Groups"})
    if coverage:
        with st.expander("Missing dates, topic labels and political groups"):
            _table(coverage, {"parliament": "Parliament", "missing_dates": "Missing dates", "missing_topics": "Missing topics",
                              "missing_groups": "Missing political groups", "speech_count": "Total speeches"})
    st.markdown(f"**{label} within one parliament**")
    distributions = kpis.get("by_parliament", [])
    chosen = st.selectbox("Parliament for score distribution", [row["parliament"] for row in distributions],
                          key=f"overview_distribution_{metric}") if len(distributions) > 1 else (
                              distributions[0]["parliament"] if distributions else None)
    distribution_filters = {**filters, "parliaments": [chosen]} if chosen else filters
    table_labels = {"parliament": "Parliament", "n": "Scored", "missing": "Unscored", "mean": "Average",
                    "std": "Standard deviation", "ci_low": "95% CI lower", "ci_high": "95% CI upper"}
    if chosen and st.checkbox("Show exact median", help="For narrow filters, the first query reads the matching scores."):
        with st.spinner("Calculating exact medians…"):
            kpis = fetch("exact_kpis", distribution_filters, metric)
            distributions = kpis["by_parliament"]
        table_labels["median"] = "Exact median"
    distribution = [row for row in distributions if row["parliament"] == chosen]
    _table(distribution, table_labels)
    if kpis.get("threshold") is not None:
        st.markdown(f"**High-arousal speeches** · scores at or above {_format(kpis['threshold'])}")
        _table(distribution, {"parliament": "Parliament", "high_count": "At or above threshold",
                              "n": "Scored", "high_share": "Share (0–1)",
                              "high_ci_low": "95% CI lower", "high_ci_high": "95% CI upper"})
    left, right = st.columns(2)
    with left:
        st.markdown("**Valence**")
        st.write("The direction of expressed tone, from negative toward positive. The public corpus uses the ParlaSent model's sentiment score as a proxy.")
    with right:
        st.markdown("**Arousal**")
        st.write("How activated language is estimated to be. The competition lexicon supplies an arousal proxy. Positive and negative speech can both be highly activated.")


def _open_chart_studio() -> None:
    st.session_state["scope_page"] = "Chart studio"


def _temporal(fetch: Fetch, filters: dict, metric: str, label: str, coverage: list[dict], available: dict) -> tuple[str, dict]:
    _hero("Emotionality over time", "Follow the tone of debate within a parliament and test how much of the pattern survives a fixed topic mix.")
    parliaments = sorted({row["parliament"] for row in coverage})
    if not parliaments:
        st.info("No parliament matches the active filters.")
        return "temporal", filters
    chosen = st.selectbox("Parliament for this chart", parliaments, key="temporal_parliament")
    effective = {**filters, "parliaments": [chosen]}
    options = ["Annual scores", "Year-over-year", "Speech volume"]
    if available.get("topics"):
        options.insert(1, "Topic-adjusted")
    view = st.radio("Series to display", options, horizontal=True, key="temporal_series")
    if view == "Topic-adjusted":
        adjusted = fetch("adjusted", effective, metric)
        if _has_values(adjusted, "raw") or _has_values(adjusted, "raw_all"):
            pairs = []
            for row in adjusted:
                pairs.extend([
                    {"year": row["year"], "series": "Unadjusted, all topics", "value": row.get("raw_all"), "count": row.get("raw_all_n")},
                    {"year": row["year"], "series": "Unadjusted, reference topics", "value": row.get("raw"), "count": row.get("n")},
                    {"year": row["year"], "series": "Fixed topic weights", "value": row.get("adjusted"),
                     "count": row.get("adjusted_n"), "ci_low": row.get("ci_low"), "ci_high": row.get("ci_high")},
                ])
            _figure(line_chart(pairs, x="year", y="value", group="series", n="count", ci_low="ci_low",
                               ci_high="ci_high", x_label="Year", y_label=label,
                               range_slider=len(adjusted) > 1), "adjusted_chart")
            start, end = adjusted[0].get("baseline_year_start"), adjusted[0].get("baseline_year_end")
            st.caption(f"The fixed-weight series uses the {start}–{end} topic distribution. The unadjusted reference-topic line uses the same topic universe. The adjusted series has a gap when any reference topic has insufficient annual scores.")
            _table(adjusted, {"year": "Year", "raw_all": "Overall mean", "raw": "Reference-topic mean",
                              "adjusted": "Adjusted mean", "topic_coverage": "Reference weight covered",
                              "adjusted_n": "Scored for adjusted series"})
        else:
            st.info("There is insufficient topic evidence for this adjustment under the current filters.")
        return "adjusted", effective

    rows = fetch("temporal", effective, metric)
    if view == "Speech volume":
        if rows:
            _figure(speech_coverage_chart(rows, category="year"), "temporal_speech_volume")
            _table(rows, {"year": "Year", "speech_count": "Speeches", "n": "Scored", "missing": "Unscored"})
        else:
            st.info("No dated speeches match the active filters.")
        return "temporal", effective

    change = view == "Year-over-year"
    value = "yoy_change" if change else "mean"
    if _has_values(rows, value):
        low, high = ("yoy_ci_low", "yoy_ci_high") if change else ("ci_low", "ci_high")
        intervals = st.checkbox("Show 95% confidence intervals", value=True, key="temporal_intervals")
        _figure(line_chart(rows, x="year", y=value, n="n",
                           ci_low=low if intervals else None, ci_high=high if intervals else None,
                           x_label="Year", y_label=f"Change in {label.lower()}" if change else label,
                           baseline=change, range_slider=len(rows) > 1), "temporal_chart")
        st.caption("Hover to inspect the scored sample. Incomplete years may differ in the debates they cover.")
        _table(rows, {"year": "Year", "speech_count": "Speeches", "n": "Scored", "missing": "Unscored",
                      "mean": "Mean", "std": "Within-year SD", "yoy_change": "Year-over-year change",
                      "previous_n": "Scored in previous year"})
        volatility = next((row["volatility"] for row in rows if row.get("volatility") is not None), None)
        if volatility is not None:
            st.caption(f"Temporal volatility · {_format(volatility)} score points (standard deviation of consecutive annual changes).")
    else:
        st.info("The current selection has insufficient scored years for this chart.")
    return ("year_over_year" if change else "temporal"), effective


def _international(fetch: Fetch, filters: dict, metric: str, label: str, available: dict) -> tuple[str, dict]:
    _hero("Compare parliaments", "Compare how far each parliament moved relative to its own reference period.")
    rows = fetch("international", filters, metric)
    if not _has_values(rows, "standardized"):
        st.info("No comparable series satisfies the minimum sample and baseline requirements for the active filters.")
        return "international", filters
    y_label = "Change from own baseline (SD units)"
    chart_view = st.radio("Comparison display", ("Trend lines", "Heatmap by year"),
                          horizontal=True, key="international_display")
    if chart_view == "Heatmap by year":
        matrix = sorted(rows, key=lambda row: (row["year"], row["parliament"]))
        _figure(heatmap_chart(matrix, x="year", y="parliament", z="standardized", n="n",
                              z_label="Change (SD units)"), "international_year_heatmap")
    else:
        _figure(line_chart(rows, x="year", y="standardized", group="parliament", n="n",
                           ci_low="standardized_ci_low", ci_high="standardized_ci_high",
                           x_label="Year", y_label=y_label, baseline=True,
                           range_slider=len({row["year"] for row in rows}) > 1), "international_trends")
    start, end = rows[0].get("baseline_year_start"), rows[0].get("baseline_year_end")
    st.caption(f"Each parliament's {label.lower()} is centered and scaled using its own {start}–{end} reference and the active topic and group filters. A positive value is above that reference. Language, speech coverage and topic coding may still affect patterns.")

    st.subheader("Side-by-side years")
    years = sorted({row["year"] for row in rows if row.get("standardized") is not None}, reverse=True)
    selected = st.multiselect("Years to compare", years, default=years[:2], max_selections=3, key="international_years")
    if selected:
        bars = [{**row, "period": str(row["year"])} for row in rows if row["year"] in selected]
        _figure(bar_chart(bars, x="parliament", y="standardized", group="period", n="n",
                          x_label="Parliament", y_label=y_label, baseline=True), "international_bars")
        _table(bars, {"country": "Country", "parliament": "Parliament", "year": "Year",
                      "n": "Scored", "standardized": "Change (SD units)",
                      "standardized_ci_low": "95% CI lower", "standardized_ci_high": "95% CI upper"})

    topics = filters.get("topics") or available.get("topics", [])
    if topics:
        st.subheader("Topic heatmap")
        common = [topic for topic in ("Health", "Education", "Environment", "International Affairs") if topic in topics]
        selected_topics = st.multiselect("Topics to show", topics, default=common or topics[:4], max_selections=8, key="international_topics")
        matrix_year = st.selectbox("Heatmap year", years, key="international_matrix_year")
        matrix = []
        for topic in selected_topics:
            topic_filters = {**filters, "topics": [topic], "year_start": matrix_year, "year_end": matrix_year}
            matrix.extend({**row, "topic": topic} for row in fetch("international", topic_filters, metric))
        if _has_values(matrix, "standardized"):
            _figure(heatmap_chart(matrix, x="parliament", y="topic", z="standardized", n="n",
                                  z_label="Change (SD units)"), "international_heatmap")
            st.caption("Each cell compares the selected year's score with that parliament's fixed reference for the same topic. Empty cells have insufficient data.")
        elif selected_topics:
            st.info("The selected topics have insufficient comparable data in this year.")
    else:
        st.caption("This profile has no observed topic labels for a heatmap.")
    return "international", filters


def _category_ranking(rows: list[dict], category: str, category_label: str, label: str) -> None:
    if not rows:
        st.info("No categories match the active filters in this parliament.")
        return
    sort_column, limit_column = st.columns([2, 1])
    with sort_column:
        order = st.selectbox("Rank by", ("Highest average score", "Lowest average score", "Scored speeches"),
                             key=f"{category}_order")
    with limit_column:
        limit = st.selectbox("Categories to show", (10, 5, 20), key=f"{category}_limit")
    by_volume = order == "Scored speeches"
    field = "n" if by_volume else "mean"
    ranked = sorted(
        (row for row in rows if row.get(field) is not None),
        key=lambda row: row[field], reverse=order != "Lowest average score",
    )
    if ranked:
        _figure(bar_chart(
            ranked[:limit], x=category, y=field, n=None if by_volume else "n",
            x_label="", y_label="Scored speeches" if by_volume else label, horizontal=True,
            value_format=",d" if by_volume else ".3f",
        ), f"{category}_ranking")
    else:
        st.info("No category has enough scored speeches to display an average.")
    with st.expander(f"{category_label} data"):
        table_rows = ranked + [row for row in rows if row.get(field) is None]
        _table(table_rows, {category: category_label, "n": "Scored", "mean": label,
                            "ci_low": "95% CI lower", "ci_high": "95% CI upper"})


def _insights(fetch: Fetch, filters: dict, metric: str, label: str, available: dict, coverage: list[dict]) -> tuple[str, dict]:
    _hero("Insights and explanatory factors", "Investigate sustained changes, unusual years, and characteristics associated with expressive tone.")
    st.caption(_context(coverage, filters))
    st.subheader("Discovered findings")
    findings = fetch("findings", filters, metric)
    finding_labels = {
        "largest_increase": "Annual increases", "largest_decrease": "Annual decreases", "spike": "Unusual years",
        "largest_topic_gap": "Topic differences", "largest_political_group_gap": "Political group differences",
        "sustained_topic_change": "Sustained topic changes", "persistent_adjusted_trend": "Trends after topic adjustment",
    }
    first_of_kind = {}
    for finding in findings:
        first_of_kind.setdefault(finding["kind"], finding)
    selected = st.selectbox("Finding type", ("Highlights", *first_of_kind),
                            format_func=lambda kind: finding_labels.get(kind, kind), key="finding_type")
    shown = list(first_of_kind.values()) if selected == "Highlights" else [item for item in findings if item["kind"] == selected]
    _finding_cards(shown, 12)
    st.subheader("Unusual years")
    spikes = fetch("spikes", filters, metric)
    if spikes:
        _table(spikes, {"parliament": "Parliament", "year": "Year", "n": "Scored", "direction": "Direction",
                        "mean": "Year mean", "expected": "Expected mean", "robust_z": "Robust deviation",
                        "limitation": "Interpretation"})
    else:
        st.caption("No unusual year met the robust deviation and sample thresholds.")
    st.subheader("Associated features")
    if st.checkbox("Calculate feature associations", help="An uncached query scans the selected speech features."):
        with st.spinner("Calculating within-parliament associations…"):
            factors = fetch("factors", filters, metric)
        if _has_values(factors, "correlation"):
            display = sorted(factors, key=lambda row: abs(row.get("correlation") or 0), reverse=True)
            _figure(bar_chart(display[:14], x="factor_label", y="correlation", group="parliament", n="n",
                              x_label="Feature", y_label="Correlation", horizontal=True, baseline=True), "factor_chart")
            _table(display, {"parliament": "Parliament", "factor_label": "Feature", "n": "Scored pairs",
                             "correlation": "Correlation", "ci_low": "95% CI lower", "ci_high": "95% CI upper",
                             "limitation": "Interpretation"})
            st.caption("Associations can reflect confounding, measurement choices or repeated speakers. The source records observed speech features, and several can reflect how the proceedings were transcribed.")
        else:
            st.caption("No available feature passed the paired-sample requirements for this selection.")

    parliaments = sorted({row["parliament"] for row in coverage})
    if available.get("political_groups") and parliaments:
        st.subheader("Political groups within parliaments")
        parliament = st.selectbox("Parliament for political group breakdown", parliaments, key="group_parliament")
        groups = fetch("groups", {**filters, "parliaments": [parliament]}, metric)
        _category_ranking(groups, "political_group", "Political group", label)
        st.caption("Group averages describe differences in measured speech tone within a chamber. The data do not establish ideological polarization.")

    if available.get("topics") and parliaments:
        st.subheader("Topics within a parliament")
        parliament = st.selectbox("Parliament for topic breakdown", parliaments, key="topic_parliament")
        topics = fetch("topics", {**filters, "parliaments": [parliament]}, metric)
        _category_ranking(topics, "topic", "Topic", label)
    return "insights", filters


def _methodology(analytics: Analytics, metric: str, label: str, profile: str) -> None:
    _hero("Methodology", "Trace what is measured, how comparisons are made, and where uncertainty remains.")
    st.subheader("Data and measurement")
    if profile == "public":
        st.markdown("ParlaCAP supplies dated parliamentary speeches with machine-coded topic and sentiment, plus chamber, language and political group metadata. The underlying ParlaSent sentiment prediction serves as a valence proxy. [ParlaCAP data and CC BY 4.0 license](https://doi.org/10.23669/1ZTELP) · [ParlaSent model card](https://huggingface.co/classla/xlm-r-parlasent)")
    else:
        st.write("The competition data supply derived linguistic measures and identifiers. NRC lexicon scores represent measure-specific proxies for valence and arousal. Aligned Task 1 predictions are separate estimates with their own coverage and definition.")
    st.markdown(f"**Selected measure · {label}**")
    methods = analytics.get_methodology(metric)
    definitions = methods.get("metrics", {})
    if isinstance(definitions, dict):
        definition = definitions.get(metric, {})
        if isinstance(definition, dict):
            for field in ("definition", "units", "source", "interpretation"):
                if definition.get(field):
                    st.markdown(f"**{field.capitalize()}**  ")
                    st.write(definition[field])
    st.subheader("KPI definitions")
    for name, description in methods.get("kpis", {}).items():
        st.markdown(f"**{name}**")
        st.write(description)
    with st.expander("Benchmarks, intervals and implementation details"):
        st.json(methods, expanded=False)
    with st.expander("Dataset schema and metric provenance"):
        st.json(analytics.get_dataset_schema(), expanded=False)
    st.subheader("Interpretation and robustness")
    for note in methods.get("measurement_notes", []):
        st.write(note)
    st.markdown("""
- Every speech contributes one observation. Unequal volumes, missing scores, repeated speakers and incomplete calendar years can affect estimates. Intervals are approximate and measurement error is outside their scope.
- International comparisons use each parliament's own reference, so the index measures movement from a local baseline. Differences in language, translation, speaking roles, agenda and model performance can still affect comparisons.
- Topic adjustment holds the reference topic weights fixed and reports the weight covered by supported data. Comparisons may omit topic-year cells below the minimum sample.
- Changes, differences and associations describe discourse in the available records. Private emotions, ideological polarization and causal effects require independent evidence.
""")
    st.subheader("Computational efficiency")
    st.write("Preparation runs on CPU and stores projected columns and reusable aggregates. Interactive views read the prepared database. The optional assistant uses the same deterministic analytics and receives compact summaries.")


def _assistant(analytics: Analytics, profile: str, context: dict, ui_key: str) -> None:
    available = provider_available(analytics)
    st.caption("LLM-assisted analytics · validated tools" if available else "Deterministic assistant · no LLM required")
    if available:
        st.caption("The configured provider receives your question and public aggregates. Keep restricted material and speech transcripts out of the conversation.")
    history = st.session_state.setdefault(f"{profile}_chat", [])
    with st.container(height=320, border=True):
        if not history:
            st.write("Ask about the selected data, request a chart, or try a suggested question.")
        for index, message in enumerate(history[-12:]):
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message.get("tools"):
                    st.caption("Evidence · " + ", ".join(message["tools"]))
                if available and message.get("mode") == "deterministic":
                    st.caption("Deterministic response")
                if message.get("chart") is not None:
                    _figure(message["chart"], f"{ui_key}_reply_{index}")
    with st.form(f"{ui_key}_ask", clear_on_submit=True, border=False):
        suggested = st.selectbox("Suggested questions", ("Choose a question", *PREDEFINED_QUESTIONS), key=f"{ui_key}_suggestions")
        typed = st.text_input("Your question", placeholder="Ask about the current selection", max_chars=1200, key=f"{ui_key}_input")
        submitted = st.form_submit_button("Ask ParliaScope", type="primary", use_container_width=True)
    if submitted:
        question = typed.strip() or (suggested if suggested in PREDEFINED_QUESTIONS else "")
        if not question:
            st.info("Enter a question or choose an example.")
            return
        dialogue = [{"role": item["role"], "content": item["content"], "profile": profile,
                     "mode": item.get("mode")} for item in history[-8:]]
        with st.spinner("Retrieving evidence…"):
            reply = run_assistant(analytics, question, filters=context["filters"], chart_context=context, history=dialogue)
        history.extend([
            {"role": "user", "content": question, "mode": reply.mode},
            {"role": "assistant", "content": reply.text, "chart": reply.chart,
             "tools": reply.tools, "mode": reply.mode},
        ])
        del history[:-24]
        st.rerun()


def main() -> None:
    """Load the selected profile, execute the active view, and share its context with chat."""
    st.set_page_config(page_title="ParliaScope AI", page_icon="🏛️", layout="wide")
    _load_server_settings()
    st.markdown(STYLE, unsafe_allow_html=True)
    with st.sidebar:
        st.markdown('<div class="scope-brand"><span class="scope-icon" aria-hidden="true">P</span>'
                    '<strong>ParliaScope AI</strong><small>Parliamentary emotion observatory</small></div>',
                    unsafe_allow_html=True)

    nav, quick = st.columns([5, 1], gap="small")
    with nav:
        page = st.radio("Dashboard navigation", tuple(VIEWS), horizontal=True,
                        label_visibility="collapsed", key="scope_page")
    if VIEWS[page] == "live":
        # Keep the corpus widgets' values while their sidebar is hidden.
        corpus_keys = ["data_profile"]
        for profile in PROFILES:
            corpus_keys.extend(f"{profile}_{key}" for key, _ in CORPUS_FILTERS)
            corpus_keys.extend((f"{profile}_years", f"{profile}_metric"))
        for key in corpus_keys:
            if key in st.session_state:
                st.session_state[key] = st.session_state[key]
        _hero("Live demo", "Replay synthetic parliamentary speeches batch by batch and watch the analysis update.")
        render_live_demo(_figure)
        return

    data_dir = Path(os.environ.get("PARLIASCOPE_DATA_DIR", ROOT / "data"))
    drive_url = os.environ.get("PARLIASCOPE_PUBLIC_DB_URL", "").strip()
    if drive_url and not (data_dir / "public.sqlite").is_file():
        try:
            _provision_public_database(data_dir.resolve(), drive_url)
        except PublicDatabaseDownloadError as error:
            st.error(f"Public database setup failed. {error}")
            return
    built = [profile for profile in PROFILES if (data_dir / f"{profile}.sqlite").is_file()]
    if not built:
        _hero("ParliaScope AI", "Explore how parliamentary language changes across chambers, years and topics.")
        st.warning("The local analytics database needs to be prepared before the dashboard can open.")
        st.markdown("Run this command from the `task2` directory, then restart the app.")
        st.code("python -m scripts.prepare_data --profile public", language="bash")
        return
    profile = st.sidebar.selectbox("Data source", built, format_func=PROFILES.__getitem__, key="data_profile")
    db_path = data_dir / f"{profile}.sqlite"
    version = db_path.stat().st_mtime_ns
    try:
        analytics = _analytics(str(db_path), version)
        available = analytics.get_available_filters()
    except (OSError, ValueError, sqlite3.Error) as error:
        st.error(f"The analytics database could not be opened. Run data preparation again. ({error})")
        return

    def fetch(task: str, filters: dict, metric: str) -> Any:
        return _data(str(db_path), version, task, filters, metric)

    filters = _filters(profile, available)
    metric_options = available.get("metrics", [])
    if not metric_options:
        st.warning("This database has no usable emotionality metric.")
        return
    definitions = metric_options if isinstance(metric_options, dict) else {}
    metric = st.sidebar.selectbox("Emotionality measure", list(metric_options),
                                  index=list(metric_options).index("valence") if "valence" in metric_options else 0,
                                  format_func=lambda key: _metric_label(key, definitions), key=f"{profile}_metric")
    label = _metric_label(metric, definitions)
    if analytics.metadata.get("partial"):
        st.warning("This database contains a row-limited sample prepared for testing. Rebuild without a row limit for analysis.")
    view = VIEWS[page]
    effective = filters
    coverage = fetch("coverage", filters, metric)

    if view == "overview":
        _overview(fetch, filters, metric, label, coverage)
    elif view == "temporal":
        view, effective = _temporal(fetch, filters, metric, label, coverage, available)
    elif view == "international":
        view, effective = _international(fetch, filters, metric, label, available)
    elif view == "insights":
        view, effective = _insights(fetch, filters, metric, label, available, coverage)
    elif view == "studio":
        _hero("Chart studio", "Choose an analysis and visualise the filtered data. Add charts to compare them side by side.")
        render_chart_studio(fetch, filters, metric, label, available, coverage, profile, _figure)
    elif view == "methodology":
        _methodology(analytics, metric, label, profile)
    else:
        _hero("AI analytics assistant", "Ask about the selected data and request additional evidence or a chart.")
        previous = st.session_state.get(f"{profile}_last_view", {})
        view = previous.get("view", "overview")
        if previous.get("filters") == filters and previous.get("metric") == metric:
            effective = previous.get("effective", filters)
        st.caption("Chart context · " + view.replace("_", " ").capitalize())
        _assistant(analytics, profile, {"view": view, "metric": metric, "filters": effective}, "assistant_page")

    if page != "AI assistant":
        st.session_state[f"{profile}_last_view"] = {"view": view, "metric": metric, "filters": filters,
                                                     "effective": effective}
        with quick.popover("Ask ParliaScope", use_container_width=True):
            _assistant(analytics, profile, {"view": view, "metric": metric, "filters": effective}, "quick_assistant")
    st.divider()
    st.caption(f"ParliaScope AI · Hi! PARIS Hi!ckathon 2026 · {PROFILES[profile]}")


if __name__ == "__main__":
    main()
