"""Accessible Plotly figures for the observatory, reports, and assistant."""

from collections.abc import Iterable, Mapping
from typing import Any

import plotly.graph_objects as go

COLORS = ("#116B64", "#3557A9", "#A14051", "#946305", "#715297", "#276480", "#4A6D37")
INK = "#182D46"
MUTED = "#52657A"
GRID = "#E3EDF3"
CHART_CONFIG = {"displaylogo": False, "scrollZoom": False, "responsive": True}


def _layout(
    figure: go.Figure, title: str, *, x_label: str, y_label: str, height: int = 380
) -> go.Figure:
    figure.update_layout(
        template="plotly_white",
        title=dict(text=title, x=0.02, xanchor="left", font=dict(size=18)),
        font=dict(family="Inter, Segoe UI, Arial, sans-serif", size=13, color=INK),
        legend=dict(orientation="h", yanchor="top", y=-0.24, x=0, title_text=""),
        margin=dict(l=18, r=24, t=57 if title else 25, b=50),
        height=height,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        hoverlabel=dict(bgcolor=INK, font_color="#FFFFFF", align="left"),
    )
    figure.update_xaxes(title_text=x_label, gridcolor=GRID, zeroline=False, automargin=True)
    figure.update_yaxes(title_text=y_label, gridcolor=GRID, zeroline=False, automargin=True)
    return figure


def _series(rows: Iterable[Mapping[str, Any]], group: str | None) -> dict[str, list[Mapping[str, Any]]]:
    split: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        label = str(row[group]) if group and row.get(group) is not None else "Selection"
        split.setdefault(label, []).append(row)
    return split


def _label(field: str) -> str:
    return field.replace("_", " ").capitalize()


def line_chart(
    rows: Iterable[Mapping[str, Any]], *, x: str, y: str, group: str | None = None,
    n: str | None = None, ci_low: str | None = None, ci_high: str | None = None,
    title: str = "", x_label: str | None = None, y_label: str | None = None,
    baseline: bool = False, range_slider: bool = False, value_format: str = ".3f",
) -> go.Figure:
    """Plot series with optional intervals, sample counts, and a zero reference line."""
    figure = go.Figure()
    for index, (label, values) in enumerate(_series(rows, group).items()):
        by_x = {row[x]: row for row in values if row.get(x) is not None}
        keys = sorted(by_x)
        if x == "year" and keys and all(isinstance(key, int) for key in keys):
            keys = list(range(keys[0], keys[-1] + 1))
        selected = [by_x.get(key, {}) for key in keys]
        color = COLORS[index % len(COLORS)]
        error = None
        if ci_low and ci_high:
            error = dict(
                symmetric=False,
                array=[max(0, row[ci_high] - row[y]) if row.get(ci_high) is not None
                       and row.get(y) is not None else None for row in selected],
                arrayminus=[max(0, row[y] - row[ci_low]) if row.get(ci_low) is not None
                            and row.get(y) is not None else None for row in selected],
                color=color, thickness=1, width=3,
            )
        template = f"%{{x}}<br>%{{y:{value_format}}}"
        if n:
            template += "<br>Scored speeches: %{customdata:,d}"
        figure.add_scatter(
            x=keys, y=[row.get(y) for row in selected], name=label,
            mode="lines+markers", connectgaps=False,
            line=dict(color=color, width=2.7, dash=("solid", "dash", "dot")[index % 3]),
            marker=dict(size=7, symbol=("circle", "square", "diamond", "triangle-up")[index % 4]),
            error_y=error, customdata=[row.get(n) for row in selected] if n else None,
            hovertemplate=template + "<extra>%{fullData.name}</extra>",
            showlegend=bool(group),
        )
    if baseline:
        figure.add_hline(y=0, line=dict(color=MUTED, dash="dot", width=1.5))
    if x == "year":
        if range_slider:
            figure.update_xaxes(tickformat="d", rangeslider=dict(visible=True, thickness=0.11))
        else:
            figure.update_xaxes(dtick=1, tickformat="d")
    _layout(figure, title, x_label=x_label or _label(x), y_label=y_label or _label(y))
    if range_slider and group:
        figure.update_layout(legend=dict(y=1.02, yanchor="bottom"))
    return figure


def speech_coverage_chart(
    rows: Iterable[Mapping[str, Any]], *, category: str, as_share: bool = False,
) -> go.Figure:
    """Compare scored and unscored speeches by chamber or year."""
    data = list(rows)
    by_year = category == "year"
    axis_label = "Share of speeches" if as_share else "Speeches"
    tickformat = ".0%" if as_share else ",d"
    categories = [row[category] for row in data]
    category_hover = "%{x:d}" if by_year else "%{y}"
    share_hover = " · %{y:.1%}" if by_year else " · %{x:.1%}"
    figure = go.Figure()
    for field, label, color in (("n", "Scored", COLORS[0]), ("missing", "Unscored", "#8095AA")):
        counts = [row[field] for row in data]
        amounts = [
            row[field] / row["speech_count"] if row["speech_count"] else 0
            for row in data
        ] if as_share else counts
        figure.add_bar(
            x=categories if by_year else amounts, y=amounts if by_year else categories,
            name=label, marker_color=color, orientation="v" if by_year else "h",
            customdata=counts,
            hovertemplate=(
                category_hover + "<br>%{customdata:,d} speeches" + (share_hover if as_share else "")
                + "<extra>%{fullData.name}</extra>"
            ),
        )
    figure.update_layout(barmode="stack", bargap=0.28)
    if by_year:
        figure.update_xaxes(tickformat="d", rangeslider=dict(visible=len(data) > 1, thickness=0.11))
        figure.update_yaxes(rangemode="tozero", tickformat=tickformat)
        _layout(figure, "", x_label="Year", y_label=axis_label)
        figure.update_layout(legend=dict(y=1.02, yanchor="bottom"))
        return figure
    figure.update_yaxes(autorange="reversed")
    figure.update_xaxes(tickformat=tickformat)
    if as_share:
        figure.update_xaxes(range=[0, 1])
    return _layout(figure, "", x_label=axis_label, y_label="", height=max(300, 125 + len(data) * 34))


def bar_chart(
    rows: Iterable[Mapping[str, Any]], *, x: str, y: str, group: str | None = None,
    n: str | None = None, title: str = "", x_label: str | None = None,
    y_label: str | None = None, horizontal: bool = False, baseline: bool = False,
    value_format: str = ".3f",
) -> go.Figure:
    """Plot solo or grouped bars from categorical x values and numeric y values."""
    figure = go.Figure()
    split = _series(rows, group)
    categories = list(dict.fromkeys(row.get(x) for values in split.values() for row in values))
    for index, (label, values) in enumerate(split.items()):
        category = [row.get(x) for row in values]
        number = [row.get(y) for row in values]
        template = f"%{{y}}<br>%{{x:{value_format}}}" if horizontal else f"%{{x}}<br>%{{y:{value_format}}}"
        if n:
            template += "<br>Scored speeches: %{customdata:,d}"
        figure.add_bar(
            x=number if horizontal else category, y=category if horizontal else number,
            name=label, orientation="h" if horizontal else "v", showlegend=bool(group),
            marker_color=COLORS[index % len(COLORS)],
            customdata=[row.get(n) for row in values] if n else None,
            hovertemplate=template + "<extra>%{fullData.name}</extra>",
        )
    if horizontal:
        figure.update_yaxes(categoryorder="array", categoryarray=list(reversed(categories)))
        if baseline:
            figure.add_vline(x=0, line=dict(color=MUTED, dash="dot", width=1.5))
    else:
        figure.update_xaxes(categoryorder="array", categoryarray=categories)
        if x == "year":
            figure.update_xaxes(tickformat="d")
        if baseline:
            figure.add_hline(y=0, line=dict(color=MUTED, dash="dot", width=1.5))
    figure.update_layout(barmode="group", bargap=0.27)
    return _layout(
        figure, title, x_label=(y_label or _label(y)) if horizontal else (x_label or _label(x)),
        y_label=(x_label or _label(x)) if horizontal else (y_label or _label(y)),
        height=min(930, max(380, 125 + len(categories) * 25)) if horizontal else 380,
    )


def heatmap_chart(
    rows: Iterable[Mapping[str, Any]], *, x: str, y: str, z: str, n: str | None = None,
    title: str = "", z_label: str | None = None,
) -> go.Figure:
    """Plot a symmetric, zero-centered heatmap, with empty cells for unavailable values."""
    by_cell = {(row[x], row[y]): row for row in rows}
    columns = list(dict.fromkeys(key[0] for key in by_cell))
    labels = list(dict.fromkeys(key[1] for key in by_cell))
    cells = [[by_cell.get((col, label), {}) for col in columns] for label in labels]
    values = [[cell.get(z) for cell in row] for row in cells]
    limit = max((abs(value) for row in values for value in row if value is not None), default=1) or 1
    template = "%{x}<br>%{y}<br>%{z:.3f}"
    if n:
        template += "<br>Scored speeches: %{customdata:,d}"
    figure = go.Figure(go.Heatmap(
        x=columns, y=labels, z=values, zmin=-limit, zmax=limit,
        customdata=[[cell.get(n) for cell in row] for row in cells] if n else None,
        colorscale=[[0, "#3557A9"], [0.5, "#F4F6F8"], [1, "#116B64"]],
        xgap=2, ygap=2, hoverongaps=False, hovertemplate=template + "<extra></extra>",
        colorbar=dict(title=dict(text=z_label or _label(z), side="right"), thickness=13),
    ))
    figure.update_yaxes(autorange="reversed")
    if x == "year":
        figure.update_xaxes(tickformat="d")
    return _layout(figure, title, x_label=_label(x), y_label=_label(y), height=max(370, 115 + len(labels) * 23))
