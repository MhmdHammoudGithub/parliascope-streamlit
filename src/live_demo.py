"""Replay synthetic speech batches and analyse the records received so far."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import pandas as pd
from plotly.graph_objects import Figure
import streamlit as st

from src.charts import bar_chart, line_chart

DATASET = Path(__file__).resolve().parents[1] / "demo_data" / "parliament_stream.csv"


@dataclass
class Playback:
    received: int = 0
    deadline: float | None = None

    def start(self, interval: int) -> None:
        self.deadline = monotonic() + interval

    def pause(self) -> None:
        self.deadline = None

    def reset(self) -> None:
        self.pause()
        self.received = 0

    def receive_next(self, total: int) -> None:
        self.received = min(self.received + 1, total)

    def tick(self, interval: int, total: int) -> bool:
        """Deliver at most one batch per tick and report when playback finishes."""
        now = monotonic()
        if self.deadline is None or now < self.deadline:
            return False
        self.receive_next(total)
        if self.received == total:
            self.pause()
            return True
        self.deadline = now + interval
        return False


def _render_received(
    received: pd.DataFrame, latest_batch: int, score: str, render: Callable[[Figure, str], None],
) -> None:
    latest = received.loc[received["batch_id"] == latest_batch]
    metrics = st.columns(3)
    metrics[0].metric("Speeches received", len(received))
    metrics[1].metric(f"Average {score} so far", f"{received[score].mean():.3f}")
    metrics[2].metric(f"Average {score} in latest batch", f"{latest[score].mean():.3f}")

    trend = received.groupby("batch_id")[score].agg(mean="mean", n="size").reset_index()
    topics = received.groupby("topic")[score].agg(mean="mean", n="size").reset_index()
    topics = topics.sort_values("mean", ascending=False)
    label = f"Average {score}"
    limits = [-1, 1] if score == "valence" else [0, 1]

    time_col, topic_col = st.columns(2)
    with time_col:
        trend_figure = line_chart(trend.to_dict("records"), x="batch_id", y="mean", n="n",
                                  title="Score by received batch", x_label="Batch", y_label=label,
                                  baseline=score == "valence")
        trend_figure.update_yaxes(range=limits)
        trend_figure.update_xaxes(dtick=1)
        render(trend_figure, "live_trend")
    with topic_col:
        topic_figure = bar_chart(topics.to_dict("records"), x="topic", y="mean", n="n",
                                 title="Cumulative score by topic", x_label="", y_label=label,
                                 horizontal=True, baseline=score == "valence")
        topic_figure.update_xaxes(range=limits)
        render(topic_figure, "live_topics")

    with st.expander(f"Records in batch {latest_batch}"):
        st.dataframe(latest.drop(columns=["batch_id"]), hide_index=True)


def render_live_demo(render: Callable[[Figure, str], None]) -> None:
    """Read the demo CSV and schedule playback for the current Streamlit session."""
    data = pd.read_csv(DATASET)
    batches = tuple(sorted(data["batch_id"].unique()))
    total = len(batches)
    state = st.session_state.setdefault("live_playback", Playback())
    running = state.deadline is not None
    finished = state.received == total

    def change_interval() -> None:
        if state.deadline is not None:
            state.start(st.session_state["live_interval"])

    speed, measure = st.columns([2, 1])
    with speed:
        interval = st.slider("Seconds between batches", 1, 15, 3, key="live_interval",
                             on_change=change_interval)
    with measure:
        score = st.selectbox("Score to analyse", ("valence", "arousal"), format_func=str.capitalize,
                             key="live_score")

    play, step, reset, download = st.columns([1, 1, 1, 2])
    if running:
        play.button("Pause", key="live_pause", on_click=state.pause)
    else:
        play.button("Resume" if state.received and not finished else "Start", type="primary",
                    key="live_start", on_click=state.start, args=(interval,), disabled=finished)
    step.button("Next batch", key="live_step", on_click=state.receive_next, args=(total,),
                disabled=running or finished)
    reset.button("Reset", key="live_reset", on_click=state.reset, disabled=not running and not state.received)
    download.download_button("Download test CSV", DATASET.read_bytes(), file_name=DATASET.name,
                             mime="text/csv", key="live_download")

    @st.fragment(run_every=0.5 if running else None)
    def update_feed() -> None:
        if state.tick(interval, total):
            st.rerun()
        st.progress(state.received / total, text=f"{state.received} of {total} batches received")
        if not state.received:
            st.info("Start playback or send a batch manually to see the first results.")
            return
        if state.received == total:
            st.success("All batches received. Reset to replay the dataset.")
        received = data.loc[data["batch_id"].isin(batches[:state.received])]
        _render_received(received, batches[state.received - 1], score, render)

    update_feed()
