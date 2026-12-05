"""Market Chaos & Phase-Space Dashboard.

Run with:
    streamlit run app.py

Requires:
    streamlit, plotly, pandas, numpy
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from chaos_metrics import SURROGATE_COUNT, surrogate_bands, window_metrics
from data_feed import FeedConfig, MarketFeed, chaos_noise_reference
from series_io import (
    MAX_ROWS,
    MAX_UPLOAD_MB,
    TRANSFORMS,
    SeriesError,
    default_transform,
    guess_columns,
    prepare_series,
    read_csv,
)
from utils import (
    DEFAULT_SYMBOL,
    DEFAULT_WINDOW,
    INITIAL_SAMPLE_TICKS,
    MAX_WINDOW,
    METRIC_LABELS,
    METRIC_WINDOW,
    MarketBuffer,
    band_table,
    format_metric,
    format_percent,
    format_price,
)

st.set_page_config(
    page_title="Market Chaos & Phase-Space Dashboard",
    page_icon="\U0001f4c9",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Market Chaos & Phase-Space Dashboard")
st.caption(
    "A teaching explorer for chaos versus noise: a simulated market feed, two reference "
    "signals and your own CSV series, each compared with surrogate data. Not a chaos "
    "detector and not a trading tool. No live market data or API keys."
)

defaults = FeedConfig()

with st.sidebar:
    st.header("Controls")
    symbol = st.text_input("Symbol label", value=DEFAULT_SYMBOL, key="symbol")
    window = st.number_input(
        "Chart window (ticks)", min_value=100, max_value=MAX_WINDOW,
        value=DEFAULT_WINDOW, step=100, key="window",
    )
    running = st.toggle("Play simulation", value=True, key="running")
    st.divider()
    st.subheader("Market simulation")
    drift = st.number_input(
        "Drift (per tick)", min_value=-0.01, max_value=0.01,
        value=defaults.drift, step=0.0001, format="%.4f", key="drift",
    )
    vol_regime = st.selectbox(
        "Volatility setting", options=["low", "medium", "high"], index=1, key="volatility",
    )
    noise = st.slider(
        "Observation noise", min_value=0.0, max_value=0.01, value=defaults.noise_level,
        step=0.001, format="%.3f", key="noise",
        help="Random error added to the reported price. It does not move the price itself.",
    )
    restart = st.button("Restart replay", width="stretch", type="primary", key="restart")

config = FeedConfig(drift=drift, vol_regime=vol_regime, noise_level=noise, seed=42)
if restart or "feed" not in st.session_state:
    feed = MarketFeed(config)
    buffer = MarketBuffer(window=int(window))
    now = pd.Timestamp.now("UTC").floor("s")
    for offset in range(INITIAL_SAMPLE_TICKS, 0, -1):
        buffer.append(feed.next_tick(now - pd.Timedelta(seconds=offset)))
    st.session_state["feed"] = feed
    st.session_state["market_buffer"] = buffer

feed = st.session_state["feed"]
feed.config = config
buffer = st.session_state["market_buffer"]
buffer.resize(int(window))


@st.fragment(run_every=1.0 if running else None)
def _live():
    now = pd.Timestamp.now("UTC").floor("s")
    if running and now > buffer.ticks[-1].timestamp:
        buffer.append(feed.next_tick(now))
    df = buffer.to_dataframe()
    prices = df["price"].to_numpy(dtype=np.float64)
    returns = df["return"].to_numpy(dtype=np.float64)
    vols = df["volatility"].to_numpy(dtype=np.float64)
    n = len(df)
    current_price = float(prices[-1])
    current_return = float(returns[-1])
    metric_returns = returns[-METRIC_WINDOW:]
    metrics = window_metrics(metric_returns)
    last_tick = buffer.ticks[-1].timestamp
    label = symbol.strip() or DEFAULT_SYMBOL
    col1, col2, col3, col4, col5 = st.columns([1.6, 1, 1, 1, 1])
    with col1:
        st.metric(label=f"{label} simulated price", value=format_price(current_price), delta=format_percent(current_return))
    with col2:
        st.metric(label="Lyapunov (per step)", value=format_metric(metrics["lyapunov"], 3))
    with col3:
        st.metric(label="Hurst (DFA)", value=format_metric(metrics["hurst"], 2))
    with col4:
        st.metric(label="Corr. Dim.", value=format_metric(metrics["corr_dim"], 2))
    with col5:
        st.metric(label="SampEn", value=format_metric(metrics["sampen"], 2))
    st.caption(
        f"{n}/{buffer.window} chart ticks · "
        f"{len(metric_returns)} metric ticks · Last tick {last_tick:%H:%M:%S} UTC"
    )
    price_fig = go.Figure()
    price_fig.add_trace(go.Scatter(x=df["timestamp"], y=df["price"], mode="lines", name="Price", line=dict(color="#3b82f6", width=2)))
    price_fig.update_layout(title="Simulated price", xaxis_title="Time (UTC)", yaxis_title="Price", height=260, margin=dict(l=40, r=20, t=40, b=30), hovermode="x unified")
    if n > 2:
        phase_fig = go.Figure()
        phase_fig.add_trace(go.Scatter(x=returns[:-1], y=returns[1:], mode="markers", marker=dict(size=4, color=np.arange(n - 1), colorscale="Viridis", showscale=True, colorbar=dict(title="Time"), line=dict(width=0.3, color="#475569")), name="Delay embedding"))
        phase_fig.update_layout(title="Phase space: consecutive returns", xaxis_title="Log return at t−1", yaxis_title="Log return at t", height=260, margin=dict(l=40, r=20, t=40, b=30), showlegend=False)
        price_panel, phase_panel = st.columns(2)
        price_panel.plotly_chart(price_fig, width="stretch", key="price")
        phase_panel.plotly_chart(phase_fig, width="stretch", key="phase")
    rv_fig = go.Figure()
    rv_fig.add_trace(go.Scatter(x=vols, y=returns, mode="markers", marker=dict(size=5, color=returns, colorscale="RdBu", cmin=-float(np.abs(returns).max()) if len(returns) else -1, cmax=float(np.abs(returns).max()) if len(returns) else 1, showscale=True, colorbar=dict(title="Return"), line=dict(width=0.3, color="#475569")), name="Returns vs. vol"))
    rv_fig.add_hline(y=0, line_dash="dot", line_color="#64748b", line_width=1)
    rv_fig.update_layout(title="Returns vs. simulated volatility", xaxis_title="Volatility (\u03c3 of the tick)", yaxis_title="Log return", height=260, margin=dict(l=40, r=20, t=40, b=30))
    st.plotly_chart(rv_fig, width="stretch", key="returns")


REFERENCE_EXPECTED = {
    "logistic_map": ["0.69 (ln 2)", "about 0.5", "about 1", "about 0.64"],
    "uniform_noise": ["– (no value)", "about 0.5", "just under 3", "about 2.2"],
}
EXAMPLES_DIR = Path(__file__).resolve().parent / "examples"
EXAMPLES = {
    "Example: logistic map (chaos)": "logistic_map.csv",
    "Example: AR(1) (linear noise with memory)": "ar1.csv",
    "Example: GARCH returns (volatility clustering)": "volatility_clustering.csv",
    "Example: simulated prices": "simulated_prices.csv",
}
UPLOAD = "Upload a CSV file"
TRANSFORM_LABELS = {
    "as is": "Use the values as they are",
    "log returns": "Log returns",
    "first differences": "First differences",
}
BANDS_HELP = (
    f"Each metric is also computed on {SURROGATE_COUNT} shuffled and {SURROGATE_COUNT} IAAFT "
    "copies of the same values (seed 0). **Shuffled** keeps the values and drops their order: "
    "the null of independent draws. **IAAFT** keeps the values and about the same spectrum: "
    "the null of linear noise with memory. The p-value is a two-sided rank test. A value above "
    "or below every copy has p = 0.05 when all 39 copies give a value. Copies with no value "
    "are left out, so then p is larger (0.10 with 19 copies). For the Lyapunov exponent, no "
    "value counts as the lowest value, so all 39 copies count. p near 1 means the value sits "
    "in the middle. Leaving the shuffled range only says "
    "the series has memory. Leaving the IAAFT range says it is not plain linear noise. "
    "Volatility clustering does that too (see the GARCH example), so it is not proof of chaos. "
    "Even plain linear noise leaves at least one of the four IAAFT ranges in up to 7.5% of "
    "windows (about 1 in 13). The Lyapunov value is shown only if no IAAFT copy gives a value too."
)


@st.cache_data(max_entries=32, show_spinner=False)
def compare_with_surrogates(values: np.ndarray) -> tuple[dict, dict]:
    """Shuffled and IAAFT bands for the four metrics (seeded, so cached safely)."""
    return surrogate_bands(values, "shuffle"), surrogate_bands(values, "iaaft")


@st.cache_data
def reference_metrics():
    return [window_metrics(values) for values in chaos_noise_reference()]


def show_bands(container, values: np.ndarray, include_estimate: bool = True) -> None:
    with st.spinner(f"Computing the metrics on {2 * SURROGATE_COUNT} surrogate series..."):
        shuffled, iaaft = compare_with_surrogates(values)
    container.table(band_table(shuffled, iaaft, include_estimate=include_estimate))


def show_series(series, source: str) -> None:
    """Charts, metrics and surrogate bands for one loaded series."""
    n = len(series.values)
    length = min(METRIC_WINDOW, n)
    end = n
    if n > length:
        end = st.slider(
            f"Analysis window: the {length} values ending at value number", min_value=length,
            max_value=n, value=n, key=f"window_end_{source}",
        )
    window = series.values[end - length : end]
    start_date, end_date = series.dates[end - length], series.dates[end - 1]
    st.caption(
        f"{n} values of {series.column!r} ({TRANSFORM_LABELS[series.transform].lower()}). "
        f"The metrics use {length} of them, from {start_date:%Y-%m-%d} to {end_date:%Y-%m-%d}."
    )
    series_fig = go.Figure(go.Scatter(
        x=series.dates, y=series.values, mode="lines", line=dict(color="#3b82f6", width=1.5),
    ))
    series_fig.add_vrect(x0=start_date, x1=end_date, fillcolor="#f59e0b", opacity=0.15, line_width=0)
    series_fig.update_layout(
        title="Series (shaded: analysis window)", height=280, margin=dict(l=40, r=20, t=40, b=30),
    )
    phase_fig = go.Figure(go.Scatter(
        x=window[:-1], y=window[1:], mode="markers", marker=dict(size=4, color="#2563eb"),
    ))
    phase_fig.update_layout(
        title="Phase space: each value against the next", xaxis_title="Value at t",
        yaxis_title="Value at t+1", height=280, margin=dict(l=40, r=20, t=40, b=30),
    )
    left, right = st.columns([3, 2])
    left.plotly_chart(series_fig, width="stretch", key="series_chart")
    right.plotly_chart(phase_fig, width="stretch", key="series_phase")
    st.markdown("**Metrics of the window, next to their surrogate ranges**")
    show_bands(st, window)
    st.caption(BANDS_HELP)


market_tab, reference_tab, series_tab = st.tabs(
    ["Market simulation", "Chaos vs. noise", "Your series"]
)
with market_tab:
    _live()
    st.markdown("**Compare the metric window with surrogates**")
    compare = st.toggle(
        f"Compute surrogate ranges for the latest {METRIC_WINDOW} returns (takes a few seconds)",
        key="market_bands", disabled=running,
        help="Pause the simulation first, so the window stays still.",
    )
    if running:
        st.caption("Pause the simulation to compare the window with surrogates.")
    elif compare:
        latest = np.array([tick.return_ for tick in buffer.ticks])[-METRIC_WINDOW:]
        show_bands(st, latest)
        st.caption(BANDS_HELP)
    with st.expander("How to read the metrics"):
        st.markdown("""
| Metric | What this dashboard estimates |
|--------|-------------------------------|
| **Lyapunov exponent** | How fast two similar stretches of returns drift apart, per step (one tick). A dash means no clear rate was found. That is the normal result for noise, including this simulation. |
| **Hurst (DFA)** | Whether returns tend to continue (above 0.5) or reverse (below 0.5). Memoryless returns average about 0.5, but single windows vary: the standard deviation is 0.07 at 256 ticks and 0.11 at 120. |
| **Correlation dimension** | How many directions the returns spread into. Noise gets close to 3, the number of values per point. |
| **Sample entropy** | How irregular the returns are. Higher means fewer patterns repeat. |

All four metrics use returns, not prices, because even a random price walk looks structured. The Lyapunov estimate suits series that jump from value to value, like the logistic map. Series that change slowly always give a dash. Series that go up and down at almost every step usually do too, even when they are chaotic. Random swings with a very sharp rhythm can still give a false value: at worst in 8% of 120-tick windows and 3% of 256-tick windows. Neither the metrics nor the phase-space plot can tell whether a market is chaotic.
""")

with reference_tab:
    st.subheader("What does deterministic chaos look like?")
    st.markdown(
        "These are synthetic signals, not market prices. Plot each point against the next. "
        "The logistic map follows a curve even though the sequence is chaotic; "
        "independent noise has no such update rule and spreads across the plot."
    )
    st.markdown(
        "The tables compare each estimate with the value to expect. Three metrics tell the two "
        "signals apart. The Hurst exponent does not: it only sees straight-line links between "
        "values, and neither signal has any."
    )
    for panel, values, metrics, title, color, key in zip(
        st.columns(2), chaos_noise_reference(), reference_metrics(),
        ("Logistic map (r = 4)", "Independent uniform noise"), ("#2563eb", "#b45309"),
        ("logistic_map", "uniform_noise"),
    ):
        fig = go.Figure(go.Scatter(
            x=values[:-1], y=values[1:], mode="markers", marker=dict(size=5, color=color),
        ))
        fig.update_layout(
            title=title, xaxis_title="Value at t", yaxis_title="Value at t+1", height=320,
            margin=dict(l=35, r=20, t=45, b=35),
        )
        fig.update_xaxes(range=[-0.02, 1.02])
        fig.update_yaxes(range=[-0.02, 1.02])
        panel.plotly_chart(fig, width="stretch", key=key)
        panel.table(pd.DataFrame(
            {
                "Estimate": [format_metric(metrics[name], 2) for name in METRIC_LABELS],
                "Expected": REFERENCE_EXPECTED[key],
            },
            index=pd.Index(METRIC_LABELS.values(), name="Metric"),
        ))
        panel.markdown("**Ranges on surrogates of the same values**")
        show_bands(panel, values, include_estimate=False)
    st.caption(
        BANDS_HELP + " Here the logistic map leaves both ranges for three metrics. Its Hurst "
        "exponent stays inside: the map has no linear memory, so neither null differs there. "
        "The noise stays inside every range."
    )

with series_tab:
    st.subheader("Look at your own series")
    st.markdown(
        "Load a CSV file with a date column and a value column, or pick an example. "
        "The file is read in memory and not stored. Nothing is downloaded from the internet. "
        "This is a teaching tool, **not a chaos detector** and not a trading signal."
    )
    source = st.radio("Data", [*EXAMPLES, UPLOAD], key="source", horizontal=True)
    data = None
    if source == UPLOAD:
        uploaded = st.file_uploader(
            f"CSV file (up to {MAX_UPLOAD_MB} MB and {MAX_ROWS:,} rows) with a header row, "
            "for example: date,close",
            type=["csv", "txt"], key="upload",
        )
        if uploaded is None:
            st.info("Choose a file to begin. The examples above show the expected layout.")
        else:
            data = uploaded.getvalue()
    else:
        data = (EXAMPLES_DIR / EXAMPLES[source]).read_bytes()

    if data is not None:
        series = None
        try:
            table = read_csv(data)
        except SeriesError as error:
            st.error(str(error))
        else:
            guessed_date, guessed_value = guess_columns(table)
            columns = list(table.columns)
            date_col, value_col, transform_col = st.columns(3)
            date_column = date_col.selectbox(
                "Date column", columns, index=columns.index(guessed_date),
                key=f"date_column_{source}",
            )
            value_column = value_col.selectbox(
                "Value column", columns, index=columns.index(guessed_value),
                key=f"value_column_{source}",
            )
            transform = transform_col.radio(
                "Transform", TRANSFORMS, index=TRANSFORMS.index(default_transform(value_column)),
                format_func=TRANSFORM_LABELS.get, key=f"transform_{source}_{value_column}",
                help="Prices usually need log returns. A series that already moves around a "
                "steady level, like returns or the examples, can be used as it is.",
            )
            try:
                series = prepare_series(table, date_column, value_column, transform)
            except SeriesError as error:
                st.error(str(error))
        if series is not None:
            for note in series.notes:
                st.info(note)
            show_series(series, source)
