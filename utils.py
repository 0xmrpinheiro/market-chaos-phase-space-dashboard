"""Rolling market buffer, formatting helpers, and shared constants."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Deque, Optional

import numpy as np
import pandas as pd
from collections import deque


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_WINDOW = 500
MAX_WINDOW = 2000
METRIC_WINDOW = 256
INITIAL_SAMPLE_TICKS = 120
DEFAULT_SYMBOL = "SIM"


# ---------------------------------------------------------------------------
# Rolling buffer backed by a deque for O(1) append/pop
# ---------------------------------------------------------------------------


@dataclass
class Tick:
    timestamp: pd.Timestamp
    price: float
    return_: float
    volatility: float


@dataclass
class MarketBuffer:
    window: int
    ticks: Deque[Tick] = field(default_factory=deque)

    def __post_init__(self) -> None:
        self.ticks = deque(self.ticks, maxlen=self.window)

    def resize(self, window: int) -> None:
        if window != self.window:
            self.ticks = deque(self.ticks, maxlen=window)
            self.window = window

    def append(self, tick: Tick) -> None:
        self.ticks.append(tick)

    def to_dataframe(self) -> pd.DataFrame:
        if not self.ticks:
            return pd.DataFrame(
                columns=["timestamp", "price", "return", "volatility"]
            )
        return pd.DataFrame(
            [
                {
                    "timestamp": t.timestamp,
                    "price": t.price,
                    "return": t.return_,
                    "volatility": t.volatility,
                }
                for t in self.ticks
            ]
        )

    def __len__(self) -> int:
        return len(self.ticks)

    def clear(self) -> None:
        self.ticks.clear()


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def format_price(value: float) -> str:
    return f"{value:,.2f}"


def format_percent(value: float) -> str:
    return f"{value * 100:+.2f}%"


def format_metric(value: Optional[float], ndigits: int = 3) -> str:
    if value is None or not np.isfinite(value):
        return "–"
    return f"{value:.{ndigits}f}"

# ---------------------------------------------------------------------------
# Surrogate bands
# ---------------------------------------------------------------------------

METRIC_LABELS = {
    "lyapunov": "Lyapunov exponent (per step)",
    "hurst": "Hurst (DFA)",
    "corr_dim": "Correlation dimension",
    "sampen": "Sample entropy",
}
METRIC_DIGITS = {"lyapunov": 3, "hurst": 2, "corr_dim": 2, "sampen": 2}


def format_p(value: Optional[float]) -> str:
    return "–" if value is None else f"{value:.3f}"


def format_band(band, ndigits: int = 2) -> str:
    """The range of the metric on the surrogates, in words a reader can check."""
    if band.none_is_lowest:  # Lyapunov: say how often the surrogates had a value at all
        if band.n_valid == 0:
            return f"no value in any of {band.n_surrogates}"
        return f"value in {band.n_valid} of {band.n_surrogates}"
    if band.low is None:
        return "–"
    text = f"{band.low:.{ndigits}f} to {band.high:.{ndigits}f}"
    if band.n_valid < band.n_surrogates:
        text += f" ({band.n_valid} of {band.n_surrogates} gave a value)"
    return text


def lyapunov_reading(iaaft_band) -> str:
    """Show the exponent only if no linear-noise surrogate gives one too.

    When it is hidden, say what happened rather than what it means: even one
    copy with a value hides it, while the rank p-value can still be 0.05.
    """
    if iaaft_band.value is None:
        return "–"
    if iaaft_band.n_valid == 0:
        return f"{iaaft_band.value:.3f}"
    return (
        f"hidden: {iaaft_band.n_valid} of {iaaft_band.n_surrogates} "
        "linear-noise copies also gave a value"
    )


def band_table(shuffled: dict, iaaft: dict, include_estimate: bool = True) -> pd.DataFrame:
    """One row per metric: the estimate, then each band with its rank p-value."""
    columns = {}
    if include_estimate:
        columns["Estimate"] = [
            lyapunov_reading(iaaft[name]) if name == "lyapunov"
            else format_metric(iaaft[name].value, METRIC_DIGITS[name])
            for name in METRIC_LABELS
        ]
    for title, bands in (("Shuffled", shuffled), ("IAAFT", iaaft)):
        columns[f"{title}: range"] = [
            format_band(bands[name], METRIC_DIGITS[name]) for name in METRIC_LABELS
        ]
        columns[f"{title}: p"] = [format_p(bands[name].p_value) for name in METRIC_LABELS]
    return pd.DataFrame(columns, index=pd.Index(METRIC_LABELS.values(), name="Metric"))
