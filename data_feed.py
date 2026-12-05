"""Simulated market data generator.

Produces a stream of ticks using stochastic log returns with configurable
volatility and clustering. Entirely offline -- no API keys or
network access required.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from utils import Tick


@dataclass
class FeedConfig:
    drift: float = 0.0002          # per-tick expected return
    vol_regime: str = "medium"     # low | medium | high
    noise_level: float = 0.0       # noise on the reported log price only
    seed: int | None = None


class MarketFeed:
    """Generates a single random-walk price path with clustered volatility.

    The variance follows a GARCH(1,1) recursion. Because ALPHA + BETA < 1 it is
    stationary, and the long-run variance is the base variance of the setting.
    """

    BASE_VOL = 0.01
    MAX_LOG_PRICE = 500.0  # keeps the price finite and above zero
    ALPHA = 0.10  # weight of the last squared innovation
    BETA = 0.85   # weight of the last variance

    VOL_MULTIPLIERS = {"low": 0.5, "medium": 1.0, "high": 2.0}

    def __init__(self, config: FeedConfig | None = None) -> None:
        self.config = config or FeedConfig()
        self.reset()

    # ------------------------------------------------------------------ #
    def reset(self, price: float = 100.0) -> None:
        self.price = price
        self.log_price = float(np.log(price))      # without observation noise
        self.observed_log_price = self.log_price   # what the ticks report
        self.variance = self._base_variance()
        self.rng = np.random.default_rng(self.config.seed)

    def _base_variance(self) -> float:
        multiplier = self.VOL_MULTIPLIERS.get(self.config.vol_regime, 1.0)
        return (self.BASE_VOL * multiplier) ** 2

    # ------------------------------------------------------------------ #
    def next_tick(self, timestamp: pd.Timestamp) -> Tick:
        """Advance the simulation by one tick and return the new Tick."""
        # Always draw both, so equal seeds give equal shocks at any noise level.
        shock = self.rng.standard_normal()
        observation_noise = self.config.noise_level * self.rng.standard_normal()

        sigma = float(np.sqrt(self.variance))
        innovation = sigma * shock
        log_price = self.log_price + self.config.drift + innovation
        self.log_price = float(np.clip(log_price, -self.MAX_LOG_PRICE, self.MAX_LOG_PRICE))
        self.variance = (
            (1 - self.ALPHA - self.BETA) * self._base_variance()
            + self.ALPHA * innovation**2
            + self.BETA * self.variance
        )

        # The noise changes the reported price, never the state behind it.
        observed = self.log_price + observation_noise
        ret = observed - self.observed_log_price
        self.observed_log_price = observed
        self.price = float(np.exp(observed))

        return Tick(
            timestamp=timestamp,
            price=self.price,
            return_=ret,
            volatility=sigma,  # the value that generated this return
        )


def chaos_noise_reference(size: int = 300, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Return a logistic map at r=4 and independent uniform noise on [0, 1]."""
    chaotic = np.empty(size + 100)
    chaotic[0] = 0.231
    for i in range(1, len(chaotic)):
        x = chaotic[i - 1]
        chaotic[i] = 4 * x * (1 - x)
    noise = np.random.default_rng(seed).uniform(size=size)
    return chaotic[100:], noise

def ar1_series(size: int, phi: float = 0.9, seed: int = 0, burn_in: int = 500) -> np.ndarray:
    """Linear noise with memory: x[t] = phi * x[t-1] + a standard normal shock."""
    shocks = np.random.default_rng(seed).standard_normal(size + burn_in)
    out = np.zeros(size + burn_in)
    for i in range(1, len(out)):
        out[i] = phi * out[i - 1] + shocks[i]
    return out[burn_in:]


def garch_returns(
    size: int, alpha: float = 0.15, beta: float = 0.84, seed: int = 0, burn_in: int = 500
) -> np.ndarray:
    """GARCH(1,1) returns with long-run standard deviation 0.01: calm and wild
    stretches (volatility clustering), but no memory in the returns themselves."""
    shocks = np.random.default_rng(seed).standard_normal(size + burn_in)
    out = np.empty(size + burn_in)
    variance = 1.0
    for i, shock in enumerate(shocks):
        out[i] = np.sqrt(variance) * shock
        variance = (1 - alpha - beta) + alpha * out[i] ** 2 + beta * variance
    return 0.01 * out[burn_in:]


def example_tables(size: int = 400) -> dict[str, pd.DataFrame]:
    """The example CSV files in examples/, rebuilt from their recipes.

    tests/test_series_io.py checks that the files still match these recipes.
    """
    days = pd.date_range("2024-01-01", periods=size, freq="D")
    feed = MarketFeed(FeedConfig(drift=0.0, seed=42))
    closes = [feed.next_tick(pd.Timestamp(0)).price for _ in range(size + 1)]
    return {
        "logistic_map.csv": pd.DataFrame(
            {"date": days.strftime("%Y-%m-%d"), "value": chaos_noise_reference(size)[0]}
        ),
        "ar1.csv": pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "value": ar1_series(size)}),
        "volatility_clustering.csv": pd.DataFrame(
            {"date": days.strftime("%Y-%m-%d"), "return": garch_returns(size)}
        ),
        "simulated_prices.csv": pd.DataFrame({
            "date": pd.bdate_range("2024-01-01", periods=size + 1).strftime("%Y-%m-%d"),
            "close": np.round(closes, 4),
        }),
    }
