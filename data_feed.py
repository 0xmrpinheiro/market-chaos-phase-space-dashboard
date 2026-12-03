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