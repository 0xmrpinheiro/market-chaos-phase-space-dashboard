"""Chaos-theory metrics computed on a rolling market window.

Implements:
    * Largest Lyapunov exponent (Rosenstein's nearest-neighbor divergence in
      delay-embedded phase space)
    * Hurst exponent (first-order detrended fluctuation analysis)
    * Correlation dimension (Grassberger-Procaccia)
    * Sample entropy (signal irregularity / complexity)

All functions gracefully return ``None`` when the input is too short or
degenerate, so the dashboard never crashes on early ticks. The Lyapunov
estimate is also ``None`` when there is no scaling region to measure.

Surrogate bands put each metric next to its values on shuffled series
(independent draws) and on IAAFT series (linear noise with the same spectrum).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np


# ========================================================================= #
# Helpers
# ========================================================================= #


def _delay_embed(series: np.ndarray, delay: int = 1, dim: int = 3) -> np.ndarray:
    """Time-delay embedding of a 1-D series.

    Returns an array of shape (n_embedded, dim) where each row is
    [x[t], x[t+delay], ..., x[t+(dim-1)*delay]].
    """
    n = len(series)
    if n < delay * (dim - 1) + 1:
        return np.empty((0, dim))
    n_emb = n - delay * (dim - 1)
    embedded = np.column_stack(
        [series[i : i + n_emb] for i in range(0, delay * dim, delay)]
    )
    return embedded


def _require(series: np.ndarray, min_len: int) -> Optional[np.ndarray]:
    """Return the series as float64 if it is long enough, has no gaps (NaN or
    infinity) and is not constant, else None."""
    if series is None or len(series) < min_len:
        return None
    x = np.asarray(series, dtype=np.float64).ravel()
    if not np.isfinite(x).all() or np.ptp(x) == 0:
        return None
    return x


# ========================================================================= #
# Largest Lyapunov exponent
# ========================================================================= #


def _decorrelation_lag(x: np.ndarray) -> int:
    """First lag where the size of the autocorrelation drops below 1/e.

    The sign is ignored, because a wave that goes up and down at each step is
    as regular as a slow one. Returns ``len(x)`` if there is no such lag.
    """
    c = x - x.mean()
    acf = np.abs(np.correlate(c, c, mode="full")[len(c) - 1 :])
    below = np.flatnonzero(acf < acf[0] / np.e)
    return int(below[0]) if len(below) else len(c)


def lyapunov_exponent(
    series: np.ndarray,
    delay: int = 1,
    dim: int = 3,
    max_t: Optional[int] = None,
) -> Optional[float]:
    """Estimate the largest Lyapunov exponent with Rosenstein's method.

    Returns the early slope of the mean log distance between nearest
    neighbors, in units of 1 / step. ``None`` means no exponential scaling
    region was found, which is the normal result for noise. Meant for map-like
    series sampled once per iteration: slow series and series that go up and
    down at almost every step are declined, and negative exponents cannot be
    reported. A value is not a proof of chaos.

    Parameters
    ----------
    series : 1-D array-like
        Input time series (e.g. returns).
    delay : int
        Time-delay for embedding.
    dim : int
        Embedding dimension.
    max_t : int | None
        Number of steps each pair is followed.  Defaults to 15, or a quarter
        of the embedded points if that is smaller.
    """
    x = _require(series, delay * (dim - 1) + 20)
    if x is None:
        return None

    embedded = _delay_embed(x, delay=delay, dim=dim)
    n = len(embedded)
    if max_t is None:
        max_t = min(15, n // 4)
    # Steps until two delay vectors stop sharing coordinates.
    horizon = delay * (dim - 1) + 1
    n_ref = n - max_t
    if max_t < max(3, horizon) or n_ref < 10:
        return None

    # Guard 1: neighbors stay close in a slow series because it is smooth, and
    # in one that goes up and down at each step because it is regular.
    lag = _decorrelation_lag(x)
    if lag > 2:
        return None

    # Nearest neighbor of each point, skipping points close in time (Theiler
    # window) and distances that are zero up to rounding.
    ref = np.arange(n_ref)
    dist = np.linalg.norm(embedded[:n_ref, None] - embedded[None, :n_ref], axis=2)
    theiler = min(max(horizon, lag), n // 4)
    floor = 1e-9 * np.ptp(x)
    dist[np.abs(ref[:, None] - ref) <= theiler] = np.inf
    dist[dist <= floor] = np.inf
    nearest = np.argmin(dist, axis=1)
    valid = np.isfinite(dist[ref, nearest])
    if valid.sum() < 10:
        return None

    # Log distance of every pair after 0..max_t steps.
    steps = np.arange(max_t + 1)
    i = ref[valid][:, None] + steps
    j = nearest[valid][:, None] + steps
    seps = np.linalg.norm(embedded[i] - embedded[j], axis=2)
    log_seps = np.log(np.maximum(seps, floor))

    # Guard 2: the mean curve must rise in a straight line before saturating.
    curve = log_seps.mean(axis=0)
    rise = curve.max() - curve[0]
    if rise < 0.5:
        return None
    end = int(np.argmax(curve >= curve[0] + 0.75 * rise))
    if end < 4:
        return None
    slope, intercept = np.polyfit(steps[:end], curve[:end], 1)
    residual = curve[:end] - (slope * steps[:end] + intercept)
    total = curve[:end] - curve[:end].mean()
    if 1 - (residual @ residual) / (total @ total) < 0.99:
        return None

    # Guard 3: under deterministic growth, closer pairs stay closer (log-log
    # slope near 1). Under noise the later distance forgets the first (near 0).
    first = log_seps[:, 0] - log_seps[:, 0].mean()
    later = log_seps[:, horizon] - log_seps[:, horizon].mean()
    if first @ later < 0.5 * (first @ first):
        return None

    return float(slope) if slope > 0 else None


# ========================================================================= #
# Hurst exponent (detrended fluctuation analysis)
# ========================================================================= #


def hurst_exponent(
    series: np.ndarray, min_scale: int = 8, max_scale: Optional[int] = None
) -> Optional[float]:
    """Estimate the Hurst exponent of increments with first-order DFA.

    Pass increments (e.g. returns), not price levels.

    H < 0.5 : anti-persistence
    H ≈ 0.5 : consistent with uncorrelated increments
    H > 0.5 : persistence
    """
    x = _require(series, 64)
    if x is None:
        return None

    n = len(x)
    if max_scale is None:
        max_scale = n // 4
    scales = np.unique(np.geomspace(min_scale, max_scale, 7).round().astype(int))
    if len(scales) < 4 or scales[0] < 4 or scales[-1] > n:
        return None

    profile = np.cumsum(x - x.mean())
    fluctuations = []
    for scale in scales:
        # Windows counted from the start and from the end, so no point is lost.
        used = n // scale * scale
        windows = np.concatenate(
            [profile[:used].reshape(-1, scale), profile[n - used :].reshape(-1, scale)]
        )
        t = np.arange(scale) - (scale - 1) / 2
        centered = windows - windows.mean(axis=1, keepdims=True)
        slopes = centered @ t / (t @ t)
        residuals = centered - slopes[:, None] * t
        fluctuations.append(np.sqrt(np.mean(residuals**2)))

    fluctuations = np.array(fluctuations)
    if np.any(fluctuations <= 1e-12 * np.ptp(x)):
        return None
    h = float(np.polyfit(np.log(scales), np.log(fluctuations), 1)[0])
    return h if np.isfinite(h) else None


# ========================================================================= #
# Correlation dimension (Grassberger-Procaccia)
# ========================================================================= #


def correlation_dimension(
    series: np.ndarray,
    delay: int = 1,
    dim: int = 3,
    n_r: int = 20,
    r_min_frac: float = 0.01,
    r_max_frac: float = 0.5,
) -> Optional[float]:
    """Estimate correlation dimension via the Grassberger-Procaccia algorithm.

    C(r) = (2 / (N(N-1))) * sum_{i<j} I(||x_i - x_j|| < r)
    The correlation dimension D2 is the slope of log C(r) vs log r in the
    scaling region.
    """
    x = _require(series, delay * (dim - 1) + 20)
    if x is None:
        return None

    embedded = _delay_embed(x, delay=delay, dim=dim)
    n = len(embedded)
    if n < 10:
        return None

    # Pairwise distances (upper triangle).
    diffs = embedded[:, None, :] - embedded[None, :, :]
    dist = np.linalg.norm(diffs, axis=2)
    iu = np.triu_indices(n, k=1)
    pair_dists = dist[iu]
    pair_dists = pair_dists[pair_dists > 0]

    if len(pair_dists) < 50:
        return None

    dmax = float(pair_dists.max())
    r_min = dmax * r_min_frac
    r_max = dmax * r_max_frac
    if r_max <= r_min:
        return None

    rs = np.geomspace(r_min, r_max, n_r)
    c_vals = []
    for r in rs:
        c = float(np.mean(pair_dists < r))  # fraction of pairs within r
        c_vals.append(c if c > 0 else np.nan)
    c_vals = np.array(c_vals)

    valid = np.isfinite(c_vals) & (c_vals > 0)
    if valid.sum() < 4:
        return None

    log_r = np.log(rs[valid])
    log_c = np.log(c_vals[valid])

    # Use the central, most linear portion for the slope (exclude extremes).
    lo = len(log_r) // 4
    hi = len(log_r) - len(log_r) // 4
    if hi - lo < 3:
        lo, hi = 0, len(log_r)

    A = np.vstack([log_r[lo:hi], np.ones(hi - lo)]).T
    try:
        slope, _ = np.linalg.lstsq(A, log_c[lo:hi], rcond=None)[0]
    except np.linalg.LinAlgError:
        return None

    d2 = float(slope)
    return d2 if np.isfinite(d2) else None


# ========================================================================= #
# Sample entropy
# ========================================================================= #


def sample_entropy(
    series: np.ndarray, dim: int = 2, tolerance_frac: float = 0.2
) -> Optional[float]:
    """Compute Sample Entropy (SampEn) of a 1-D series.

    SampEn quantifies the -log conditional probability that subsequences of
    length `dim` that match within tolerance also match at length `dim+1`.
    Higher values = more irregular / complex; lower = more regular.
    """
    x = _require(series, dim + 2)
    if x is None:
        return None

    tol = tolerance_frac * np.std(x)
    if tol <= 0:
        return None

    # Both lengths use the same n - dim starting points.
    templates = np.lib.stride_tricks.sliding_window_view(x, dim + 1)
    close = np.abs(templates[:, None] - templates[None]) <= tol
    matches = close[:, :, :dim].all(axis=2)
    # Count each pair once, without self-matches.
    b = (int(matches.sum()) - len(templates)) // 2
    a = (int((matches & close[:, :, dim]).sum()) - len(templates)) // 2
    if a == 0 or b == 0:
        return None

    return float(-np.log(a / b))


# ========================================================================= #
# All metrics of one window
# ========================================================================= #


def window_metrics(series: np.ndarray) -> dict[str, Optional[float]]:
    """Compute the four dashboard metrics on one stationary series."""
    return {
        "lyapunov": lyapunov_exponent(series, delay=1, dim=3),
        "hurst": hurst_exponent(series),
        "corr_dim": correlation_dimension(series, delay=1, dim=3),
        "sampen": sample_entropy(series, dim=2, tolerance_frac=0.2),
    }


# ========================================================================= #
# Surrogate data: what would the metric read on comparable plain noise?
# ========================================================================= #

SURROGATE_KINDS = ("shuffle", "iaaft")
SURROGATE_COUNT = 39  # with 39, a value outside all of them has p = 0.05


def shuffle_surrogate(series: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The same values in random order: independent draws, no memory at all."""
    return rng.permutation(np.asarray(series, dtype=np.float64))


def _ranks(values: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(values, kind="stable"), kind="stable")


def _iaaft(x: np.ndarray, rng: np.random.Generator, n_iter: int) -> np.ndarray:
    sorted_x = np.sort(x)
    amplitudes = np.abs(np.fft.rfft(x))
    surrogate = rng.permutation(x)
    previous = None
    for _ in range(n_iter):
        # Impose the spectrum, keep the phases, then put the values back.
        phases = np.angle(np.fft.rfft(surrogate))
        ranks = _ranks(np.fft.irfft(amplitudes * np.exp(1j * phases), n=len(x)))
        surrogate = sorted_x[ranks]
        if previous is not None and np.array_equal(ranks, previous):
            break
        previous = ranks
    return surrogate


def iaaft_surrogate(
    series: np.ndarray, rng: np.random.Generator, n_iter: int = 200, mirror: bool = True
) -> np.ndarray:
    """Iterative amplitude-adjusted Fourier transform (IAAFT) surrogate.

    The result has exactly the same values as ``series`` (only their order
    changes) and approximately the same power spectrum, so the same linear
    autocorrelation. Anything else, such as a deterministic rule, is lost.
    This is the null hypothesis "linear Gaussian noise with memory, seen
    through a fixed distortion of the values".

    A Fourier transform treats the series as one turn of a loop, so the jump
    from the last value back to the first counts as part of the signal. With
    ``mirror`` (the default) the surrogate is made from the series followed by
    its mirror image, which has no such jump, and a random stretch of the
    original length is kept. On 200 AR(1) series with coefficient 0.9 and 256
    points, this brought the share of false "outside" results from 9.5% to
    1.5% for correlation dimension and from 9% to 1% for sample entropy
    (scripts/false_alarm_rates.py --plain). The values stay exactly the same,
    but the copies spread wider than plain IAAFT copies (lag-1
    autocorrelation about 0.04 against 0.006 on AR(1) 0.5), so the test is
    conservative. ``mirror=False`` gives plain IAAFT.
    """
    x = np.asarray(series, dtype=np.float64).ravel()
    if not mirror:
        return _iaaft(x, rng, n_iter)
    looped = _iaaft(np.concatenate([x, x[::-1]]), rng, n_iter)
    stretch = np.roll(looped, -int(rng.integers(len(looped))))[: len(x)]
    return np.sort(x)[_ranks(stretch)]


def make_surrogates(
    series: np.ndarray, kind: str, n: int = SURROGATE_COUNT, seed: int = 0
) -> list[np.ndarray]:
    """``n`` seeded surrogates of one kind ('shuffle' or 'iaaft')."""
    if kind not in SURROGATE_KINDS:
        raise ValueError(f"kind must be one of {SURROGATE_KINDS}, not {kind!r}")
    make = shuffle_surrogate if kind == "shuffle" else iaaft_surrogate
    rng = np.random.default_rng(seed)
    return [make(series, rng) for _ in range(n)]


@dataclass(frozen=True)
class SurrogateBand:
    """How one metric of a series compares with the same metric on surrogates.

    ``low`` and ``high`` are the smallest and largest surrogate values. With 39
    surrogates, a value outside them has a two-sided rank p-value of 0.05.
    """

    kind: str
    value: Optional[float]
    surrogate_values: tuple[Optional[float], ...]
    none_is_lowest: bool = False

    @property
    def n_surrogates(self) -> int:
        return len(self.surrogate_values)

    @property
    def n_valid(self) -> int:
        """Surrogates on which the metric gave a value."""
        return sum(v is not None for v in self.surrogate_values)

    @property
    def low(self) -> Optional[float]:
        valid = [v for v in self.surrogate_values if v is not None]
        return min(valid) if valid else None

    @property
    def high(self) -> Optional[float]:
        valid = [v for v in self.surrogate_values if v is not None]
        return max(valid) if valid else None

    @property
    def p_value(self) -> Optional[float]:
        """Two-sided rank p-value, or None if it cannot be computed.

        Surrogates without a value are left out, unless ``none_is_lowest`` is
        set: then "no value" ranks below every value (used for the Lyapunov
        exponent, where no value means no exponential growth was found).
        """
        if self.none_is_lowest:
            low = -np.inf
            data = [low if v is None else v for v in self.surrogate_values]
            value = low if self.value is None else self.value
        else:
            if self.value is None:
                return None
            data = [v for v in self.surrogate_values if v is not None]
            value = self.value
        if not data:
            return None
        data = np.array(data)
        at_or_above = int(np.sum(data >= value))
        at_or_below = int(np.sum(data <= value))
        return float(min(1.0, 2 * (min(at_or_above, at_or_below) + 1) / (len(data) + 1)))

    @property
    def outside(self) -> bool:
        """True if the value is above or below every surrogate value."""
        if self.value is None:
            return False
        valid = [v for v in self.surrogate_values if v is not None]
        if self.none_is_lowest:
            return all(self.value > v for v in valid)
        return bool(valid) and (self.value > max(valid) or self.value < min(valid))


def surrogate_band(
    series: np.ndarray,
    fn: Callable[[np.ndarray], Optional[float]],
    kind: str = "iaaft",
    n: int = SURROGATE_COUNT,
    seed: int = 0,
    none_is_lowest: bool = False,
) -> SurrogateBand:
    """Compare ``fn(series)`` with ``fn`` on ``n`` seeded surrogates.

    kind='shuffle' asks: is the series different from the same values drawn
    independently? Almost any series with memory is, so leaving this band says
    little. kind='iaaft' asks: is it different from linear noise with the same
    values and the same spectrum? Leaving that band is still not proof of
    chaos: volatility clustering, for example, also leaves it.
    """
    x = np.asarray(series, dtype=np.float64).ravel()
    values = tuple(fn(s) for s in make_surrogates(x, kind, n, seed))
    return SurrogateBand(kind, fn(x), values, none_is_lowest)


def surrogate_bands(
    series: np.ndarray, kind: str = "iaaft", n: int = SURROGATE_COUNT, seed: int = 0
) -> dict[str, SurrogateBand]:
    """``surrogate_band`` for all four window metrics, sharing the surrogates."""
    x = np.asarray(series, dtype=np.float64).ravel()
    observed = window_metrics(x)
    on_surrogates = [window_metrics(s) for s in make_surrogates(x, kind, n, seed)]
    return {
        name: SurrogateBand(
            kind,
            observed[name],
            tuple(m[name] for m in on_surrogates),
            none_is_lowest=name == "lyapunov",
        )
        for name in observed
    }