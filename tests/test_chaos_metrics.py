"""Known-answer tests for the estimators.

Bounds come from at least 200 runs per signal on seeds that were not used to
choose the estimator's thresholds, not from one lucky seed. Rates that are not
zero are asserted as rates.
"""

from time import perf_counter
from unittest import TestCase

import numpy as np

from chaos_metrics import (
    _delay_embed,
    correlation_dimension,
    hurst_exponent,
    lyapunov_exponent,
    sample_entropy,
    window_metrics,
)
from data_feed import chaos_noise_reference


LOGISTIC, UNIFORM = chaos_noise_reference(size=300)


def logistic(n, r, seed=0, noise=0.0, dynamic_noise=0.0):
    """Logistic map with noise added to the output or fed into the map."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.1, 0.9)
    out = []
    for shock in rng.standard_normal(n + 500).tolist():
        out.append(x)
        x = r * x * (1 - x) + dynamic_noise * shock
        x = min(max(x, 1e-9), 1 - 1e-9)
    return np.array(out[500:]) + noise * rng.standard_normal(n)


def oscillator(n, period, seed, radius=0.98):
    """A linear oscillator kept going by random kicks: no chaos at all."""
    shocks = np.random.default_rng(seed).standard_normal(n + 1000).tolist()
    out = [0.0] * (n + 1000)
    a, b = 2 * radius * np.cos(2 * np.pi / period), -(radius**2)
    for i in range(2, len(out)):
        out[i] = a * out[i - 1] + b * out[i - 2] + shocks[i]
    return np.array(out[1000:])


def tent(n, slope, seed=0):
    x = np.random.default_rng(seed).uniform(0.2, 0.8)
    out = np.empty(n + 500)
    for i in range(len(out)):
        out[i] = x
        x = slope * min(x, 1 - x)
    return out[500:]


def henon(n):
    x, y = 0.1, 0.1
    out = np.empty(n + 500)
    for i in range(len(out)):
        out[i] = x
        x, y = 1 - 1.4 * x * x + y, 0.3 * x
    return out[500:]


def fractional_noise(n, hurst, seeds):
    k = np.arange(n, dtype=float)
    h2 = 2 * hurst
    gamma = 0.5 * ((k + 1) ** h2 - 2 * k**h2 + np.abs(k - 1) ** h2)
    root = np.linalg.cholesky(gamma[np.abs(np.subtract.outer(range(n), range(n)))])
    return [root @ np.random.default_rng(seed).standard_normal(n) for seed in seeds]


def count_values(series_list, **kwargs):
    return sum(lyapunov_exponent(x, **kwargs) is not None for x in series_list)


class SharedTests(TestCase):
    def test_delay_embedding_spaces_the_coordinates(self):
        expected = [[0, 2, 4], [1, 3, 5], [2, 4, 6]]
        self.assertEqual(_delay_embed(np.arange(7), delay=2, dim=3).tolist(), expected)

    def test_window_metrics_use_three_values_per_point(self):
        metrics = window_metrics(LOGISTIC)
        self.assertEqual(metrics["lyapunov"], lyapunov_exponent(LOGISTIC, dim=3))
        self.assertNotEqual(metrics["lyapunov"], lyapunov_exponent(LOGISTIC, dim=2))
        self.assertEqual(metrics["corr_dim"], correlation_dimension(LOGISTIC, dim=3))
        self.assertEqual(metrics["hurst"], hurst_exponent(LOGISTIC))
        self.assertEqual(metrics["sampen"], sample_entropy(LOGISTIC, dim=2))

    def test_a_gap_in_the_series_gives_no_value(self):
        # Closing the gap would join two values that were never neighbors.
        for gap in (np.nan, np.inf):
            series = LOGISTIC.copy()
            series[150] = gap
            self.assertEqual(set(window_metrics(series).values()), {None})


class LyapunovTests(TestCase):
    def test_logistic_map_reads_ln_2_at_every_window_length(self):
        for dim in (1, 3):
            values = [lyapunov_exponent(LOGISTIC[:n], dim=dim) for n in (120, 256, 300)]
            for value in values:
                self.assertAlmostEqual(value, np.log(2), delta=0.05)

    def test_logistic_map_mean_over_seeds(self):
        values = [lyapunov_exponent(logistic(256, 4.0, seed)) for seed in range(200)]
        self.assertNotIn(None, values)
        self.assertAlmostEqual(np.mean(values), np.log(2), delta=0.03)
        self.assertLess(np.max(np.abs(np.array(values) - np.log(2))), 0.12)

    def test_other_maps_read_near_their_known_exponents(self):
        self.assertAlmostEqual(lyapunov_exponent(henon(300)), 0.419, delta=0.12)
        values = [lyapunov_exponent(logistic(300, 3.9, seed)) for seed in range(50)]
        self.assertAlmostEqual(np.mean(values), 0.497, delta=0.04)

    def test_noise_has_no_value(self):
        for n in (120, 256, 300):
            for dim in (1, 3):
                for draw in ("standard_normal", "uniform"):
                    noise = [
                        getattr(np.random.default_rng(seed), draw)(size=n) for seed in range(50)
                    ]
                    self.assertEqual(count_values(noise, dim=dim), 0, (n, dim, draw))

    def test_period_4_map_with_measurement_noise_has_no_value(self):
        for level in (1e-6, 1e-3, 1e-2):
            for n in (120, 256):
                series = [logistic(n, 3.5, seed, noise=level) for seed in range(50)]
                self.assertEqual(count_values(series), 0, (level, n))

    def test_sines_and_random_walks_have_no_value(self):
        t = np.arange(256)
        for frequency in (0.05, 0.2, 1.1, 2.0):
            self.assertIsNone(lyapunov_exponent(np.sin(frequency * t)), frequency)
        walks = [np.cumsum(np.random.default_rng(s).standard_normal(256)) for s in range(50)]
        self.assertEqual(count_values(walks), 0)

    def test_noise_driven_oscillations_rarely_give_a_value(self):
        # Measured on 500 unseen seeds: at most 1.8% of 120-point windows and
        # 0.2% of 256-point windows. Without the third guard it was up to 60%.
        def driven(n):
            for period in (3, 4, 6, 8, 12, 30):
                yield [oscillator(n, period, seed) for seed in range(100)]
            for period in (4, 6, 8):
                yield [oscillator(n, period, seed, radius=0.999) for seed in range(100)]
            yield [logistic(n, 3.5, seed, dynamic_noise=1e-6) for seed in range(100)]

        for n, allowed in ((120, 8), (256, 3)):
            for index, series in enumerate(driven(n)):
                self.assertLessEqual(count_values(series), allowed, (n, index))

    def test_known_weak_spot_stays_bounded(self):
        # Very sharp rhythms still fool the estimator now and then. Measured on
        # 1000 unseen seeds: 8% of 120-point windows (period 3.3) and 3% of
        # 256-point windows (period 3.46). These were the worst of all periods
        # from 2 to 10 and radii from 0.9 to 0.999.
        for n, allowed in ((120, 18), (256, 9)):
            for period in (2.88, 3.3, 3.46, 6.6):
                series = [oscillator(n, period, seed, radius=0.999) for seed in range(100)]
                self.assertLessEqual(count_values(series), allowed, (n, period))

    def test_fast_rhythms_have_no_value(self):
        # A wave that goes up and down at almost every step. Before the first
        # guard ignored the sign, up to half of these windows gave a value.
        for period in (2.0, 2.05, 2.1, 2.15, 2.2, 2.3):
            for radius in (0.98, 0.999):
                for n in (120, 256):
                    series = [oscillator(n, period, seed, radius) for seed in range(20)]
                    self.assertEqual(count_values(series), 0, (period, radius, n))

    def test_maps_that_go_up_and_down_at_each_step_have_no_value(self):
        # The price of the guard: these maps are chaotic but look like a rhythm.
        for seed in range(20):
            for series in (
                logistic(256, 3.6, seed), logistic(256, 3.7, seed),
                tent(256, 1.2, seed), tent(256, 1.5, seed),
            ):
                self.assertIsNone(lyapunov_exponent(series))
            for series in (logistic(256, 3.8, seed), logistic(256, 3.9, seed), tent(256, 1.8, seed)):
                self.assertIsNotNone(lyapunov_exponent(series))

    def test_noisy_wave_whose_distances_barely_grow_has_no_value(self):
        for seed in range(12):
            noise = 0.01 * np.random.default_rng(seed).standard_normal(256)
            series = np.sin(1.4 * np.arange(256) + seed) + noise
            for dim in (6, 10):
                self.assertIsNone(lyapunov_exponent(series, dim=dim), (seed, dim))

    def test_random_zeros_and_ones_have_no_value(self):
        for seed in range(12):
            rng = np.random.default_rng(seed)
            series = rng.integers(0, 2, 256) + 1e-6 * rng.standard_normal(256)
            self.assertIsNone(lyapunov_exponent(series), seed)

    def test_small_measurement_noise_lowers_the_value(self):
        # Noise of 1% of the standard deviation. Measured: 0.608, sd 0.021.
        values = []
        for seed in range(50):
            clean = logistic(256, 4.0, seed)
            noise = np.random.default_rng(seed + 1).standard_normal(256)
            values.append(lyapunov_exponent(clean + 0.01 * np.std(clean) * noise))
        values = [value for value in values if value is not None]
        self.assertGreaterEqual(len(values), 44)
        self.assertAlmostEqual(np.mean(values), 0.61, delta=0.02)

    def test_result_does_not_depend_on_units(self):
        value = lyapunov_exponent(LOGISTIC)
        for scale in (1e-9, 1e9):
            self.assertAlmostEqual(lyapunov_exponent(LOGISTIC * scale), value, places=6)

    def test_degenerate_inputs_have_no_value(self):
        for x in (np.ones(300), LOGISTIC[:5], np.full(300, np.nan), logistic(300, 3.2)):
            self.assertIsNone(lyapunov_exponent(x))

    def test_every_short_length_is_safe(self):
        rng = np.random.default_rng(0)
        for n in range(80):
            for dim in (1, 3, 6):
                lyapunov_exponent(rng.standard_normal(n), dim=dim)
                hurst_exponent(rng.standard_normal(n))
                sample_entropy(rng.standard_normal(n))


class HurstTests(TestCase):
    def test_memoryless_returns_read_one_half(self):
        # Measured: mean 0.504, sd 0.07 per window.
        values = [
            hurst_exponent(np.random.default_rng(seed).standard_normal(256))
            for seed in range(400)
        ]
        self.assertAlmostEqual(np.mean(values), 0.5, delta=0.02)

    def test_matches_a_plain_implementation(self):
        def plain(x, scales):
            profile = np.cumsum(x - np.mean(x))
            log_fluctuation = []
            for scale in scales:
                t = np.arange(scale)
                squares = []
                for k in range(len(x) // scale):
                    from_start = profile[k * scale : (k + 1) * scale]
                    from_end = profile[::-1][k * scale : (k + 1) * scale]
                    for window in (from_start, from_end):
                        fit = np.polyval(np.polyfit(t, window, 1), t)
                        squares.append(np.mean((window - fit) ** 2))
                log_fluctuation.append(np.log(np.mean(squares)) / 2)
            return np.polyfit(np.log(scales), log_fluctuation, 1)[0]

        # 250 points: several scales do not divide the length.
        x = np.random.default_rng(5).standard_normal(250)
        scales = np.unique(np.geomspace(8, 250 // 4, 7).round().astype(int))
        self.assertAlmostEqual(hurst_exponent(x), plain(x, scales), places=9)

    def test_fractional_noise_is_recovered(self):
        for hurst, low, high in ((0.3, 0.28, 0.36), (0.7, 0.65, 0.74), (0.85, 0.79, 0.89)):
            mean = np.mean([hurst_exponent(x) for x in fractional_noise(256, hurst, range(200))])
            self.assertTrue(low < mean < high, (hurst, mean))

    def test_degenerate_inputs_have_no_value(self):
        for x in (np.ones(256), LOGISTIC[:40], np.full(256, np.nan)):
            self.assertIsNone(hurst_exponent(x))


class CorrelationDimensionTests(TestCase):
    def test_reference_signals(self):
        self.assertTrue(0.8 < correlation_dimension(LOGISTIC) < 1.2)
        self.assertGreater(correlation_dimension(UNIFORM), 2.3)
        self.assertTrue(0.85 < correlation_dimension(UNIFORM, dim=1) < 1.05)

    def test_uniform_noise_mean_and_spread(self):
        # Measured: mean 2.87, sd 0.13. Keeping the smallest distances in the
        # fit gives sd 0.21; keeping the largest gives mean 2.78.
        values = [
            correlation_dimension(np.random.default_rng(seed).uniform(size=300))
            for seed in range(60)
        ]
        self.assertAlmostEqual(np.mean(values), 2.86, delta=0.05)
        self.assertLess(np.std(values), 0.17)


class SampleEntropyTests(TestCase):
    @staticmethod
    def brute_force(x, templates_for_dim, dim=2):
        tol = 0.2 * np.std(x)

        def matches(length, rows):
            return sum(
                max(abs(x[i + k] - x[j + k]) for k in range(length)) <= tol
                for i in range(rows)
                for j in range(i + 1, rows)
            )

        rows = len(x) - dim
        return -np.log(matches(dim + 1, rows) / matches(dim, templates_for_dim(len(x), dim)))

    def test_matches_the_standard_template_count(self):
        # The last two values repeat an earlier pair, so one extra template of
        # length 2 would have one extra match.
        x = np.random.default_rng(3).standard_normal(60)
        x[-2:] = x[10:12]
        standard = self.brute_force(x, lambda n, dim: n - dim)
        extra_template = self.brute_force(x, lambda n, dim: n - dim + 1)
        self.assertNotAlmostEqual(standard, extra_template, places=3)
        self.assertAlmostEqual(sample_entropy(x), standard, places=12)

    def test_reference_signals(self):
        # -ln P(|X - Y| <= 0.2 sd) is 2.19 for uniform and 2.18 for normal noise.
        self.assertTrue(0.63 < sample_entropy(LOGISTIC) < 0.65)
        uniform = [
            sample_entropy(np.random.default_rng(seed).uniform(size=300)) for seed in range(50)
        ]
        normal = [
            sample_entropy(np.random.default_rng(seed).standard_normal(300)) for seed in range(50)
        ]
        self.assertAlmostEqual(np.mean(uniform), 2.2, delta=0.1)
        self.assertAlmostEqual(np.mean(normal), 2.2, delta=0.1)

    def test_values_exactly_at_the_tolerance_match(self):
        # The standard deviation is 0.5, so a tolerance of 2 sd is exactly 1.
        x = np.random.default_rng(0).permutation([0.0, 1.0] * 20)
        self.assertEqual(sample_entropy(x, tolerance_frac=2), 0)

    def test_regular_series_have_no_entropy_to_speak_of(self):
        self.assertLess(sample_entropy(np.sin(0.2 * np.arange(256))), 0.5)
        self.assertIsNone(sample_entropy(np.ones(100)))

    def test_one_call_fits_in_a_live_tick(self):
        x = np.random.default_rng(0).standard_normal(256)
        durations = []
        for _ in range(5):
            start = perf_counter()
            sample_entropy(x)
            durations.append(perf_counter() - start)
        self.assertLess(min(durations), 0.1)
