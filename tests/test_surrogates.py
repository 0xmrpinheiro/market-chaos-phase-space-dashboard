"""Surrogate data and the bands built from it.

A shuffled copy keeps the values and drops their order (independent draws).
An IAAFT copy keeps the values and, approximately, the spectrum (linear noise
with memory). The known answers: the logistic map leaves both bands; a linear
series with memory leaves the shuffled band but stays inside the IAAFT band.
Rates were measured on the seeds used here; see the README for larger runs.
"""

from unittest import TestCase

import numpy as np

from chaos_metrics import (
    SURROGATE_COUNT,
    SurrogateBand,
    correlation_dimension,
    hurst_exponent,
    iaaft_surrogate,
    lyapunov_exponent,
    make_surrogates,
    sample_entropy,
    surrogate_band,
    surrogate_bands,
)
from data_feed import ar1_series, chaos_noise_reference
from test_chaos_metrics import logistic, oscillator
from utils import band_table, format_band, lyapunov_reading


LOGISTIC, UNIFORM = chaos_noise_reference(size=300)


def amplitude_error(surrogate, series):
    """Relative distance between the two amplitude spectra."""
    original = np.abs(np.fft.rfft(series))
    return np.linalg.norm(np.abs(np.fft.rfft(surrogate)) - original) / np.linalg.norm(original)


def band_power_error(surrogate, series, bands=8):
    """Largest factor (as a log) between the powers in 8 equal frequency bands."""
    def powers(x):
        power = np.abs(np.fft.rfft(x - x.mean()))[1:] ** 2
        return np.array([chunk.sum() for chunk in np.array_split(power, bands)])
    return np.abs(np.log(powers(surrogate) / powers(series))).max()


def lag_correlation(x, lag):
    return np.corrcoef(x[:-lag], x[lag:])[0, 1]


def two_bands(series, kind, seed):
    """Correlation dimension and sample entropy bands on shared surrogates."""
    surrogates = make_surrogates(series, kind, seed=seed)
    return [
        SurrogateBand(kind, fn(series), tuple(fn(s) for s in surrogates))
        for fn in (correlation_dimension, sample_entropy)
    ]


class SurrogateDataTests(TestCase):
    def test_surrogates_keep_exactly_the_same_values(self):
        for series in (LOGISTIC, UNIFORM, ar1_series(256), np.round(ar1_series(200), 1)):
            for kind in ("shuffle", "iaaft"):
                for surrogate in make_surrogates(series, kind, n=5, seed=3):
                    np.testing.assert_array_equal(np.sort(surrogate), np.sort(series))
                    self.assertFalse(np.array_equal(surrogate, series))
            plain = iaaft_surrogate(series, np.random.default_rng(3), mirror=False)
            np.testing.assert_array_equal(np.sort(plain), np.sort(series))

    def test_iaaft_keeps_the_spectrum_and_shuffling_does_not(self):
        # Power in each eighth of the spectrum stays within a factor of 2.2
        # (log 0.8); shuffling spreads it evenly, so it moves by far more.
        for phi, seed in ((0.9, 3), (0.5, 4)):
            series = ar1_series(256, phi, seed=seed)
            for surrogate in make_surrogates(series, "iaaft", n=20, seed=1):
                self.assertLess(band_power_error(surrogate, series), 0.8)
            if phi == 0.9:
                for surrogate in make_surrogates(series, "shuffle", n=20, seed=1):
                    self.assertGreater(band_power_error(surrogate, series), 1.5)

    def test_iaaft_keeps_the_memory_of_a_linear_series(self):
        series = ar1_series(256, 0.9, seed=3)
        for lag in (1, 2, 3):
            for surrogate in make_surrogates(series, "iaaft", n=20, seed=1):
                self.assertAlmostEqual(
                    lag_correlation(surrogate, lag), lag_correlation(series, lag), delta=0.12
                )
            for surrogate in make_surrogates(series, "shuffle", n=20, seed=1):
                self.assertLess(abs(lag_correlation(surrogate, lag)), 0.2)

    def test_plain_iaaft_keeps_the_exact_spectrum(self):
        # Without the mirror image the amplitudes match almost exactly, jump included.
        for series in (LOGISTIC, UNIFORM, ar1_series(256, 0.9, seed=3)):
            for seed in range(10):
                plain = iaaft_surrogate(series, np.random.default_rng(seed), mirror=False)
                self.assertLess(amplitude_error(plain, series), 0.05)
            for surrogate in make_surrogates(series, "shuffle", n=10, seed=1):
                self.assertGreater(amplitude_error(surrogate, series), 0.2)

    def test_surrogates_are_seeded(self):
        for kind in ("shuffle", "iaaft"):
            first = make_surrogates(UNIFORM, kind, n=3, seed=5)
            np.testing.assert_array_equal(first, make_surrogates(UNIFORM, kind, n=3, seed=5))
            self.assertFalse(np.array_equal(first, make_surrogates(UNIFORM, kind, n=3, seed=6)))
        band = surrogate_band(LOGISTIC, sample_entropy, "iaaft", n=5, seed=2)
        self.assertEqual(band, surrogate_band(LOGISTIC, sample_entropy, "iaaft", n=5, seed=2))

    def test_iaaft_stops_early_once_the_order_settles(self):
        rng = np.random.default_rng(0)
        np.testing.assert_array_equal(
            iaaft_surrogate(LOGISTIC, rng, n_iter=200),
            iaaft_surrogate(LOGISTIC, np.random.default_rng(0), n_iter=10_000),
        )

    def test_unknown_kind_is_refused(self):
        with self.assertRaises(ValueError):
            make_surrogates(LOGISTIC, "phase")


class RankTestTests(TestCase):
    def band(self, value, values, none_is_lowest=False):
        return SurrogateBand("iaaft", value, tuple(values), none_is_lowest)

    def test_a_value_above_or_below_all_39_has_p_005(self):
        values = np.linspace(1, 2, SURROGATE_COUNT)
        for value in (2.5, 0.5):
            band = self.band(value, values)
            self.assertTrue(band.outside)
            self.assertAlmostEqual(band.p_value, 0.05)
        self.assertEqual((band.low, band.high), (1.0, 2.0))

    def test_a_value_in_the_middle_has_p_1(self):
        band = self.band(1.5, np.linspace(1, 2, SURROGATE_COUNT))
        self.assertFalse(band.outside)
        self.assertEqual(band.p_value, 1.0)

    def test_p_value_counts_ranks_from_the_nearer_end(self):
        values = np.arange(39.0)
        self.assertAlmostEqual(self.band(36.5, values).p_value, 2 * 3 / 40)
        self.assertAlmostEqual(self.band(2.5, values).p_value, 2 * 4 / 40)
        # Ties count against the value.
        self.assertAlmostEqual(self.band(38.0, values).p_value, 2 * 2 / 40)
        self.assertFalse(self.band(38.0, values).outside)

    def test_surrogates_without_a_value_are_left_out(self):
        band = self.band(20.0, [None] * 20 + list(np.arange(19.0)))
        self.assertEqual(band.n_valid, 19)
        self.assertAlmostEqual(band.p_value, 2 / 20)
        self.assertIsNone(self.band(None, [1.0, 2.0]).p_value)
        self.assertIsNone(self.band(1.0, [None, None]).p_value)
        self.assertFalse(self.band(1.0, [None, None]).outside)

    def test_for_lyapunov_no_value_ranks_lowest(self):
        nothing = [None] * SURROGATE_COUNT
        found = self.band(0.7, nothing, none_is_lowest=True)
        self.assertTrue(found.outside)
        self.assertAlmostEqual(found.p_value, 0.05)
        neither = self.band(None, nothing, none_is_lowest=True)
        self.assertFalse(neither.outside)
        self.assertEqual(neither.p_value, 1.0)
        some = self.band(0.3, [0.5, 0.2] + [None] * 37, none_is_lowest=True)
        self.assertFalse(some.outside)
        self.assertAlmostEqual(some.p_value, 2 * 2 / 40)


class KnownAnswerTests(TestCase):
    def test_logistic_map_leaves_both_bands(self):
        for seed in range(3):
            series = logistic(256, 4.0, seed=seed)
            for kind in ("shuffle", "iaaft"):
                bands = surrogate_bands(series, kind, seed=seed)
                for name in ("lyapunov", "corr_dim", "sampen"):
                    self.assertTrue(bands[name].outside, (seed, kind, name))
                    self.assertAlmostEqual(bands[name].p_value, 0.05)
            self.assertEqual(bands["lyapunov"].n_valid, 0)
            self.assertEqual(lyapunov_reading(bands["lyapunov"]), f"{bands['lyapunov'].value:.3f}")

    def test_linear_noise_with_memory_leaves_only_the_shuffled_band(self):
        # AR(1) with phi = 0.9 has strong memory but no rule beyond a straight line.
        outside = {"shuffle": [0, 0], "iaaft": [0, 0]}
        for seed in range(8):
            series = ar1_series(256, 0.9, seed=100 + seed)
            self.assertIsNone(lyapunov_exponent(series))
            for kind in outside:
                for index, band in enumerate(two_bands(series, kind, seed)):
                    outside[kind][index] += band.outside
        # Correlation dimension, sample entropy: out of 8 windows. Over 200 other
        # windows the rates were 99% and 99.5% for shuffles, 1.5% and 1% for IAAFT
        # (scripts/false_alarm_rates.py).
        self.assertGreaterEqual(min(outside["shuffle"]), 7, outside)
        self.assertLessEqual(max(outside["iaaft"]), 1, outside)

    def test_white_noise_stays_inside_both_bands(self):
        outside = 0
        for seed in range(8):
            series = np.random.default_rng(200 + seed).standard_normal(256)
            for kind in ("shuffle", "iaaft"):
                outside += sum(band.outside for band in two_bands(series, kind, seed))
        self.assertLessEqual(outside, 4)  # of 32 bands; about 5% (1.6) expected, 2 seen

    def test_dfa_sees_the_memory_only_against_shuffles(self):
        series = ar1_series(256, 0.9, seed=7)
        self.assertTrue(surrogate_band(series, hurst_exponent, "shuffle").outside)
        self.assertFalse(surrogate_band(series, hurst_exponent, "iaaft").outside)

    def test_lyapunov_gate_hides_false_values_when_a_linear_copy_has_one(self):
        # Sharp linear rhythms kicked by noise (no chaos) that fool the estimator.
        # These seeds give 5 false values in 120-point windows and 1 in 256-point
        # windows; IAAFT copies also give a value for 2 of them, which are hidden.
        hidden, shown = [], []
        for n, period, seeds in ((120, 3.3, range(80, 110)), (256, 3.46, range(30))):
            for seed in seeds:
                series = oscillator(n, period, seed, radius=0.999)
                value = lyapunov_exponent(series)
                if value is None:
                    continue
                band = surrogate_band(
                    series, lyapunov_exponent, "iaaft", seed=seed, none_is_lowest=True
                )
                reading = lyapunov_reading(band)
                if reading.startswith("hidden"):
                    self.assertGreater(band.n_valid, 0)
                    self.assertEqual(
                        reading, f"hidden: {band.n_valid} of 39 linear-noise copies also gave a value"
                    )
                    hidden.append((n, seed))
                else:
                    self.assertEqual((band.n_valid, reading), (0, f"{value:.3f}"))
                    shown.append((n, seed))
        self.assertGreaterEqual(len(hidden), 1, (hidden, shown))


class BandTableTests(TestCase):
    def test_lyapunov_is_shown_only_without_linear_look_alikes(self):
        clean = SurrogateBand("iaaft", 0.69, (None,) * 39, none_is_lowest=True)
        mimicked = SurrogateBand("iaaft", 0.31, (0.2, 0.4) + (None,) * 37, none_is_lowest=True)
        self.assertEqual(lyapunov_reading(clean), "0.690")
        self.assertEqual(
            lyapunov_reading(mimicked), "hidden: 2 of 39 linear-noise copies also gave a value"
        )
        # One copy with a value hides the exponent, though its p-value is still 0.05.
        once = SurrogateBand("iaaft", 0.5, (0.1,) + (None,) * 38, none_is_lowest=True)
        self.assertAlmostEqual(once.p_value, 0.05)
        self.assertEqual(
            lyapunov_reading(once), "hidden: 1 of 39 linear-noise copies also gave a value"
        )
        self.assertEqual(lyapunov_reading(SurrogateBand("iaaft", None, (None,), True)), "–")
        self.assertEqual(format_band(clean), "no value in any of 39")
        self.assertEqual(format_band(mimicked), "value in 2 of 39")

    def test_table_has_both_bands_with_their_p_values(self):
        shuffled = surrogate_bands(LOGISTIC, "shuffle", n=5)
        iaaft = surrogate_bands(LOGISTIC, "iaaft", n=5)
        table = band_table(shuffled, iaaft)
        self.assertEqual(
            list(table.columns),
            ["Estimate", "Shuffled: range", "Shuffled: p", "IAAFT: range", "IAAFT: p"],
        )
        row = table.loc["Correlation dimension"]
        band = iaaft["corr_dim"]
        self.assertEqual(row["IAAFT: range"], f"{band.low:.2f} to {band.high:.2f}")
        self.assertEqual(row["IAAFT: p"], f"{band.p_value:.3f}")
        self.assertEqual(row["Estimate"], f"{band.value:.2f}")
        self.assertNotIn("Estimate", band_table(shuffled, iaaft, include_estimate=False))
        partial = SurrogateBand("iaaft", 1.0, (0.5, None, 1.5))
        self.assertEqual(format_band(partial), "0.50 to 1.50 (2 of 3 gave a value)")
