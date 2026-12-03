import json
from pathlib import Path
from unittest import TestCase

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from chaos_metrics import window_metrics
from data_feed import FeedConfig, MarketFeed, chaos_noise_reference
from utils import INITIAL_SAMPLE_TICKS, METRIC_WINDOW, MarketBuffer, format_metric


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "logistic_r4.json"
TIME = pd.Timestamp("2026-01-01")


def simulate(count, **config):
    feed = MarketFeed(FeedConfig(**config))
    ticks = [feed.next_tick(TIME) for _ in range(count)]
    return (
        np.array([tick.return_ for tick in ticks]),
        np.array([tick.volatility for tick in ticks]),
    )


class SimulationTests(TestCase):
    def test_reference_signals_are_repeatable_and_distinct(self):
        chaotic, noise = chaos_noise_reference(size=120)
        other_chaotic, other_noise = chaos_noise_reference(size=120)

        np.testing.assert_array_equal(chaotic, other_chaotic)
        np.testing.assert_array_equal(noise, other_noise)
        np.testing.assert_allclose(chaotic[1:], 4 * chaotic[:-1] * (1 - chaotic[:-1]))
        self.assertGreater(np.abs(noise[1:] - 4 * noise[:-1] * (1 - noise[:-1])).mean(), 0.2)

    def test_logistic_reference_matches_the_browser_demo(self):
        expected = json.loads(FIXTURE_PATH.read_text())
        self.assertEqual(chaos_noise_reference()[0][: len(expected)].tolist(), expected)

    def test_volatility_setting_scales_the_returns(self):
        low, medium, high = (
            np.std(simulate(2000, drift=0.0, vol_regime=regime, seed=42)[0])
            for regime in ("low", "medium", "high")
        )
        self.assertAlmostEqual(high / medium, 2, places=9)
        self.assertAlmostEqual(medium / low, 2, places=9)

    def test_long_run_volatility_matches_the_setting(self):
        for regime, base in (("low", 0.005), ("medium", 0.01), ("high", 0.02)):
            stds = [np.std(simulate(2000, vol_regime=regime, seed=seed)[0]) for seed in range(20)]
            self.assertAlmostEqual(np.mean(stds) / base, 1, delta=0.1)

    def test_volatility_is_the_one_that_generated_the_return(self):
        returns, volatility = simulate(500, drift=0.0, seed=42)
        shocks = np.random.default_rng(42).standard_normal(1000)[::2]
        np.testing.assert_allclose(returns / volatility, shocks, atol=1e-9)

    def test_observation_noise_does_not_feed_the_volatility(self):
        clean_returns, clean = simulate(500, seed=42)
        noisy_returns, noisy = simulate(500, seed=42, noise_level=0.005)
        np.testing.assert_array_equal(clean, noisy)
        self.assertGreater(np.std(noisy_returns), np.std(clean_returns))

    def test_drift_is_added_to_every_return(self):
        flat, _ = simulate(200, drift=0.0, seed=42)
        for drift in (0.003, -0.003):
            np.testing.assert_allclose(simulate(200, drift=drift, seed=42)[0] - flat, drift)

    def test_volatility_clusters(self):
        # A large shock raises the next variance by ALPHA times its square.
        feed = MarketFeed(FeedConfig(drift=0.0, seed=42))
        first, second = feed.next_tick(TIME), feed.next_tick(TIME)
        expected = 0.05 * 0.01**2 + 0.10 * first.return_**2 + 0.85 * first.volatility**2
        self.assertAlmostEqual(second.volatility**2, expected, places=15)

    def test_observation_noise_only_changes_the_reported_price(self):
        def log_prices(level):
            feed = MarketFeed(FeedConfig(seed=42, noise_level=level))
            ticks = [feed.next_tick(TIME) for _ in range(300)]
            prices = np.log([tick.price for tick in ticks])
            # The return is the change of the reported price.
            np.testing.assert_allclose([tick.return_ for tick in ticks[1:]], np.diff(prices))
            return prices

        # The noise is the second draw of each tick, and it does not add up.
        noise = np.random.default_rng(42).standard_normal(600)[1::2]
        np.testing.assert_allclose(log_prices(0.005) - log_prices(0.0), 0.005 * noise, atol=1e-9)

    def test_price_stays_finite_and_positive_under_extreme_drift(self):
        for drift in (10.0, -10.0):
            feed = MarketFeed(FeedConfig(drift=drift, noise_level=0.01, seed=42))
            for _ in range(200):
                tick = feed.next_tick(TIME)
                self.assertTrue(0 < tick.price < np.inf and np.isfinite(tick.return_))

    def test_reset_replays_the_same_ticks(self):
        feed = MarketFeed(FeedConfig(seed=42, noise_level=0.005))
        first = [feed.next_tick(TIME) for _ in range(50)]
        feed.reset()
        self.assertEqual([feed.next_tick(TIME) for _ in range(50)], first)

    def test_shrinking_buffer_keeps_latest_ticks(self):
        feed = MarketFeed(FeedConfig(seed=42))
        ticks = [feed.next_tick(time) for time in pd.date_range("2026-01-01", periods=4, freq="s")]
        buffer = MarketBuffer(window=4)
        for tick in ticks:
            buffer.append(tick)

        buffer.resize(2)
        self.assertEqual(list(buffer.ticks), ticks[-2:])
        buffer.resize(4)
        self.assertEqual(list(buffer.ticks), ticks[-2:])


class DashboardSmokeTests(TestCase):
    def test_first_run_renders_both_tabs_with_seeded_data(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=30).run()

        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])
        self.assertEqual([tab.label for tab in app.tabs], ["Market simulation", "Chaos vs. noise"])
        self.assertGreaterEqual(len(app.session_state["market_buffer"]), INITIAL_SAMPLE_TICKS)
        self.assertGreaterEqual(len(app.get("plotly_chart")), 5)
        self.assertNotIn("regime_history", app.session_state)
        self.assertFalse([item.value for item in app.caption if "label" in item.value.lower()])

    def test_market_tiles_use_returns(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
        ticks = list(app.session_state["market_buffer"].ticks)[-METRIC_WINDOW:]
        on_returns = window_metrics(np.array([tick.return_ for tick in ticks]))
        on_prices = window_metrics(np.array([tick.price for tick in ticks]))
        tiles = {tile.label: tile.value for tile in app.metric}

        self.assertEqual(tiles["Corr. Dim."], format_metric(on_returns["corr_dim"], 2))
        self.assertNotEqual(tiles["Corr. Dim."], format_metric(on_prices["corr_dim"], 2))
        self.assertEqual(tiles["SampEn"], format_metric(on_returns["sampen"], 2))
        self.assertEqual(tiles["Hurst (DFA)"], format_metric(on_returns["hurst"], 2))
        # The simulated returns are noise, so there is no exponent to show.
        self.assertIsNone(on_returns["lyapunov"])
        self.assertEqual(tiles["Lyapunov"], "–")

    def test_reference_tables_show_estimates_next_to_expected_values(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
        logistic, noise = (table.value for table in app.table)

        self.assertEqual(list(logistic.columns), ["Estimate", "Expected"])
        self.assertAlmostEqual(
            float(logistic.loc["Lyapunov exponent", "Estimate"]), np.log(2), delta=0.05
        )
        self.assertAlmostEqual(
            float(logistic.loc["Correlation dimension", "Estimate"]), 1, delta=0.2
        )
        self.assertAlmostEqual(float(logistic.loc["Sample entropy", "Estimate"]), 0.64, delta=0.02)
        self.assertEqual(noise.loc["Lyapunov exponent", "Estimate"], "–")
        self.assertGreater(float(noise.loc["Correlation dimension", "Estimate"]), 2.3)
        self.assertAlmostEqual(float(noise.loc["Sample entropy", "Estimate"]), 2.2, delta=0.4)
        for table in (logistic, noise):
            self.assertAlmostEqual(float(table.loc["Hurst (DFA)", "Estimate"]), 0.5, delta=0.2)

    def test_controls_pause_resize_and_restart_the_replay(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])
        app.toggle(key="running").set_value(False).run()
        app.number_input(key="window").set_value(100).run()
        buffer = app.session_state["market_buffer"]
        self.assertEqual(len(buffer), 100)
        last_timestamp = buffer.ticks[-1].timestamp

        app.selectbox(key="volatility").set_value("high").run()
        self.assertEqual(app.session_state["market_buffer"].ticks[-1].timestamp, last_timestamp)
        self.assertEqual(app.session_state["feed"].config.vol_regime, "high")

        app.button(key="restart").click().run()
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])
        self.assertEqual(len(app.session_state["market_buffer"]), 100)
        feed = MarketFeed(FeedConfig(vol_regime="high", seed=42))
        for _ in range(INITIAL_SAMPLE_TICKS):
            tick = feed.next_tick(last_timestamp)
        self.assertAlmostEqual(app.session_state["market_buffer"].ticks[-1].price, tick.price)