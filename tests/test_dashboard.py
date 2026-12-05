import base64
import json
from pathlib import Path
from unittest import TestCase

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from chaos_metrics import surrogate_bands, window_metrics
from data_feed import FeedConfig, MarketFeed, chaos_noise_reference
from series_io import load_series
from utils import (
    INITIAL_SAMPLE_TICKS,
    METRIC_WINDOW,
    MarketBuffer,
    band_table,
    format_metric,
    format_percent,
    format_price,
)


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "logistic_r4.json"
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
TIME = pd.Timestamp("2026-01-01")


def simulate(count, **config):
    feed = MarketFeed(FeedConfig(**config))
    ticks = [feed.next_tick(TIME) for _ in range(count)]
    return (
        np.array([tick.return_ for tick in ticks]),
        np.array([tick.volatility for tick in ticks]),
    )


def chart_points(chart, axis):
    """The numbers on one axis of a chart (Plotly may send them as base64)."""
    values = json.loads(chart.proto.spec)["data"][0][axis]
    if isinstance(values, dict):
        return np.frombuffer(base64.b64decode(values["bdata"]), dtype=values["dtype"])
    return np.array(values)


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
        self.assertEqual(
            [tab.label for tab in app.tabs], ["Market simulation", "Chaos vs. noise", "Your series"]
        )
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
        self.assertEqual(tiles["Lyapunov (per step)"], "–")

    def test_metrics_use_the_latest_256_ticks_of_a_longer_chart(self):
        feed = MarketFeed(FeedConfig(seed=7))
        buffer = MarketBuffer(window=500)
        for time in pd.date_range("2026-01-01", periods=400, freq="s", tz="UTC"):
            buffer.append(feed.next_tick(time))
        app = AppTest.from_file(str(APP_PATH), default_timeout=30)
        app.session_state["feed"] = feed
        app.session_state["market_buffer"] = buffer
        app.run()

        returns = np.array([tick.return_ for tick in buffer.ticks])
        expected = window_metrics(returns[-256:])
        tiles = {tile.label: tile.value for tile in app.metric}
        for name, label in (("hurst", "Hurst (DFA)"), ("corr_dim", "Corr. Dim."), ("sampen", "SampEn")):
            shown = format_metric(expected[name], 2)
            self.assertNotEqual(shown, format_metric(window_metrics(returns)[name], 2))
            self.assertEqual(tiles[label], shown)
        self.assertTrue(any("256 metric ticks" in item.value for item in app.caption))

    def test_running_replay_adds_ticks(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
        self.assertEqual(len(app.session_state["market_buffer"]), INITIAL_SAMPLE_TICKS + 1)

    def test_price_tile_and_charts_show_the_ticks(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
        ticks = app.session_state["market_buffer"].ticks
        prices = [tick.price for tick in ticks]
        returns = [tick.return_ for tick in ticks]

        self.assertEqual(format_percent(0.0123), "+1.23%")
        self.assertEqual(app.metric[0].value, format_price(prices[-1]))
        self.assertEqual(app.metric[0].delta, format_percent(returns[-1]))

        price, phase, scatter = app.get("plotly_chart")[:3]
        np.testing.assert_array_equal(chart_points(price, "y"), prices)
        np.testing.assert_array_equal(chart_points(phase, "x"), returns[:-1])
        np.testing.assert_array_equal(chart_points(phase, "y"), returns[1:])
        np.testing.assert_array_equal(chart_points(scatter, "x"), [t.volatility for t in ticks])
        np.testing.assert_array_equal(chart_points(scatter, "y"), returns)

    def test_blank_symbol_falls_back_to_the_default(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
        for text, shown in (("   ", "SIM"), ("", "SIM"), (" ABC ", "ABC")):
            app.text_input(key="symbol").set_value(text).run()
            self.assertEqual(app.metric[0].label, f"{shown} simulated price")

    def test_reference_tables_show_estimates_next_to_expected_values(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
        logistic, noise = (table.value for table in app.table[0:4:2])

        self.assertEqual(list(logistic.columns), ["Estimate", "Expected"])
        self.assertEqual(
            logistic["Expected"].tolist(), ["0.69 (ln 2)", "about 0.5", "about 1", "about 0.64"]
        )
        self.assertEqual(
            noise["Expected"].tolist(), ["– (no value)", "about 0.5", "just under 3", "about 2.2"]
        )
        lyapunov = "Lyapunov exponent (per step)"
        self.assertAlmostEqual(float(logistic.loc[lyapunov, "Estimate"]), np.log(2), delta=0.05)
        self.assertAlmostEqual(
            float(logistic.loc["Correlation dimension", "Estimate"]), 1, delta=0.2
        )
        self.assertAlmostEqual(float(logistic.loc["Sample entropy", "Estimate"]), 0.64, delta=0.02)
        self.assertEqual(noise.loc[lyapunov, "Estimate"], "–")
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
        app.number_input(key="drift").set_value(0.005).run()
        app.slider(key="noise").set_value(0.004).run()
        config = FeedConfig(drift=0.005, vol_regime="high", noise_level=0.004, seed=42)
        self.assertEqual(app.session_state["feed"].config, config)

        app.button(key="restart").click().run()
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])
        self.assertEqual(len(app.session_state["market_buffer"]), 100)
        feed = MarketFeed(config)
        for _ in range(INITIAL_SAMPLE_TICKS):
            tick = feed.next_tick(last_timestamp)
        self.assertAlmostEqual(app.session_state["market_buffer"].ticks[-1].price, tick.price)

def p_values(table, column):
    return dict(zip(table.index, table[column]))


class SurrogateViewTests(TestCase):
    """The surrogate tables in each tab. The first run fills the cache (a few seconds)."""

    def test_reference_signals_are_compared_with_both_kinds_of_surrogates(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
        logistic, noise = (table.value for table in app.table[1:4:2])
        expected_columns = ["Shuffled: range", "Shuffled: p", "IAAFT: range", "IAAFT: p"]
        self.assertEqual(list(logistic.columns), expected_columns)
        shuffled, iaaft = surrogate_bands(chaos_noise_reference()[0], "shuffle"), surrogate_bands(
            chaos_noise_reference()[0], "iaaft"
        )
        self.assertTrue(logistic.equals(band_table(shuffled, iaaft, include_estimate=False)))
        for name in ("Lyapunov exponent (per step)", "Correlation dimension", "Sample entropy"):
            self.assertEqual(logistic.loc[name, "Shuffled: p"], "0.050")
            self.assertEqual(logistic.loc[name, "IAAFT: p"], "0.050")
        self.assertEqual(noise.loc["Lyapunov exponent (per step)", "IAAFT: range"], "no value in any of 39")
        for column in ("Shuffled: p", "IAAFT: p"):
            self.assertTrue(all(float(p) > 0.05 for p in noise[column]), noise)
            self.assertGreater(float(logistic.loc["Hurst (DFA)", column]), 0.05)
        self.assertEqual(noise.loc["Lyapunov exponent (per step)", "IAAFT: p"], "1.000")
        self.assertTrue(any("not proof of chaos" in item.value for item in app.caption))

    def test_market_window_is_compared_only_when_paused(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
        self.assertTrue(app.toggle(key="market_bands").disabled)
        tables = len(app.table)
        app.toggle(key="running").set_value(False).run()
        app.toggle(key="market_bands").set_value(True).run()
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])
        self.assertEqual(len(app.table), tables + 1)
        returns = np.array([t.return_ for t in app.session_state["market_buffer"].ticks])
        window = returns[-METRIC_WINDOW:]
        expected = band_table(surrogate_bands(window, "shuffle"), surrogate_bands(window, "iaaft"))
        self.assertTrue(app.table[0].value.equals(expected))

    def series_tab(self, source, **choices):
        app = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
        app.radio(key="source").set_value(source).run()
        for key, value in choices.items():
            app.radio(key=key).set_value(value).run()
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])
        return app

    def test_logistic_example_shows_its_exponent(self):
        app = self.series_tab("Example: logistic map (chaos)")
        table = app.table[-1].value
        window = load_series((EXAMPLES / "logistic_map.csv").read_bytes()).values[-METRIC_WINDOW:]
        lyapunov = surrogate_bands(window, "iaaft")["lyapunov"]
        self.assertEqual(table.loc["Lyapunov exponent (per step)", "Estimate"], f"{lyapunov.value:.3f}")
        self.assertAlmostEqual(lyapunov.value, np.log(2), delta=0.05)
        self.assertEqual(p_values(table, "IAAFT: p")["Sample entropy"], "0.050")
        self.assertEqual(len(app.get("plotly_chart")), 7)  # 3 market, 2 reference, 2 here

    def test_linear_example_leaves_only_the_shuffled_band(self):
        app = self.series_tab("Example: AR(1) (linear noise with memory)")
        table = app.table[-1].value
        self.assertEqual(table.loc["Lyapunov exponent (per step)", "Estimate"], "–")
        for name in ("Hurst (DFA)", "Correlation dimension", "Sample entropy"):
            self.assertEqual(table.loc[name, "Shuffled: p"], "0.050")
            self.assertGreater(float(table.loc[name, "IAAFT: p"]), 0.05)

    def test_volatility_clustering_also_leaves_the_iaaft_band(self):
        app = self.series_tab("Example: GARCH returns (volatility clustering)")
        table = app.table[-1].value
        self.assertEqual(table.loc["Lyapunov exponent (per step)", "Estimate"], "–")
        for name in ("Correlation dimension", "Sample entropy"):
            self.assertEqual(table.loc[name, "Shuffled: p"], "0.050")
            self.assertEqual(table.loc[name, "IAAFT: p"], "0.050")
        self.assertTrue(any("not proof of chaos" in item.value for item in app.caption))

    def test_price_example_defaults_to_log_returns_and_reports_weekends(self):
        app = self.series_tab("Example: simulated prices")
        self.assertEqual(app.radio(key="transform_Example: simulated prices_close").value, "log returns")
        self.assertTrue(any("Weekends" in item.value for item in app.info))
        self.assertTrue(any("400 values of 'close' (log returns)" in c.value for c in app.caption))

    def test_window_slider_moves_the_analysis_window(self):
        app = self.series_tab("Example: logistic map (chaos)")
        slider = app.slider(key="window_end_Example: logistic map (chaos)")
        self.assertEqual((slider.min, slider.max, slider.value), (METRIC_WINDOW, 400, 400))
        slider.set_value(300).run()
        values = load_series((EXAMPLES / "logistic_map.csv").read_bytes()).values
        estimate = format_metric(window_metrics(values[300 - METRIC_WINDOW : 300])["sampen"], 2)
        self.assertEqual(app.table[-1].value.loc["Sample entropy", "Estimate"], estimate)

    def test_transform_error_is_shown_in_plain_words(self):
        app = self.series_tab(
            "Example: AR(1) (linear noise with memory)",
            **{"transform_Example: AR(1) (linear noise with memory)_value": "log returns"},
        )
        self.assertIn("Log returns need values above zero", app.error[0].value)

    def test_upload_waits_for_a_file(self):
        app = self.series_tab("Upload a CSV file")
        self.assertIn("Choose a file to begin", app.info[0].value)
        self.assertEqual(len(app.error), 0)

    def test_uploaded_file_is_read_and_checked(self):
        app = self.series_tab("Upload a CSV file")
        if not hasattr(app, "file_uploader"):
            self.skipTest("this Streamlit version cannot upload files in AppTest")
        uploader = app.file_uploader(key="upload")
        uploader.set_value(("bad.csv", b"date,close\n2024-01-01,abc\n", "text/csv")).run()
        self.assertIn("Could not read 'abc'", app.error[0].value)
        data = (EXAMPLES / "simulated_prices.csv").read_bytes().decode()
        newest_first = "\n".join([data.splitlines()[0], *data.splitlines()[:0:-1]]).encode()
        app.file_uploader(key="upload").set_value(("prices.csv", newest_first, "text/csv")).run()
        self.assertEqual(len(app.error), 0, [e.value for e in app.error])
        self.assertTrue(any("newest first" in item.value for item in app.info))
        self.assertEqual(app.table[-1].value.shape, (4, 5))
