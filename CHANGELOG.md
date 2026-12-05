# Changelog

All notable changes to this project are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## Unreleased

## 0.1.0 - 2026-12-05

The first release.

### Fixed

- The volatility setting now changes the simulated volatility. Before, the
  variance recursion got stuck at its upper limit, so low, medium and high
  looked the same. Low, medium and high now give a long-run standard deviation
  of 0.5%, 1% and 2% per tick.
- Observation noise changes only the reported price, not the price itself or
  its volatility.
- The simulated price stays finite and above zero.
- Neighboring seeds in the browser demo no longer give similar noise.
- A symbol of only spaces now falls back to the default label.
- `streamlit run app.py` starts at once. Before, a first run in a terminal
  stopped at a prompt for an email address.

### Changed

- New estimators. The Lyapunov exponent follows Rosenstein's method and gives
  no value when it finds no clear rate. Hurst uses detrended fluctuation
  analysis (DFA). Sample entropy uses the standard template count.
- All four metrics use returns, not prices.
- Metrics give no value for series with a gap, and the Lyapunov estimate gives
  no value for fast rhythms.
- The Lyapunov value is labelled "per step".
- The market tab's phase-space plot shows consecutive returns, not prices.
- The noise slider is now "Observation noise", from 0 to 0.01, with 0 as the
  default. Before, it was "Noise level", from 0 to 0.1, with 0.02 as the default.
- The default symbol label is SIM instead of SPX.

### Removed

- The "regime" label and its history chart. Its thresholds were made up and
  never checked.

### Added

- Surrogate ranges next to each metric. Each metric is also computed on 39
  shuffled copies of the series (same values, random order) and 39 IAAFT
  copies (same values, about the same spectrum), with a rank p-value for each.
  They show on the "Chaos vs. noise" tab, on the new "Your series" tab, and on
  the market tab when the simulation is paused. The Lyapunov value is shown
  only if no IAAFT copy gives a value too; otherwise the cell says how many
  copies gave one, for example "hidden: 1 of 39 linear-noise copies also gave
  a value". The surrogates are seeded, so the same series always gives the
  same ranges.
- A "Your series" tab. Load a CSV file with a date column and a value column,
  choose the transform (as is, log returns or first differences) and the
  analysis window. Rows are sorted by date; exact repeats and empty values are
  left out with a message; a date with two different values, an unreadable
  date or number, a row with more fields than the header, and files over
  5 MB or 50,000 rows are refused with a plain message. The whole date column
  is read with one layout: year-month-day, month/day/year, day/month/year,
  day.month.year or 31-Jan-24, each with an optional time. Dates that fit both
  month/day/year and day/month/year are refused rather than guessed. A file
  that is not UTF-8 is read as Windows-1252 text, with a note. Four example
  files in `examples/` work without an upload.
- The browser demo shows the Lyapunov exponent of the logistic map for the
  chosen r, computed from the map's formula, with a note on what its sign means.
- Known-answer tests for every estimator, with noise and fake-rhythm controls
  that must give no Lyapunov value.
- The "Chaos vs. noise" tab shows the expected value next to each estimate.
- The README lists the measured limits of the metrics.
- `scripts/false_alarm_rates.py` prints the README's table of how often each
  kind of series leaves the surrogate ranges, and compares mirrored with plain
  IAAFT copies.
- CI runs the tests on Python 3.11 to 3.15 on Linux, macOS and Windows, runs
  the README quick start on each system, audits the dependencies with
  pip-audit, and runs every week.
- `pyproject.toml` with pytest settings, so bare `pytest` works.
- Weekly Dependabot updates for Python packages and GitHub Actions.
