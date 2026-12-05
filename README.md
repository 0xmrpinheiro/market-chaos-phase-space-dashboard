# Market Chaos & Phase-Space Dashboard

**[Try Chaos vs. Noise in your browser](https://0xmrpinheiro.github.io/market-chaos-phase-space-dashboard/)**
— the lightweight demo needs no installation. The full Streamlit dashboard runs locally below.

A chaos-versus-noise teaching explorer in Python and Streamlit. It shows phase-space
plots and four chaos metrics for a seeded **simulated market**, for two reference
signals (a chaotic logistic map and independent noise), and for **your own series**
from a CSV file. Each metric sits next to its range on shuffled and IAAFT surrogate
series, so you can see whether a number is unusual at all. It is not a chaos
detector. No account, API key, or market data connection is needed.

![Streamlit dashboard showing the logistic map's curved phase-space plot next to the scattered plot for independent noise, each above a table of estimated and expected metrics](docs/dashboard.png)

**Supported:** Python 3.11, 3.12, 3.13, 3.14 and 3.15 on Linux, macOS and Windows.
CI runs the tests on each of these, and runs the quick start below on each system.

**Status: complete.** This teaching tool is finished. It still gets bug fixes and
dependency updates, but no new features are planned. If something is broken,
[open an issue](https://github.com/0xmrpinheiro/market-chaos-phase-space-dashboard/issues/new).

## Quick start

You need Python 3.11 to 3.15 and Git. Installing packages needs an internet connection;
the simulation runs locally after that. You do not need to activate the
virtual environment: the commands call its Python directly.

```bash
git clone https://github.com/0xmrpinheiro/market-chaos-phase-space-dashboard.git
cd market-chaos-phase-space-dashboard
```

**macOS / Linux**

On Debian or Ubuntu with the system Python, first run `sudo apt install python3-venv`.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

If `python` is not found, use `py -m venv .venv` in the first line.

Open `http://localhost:8501`. Both tabs have charts immediately; there is no
need to wait for the price buffer to fill. Press Ctrl+C in the terminal to stop
the app.

### Check the install (optional)

This prints the four metrics for the two reference signals of the
"Chaos vs. noise" tab, without starting the app.

macOS / Linux:

```bash
.venv/bin/python -c "from data_feed import chaos_noise_reference as ref; from chaos_metrics import window_metrics as wm; [print(name, {k: v if v is None else round(v, 2) for k, v in wm(s).items()}) for name, s in zip(['logistic', 'noise'], ref())]"
```

Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -c "from data_feed import chaos_noise_reference as ref; from chaos_metrics import window_metrics as wm; [print(name, {k: v if v is None else round(v, 2) for k, v in wm(s).items()}) for name, s in zip(['logistic', 'noise'], ref())]"
```

Output:

```text
logistic {'lyapunov': 0.69, 'hurst': 0.45, 'corr_dim': 0.95, 'sampen': 0.64}
noise {'lyapunov': None, 'hurst': 0.48, 'corr_dim': 2.87, 'sampen': 2.28}
```

These match the expected values. The Lyapunov exponent is near 0.69 (ln 2)
for the logistic map; noise gets no value (`None`). The correlation dimension
is near 1 for the map and just under 3 for noise. Sample entropy is near 0.64
and 2.2. The Hurst value is about 0.5 for both.

## What this is and is not

- It **is** a teaching tool. It shows how chaos and noise look different in a
  phase-space plot and in four standard metrics, and how to compare a metric
  with surrogate data before reading anything into it.
- It is **not** a chaos detector. The metrics have known limits (see
  [How far to trust them](#how-far-to-trust-them)). A value outside both
  surrogate ranges says the series is not plain linear noise; it does not say
  the series is chaotic. Volatility clustering, outliers and changing behavior
  can do the same. The tool cannot tell whether a real market is chaotic.
- It is **not** a trading signal and does not predict prices. It never
  connects to a market or downloads data. The symbol box is only a label.

## Try it

1. **Chaos vs. noise:** The logistic map (`x[t+1] = 4x[t](1−x[t])`) traces a
   curve when each value is plotted against the next. Independent uniform noise
   has no equivalent update rule, so its points spread across the same axes.
   A table under each plot compares four metrics with the values to expect,
   and a second one shows their ranges on surrogate series (see
   [Surrogate ranges in plain words](#surrogate-ranges-in-plain-words)).
2. **Market simulation:** Adjust drift, volatility, or observation noise, and see
   how new ticks change the price chart and the consecutive-return scatter plot.
   The low, medium, and high settings give returns with a long-run standard
   deviation of 0.5%, 1%, and 2% per tick. The chart window controls visible
   history; the metrics use up to the latest 256 ticks.
3. **Play simulation** pauses or resumes new ticks. **Restart replay** reseeds
   the generator and redraws the initial sample with the selected settings.
   The symbol is a label, not a live ticker lookup. While paused, switch on
   **Compute surrogate ranges** to compare the latest 256 returns with surrogates.
4. **Your series:** pick an example or upload a CSV file (see
   [Your own series](#your-own-series)). The tab shows the series, its
   phase-space plot and the four metrics of a 256-value window next to their
   surrogate ranges. A slider moves the window.

The browser demo also shows the Lyapunov exponent of the logistic map for the
chosen r. It comes from the map's formula (the average of log|r(1 − 2x)| over
10,000 steps), not from the plotted points: −0.916 for the 2-cycle at r = 3.2,
−0.370 for the 3-cycle at r = 3.83, and 0.693 (ln 2) at r = 4. The dashboard has
to estimate the same number from data, which is much harder.

## What the metrics mean here

| Metric | What it estimates |
| --- | --- |
| Lyapunov exponent (per step) | How quickly two similar stretches of the series drift apart. A dash means no clear rate was found, which is the normal result for noise. |
| Hurst (DFA) | Whether changes tend to continue (above 0.5) or reverse (below 0.5). |
| Correlation dimension | How many directions the series spreads into when three values in a row make one point. |
| Sample entropy | How rarely similar patterns stay similar after one more value. |

On the market tab, all four use returns, not prices. The dashboard does not
predict prices or test real markets for chaos.

### How far to trust them

The estimators were checked on signals with known answers:

| Metric | Signal (points) | Expected | Measured |
| --- | --- | --- | --- |
| Lyapunov | Logistic map, r = 4 (256) | 0.693 | 0.685 ± 0.011 |
| Lyapunov | Uniform and normal noise (120–300) | no value | no value in all runs |
| Lyapunov | Logistic map, r = 3.5, plus measurement noise (120–300) | no value | no value in all runs |
| Hurst (DFA) | Normal noise (256) | 0.5 | 0.505 ± 0.07 |
| Correlation dimension | Logistic map / uniform noise (300) | 1 / just under 3 | 0.95 ± 0.05 / 2.85 ± 0.12 |
| Sample entropy | Uniform noise (300) | 2.19 | 2.20 ± 0.12 |

Each row covers at least 300 runs; ± is the standard deviation between single windows.
The Lyapunov estimate has limits:

- It suits series that jump from value to value, like the logistic map at r = 4.
  Slowly changing series always give a dash.
- A series that goes up and down at almost every step usually gives a dash too, even
  when it is chaotic. Examples: the logistic map at r = 3.6 and 3.7, and the tent map
  with slopes 1.2 and 1.5. At r = 3.75, about two windows in three give a value.
- Random swings with a regular rhythm can still fool it. Tests used rhythms that repeat
  every 2 to 10 points. On average, it gave a false value in 0.6% of 120-point windows
  and 0.1% of 256-point windows.
- The worst cases were very sharp rhythms. One that repeats every 3.3 points gave a
  false value in 8% of 120-point windows. One that repeats every 3.46 points did so
  in 3% of 256-point windows.
- Measurement noise lowers it. With noise of 1% of the standard deviation, the
  logistic map reads 0.61 instead of 0.69. With 3% noise, it reads 0.57, and most
  256-point windows give a dash (88%). Most 120-point windows still give a value (81%).
- A gap (a missing value) inside the series gives a dash for every metric.

### Surrogate ranges in plain words

A single number such as "sample entropy 1.34" means little on its own. So the
app also computes each metric on 39 made-up copies of the same series, called
surrogates, and shows the lowest and highest value it got. There are two kinds:

- **Shuffled:** the same values in a random order. This is what the series
  would look like if each value were drawn independently. Almost any real
  series with some memory leaves this range, so leaving it says little.
- **IAAFT:** the same values, reordered so that the copy keeps about the same
  spectrum (how much slow and fast movement there is). This is what *linear*
  noise with the same memory would look like. Leaving this range is the more
  interesting result.

The p-value next to each range is a rank test. With 39 copies, a value above
or below all of them gets p = 0.05; a value in the middle gets p near 1. A copy
on which a metric gives no value is left out, so with fewer copies the lowest p
is larger (0.10 with 19 copies). For the Lyapunov exponent, no value counts as
the lowest value instead, so all 39 copies count. The copies use a fixed seed,
so the same series always gives the same table.

How to read the four cases:

| Shuffled | IAAFT | What it suggests |
| --- | --- | --- |
| inside | inside | Nothing to see: the metric looks like it does on noise. |
| outside | inside | The series has memory, but linear noise explains it. |
| outside | outside | Something beyond linear noise: chaos, but also volatility clustering, outliers or a change in behavior. **Not proof of chaos.** |
| inside | outside | Can happen by chance (see the rates below). |

The Lyapunov cell has one more rule: its value is shown only if none of the 39
IAAFT copies gives a value too. Otherwise the cell says what happened, for
example "hidden: 1 of 39 linear-noise copies also gave a value". The value is
hidden even when its p-value is 0.05: one copy with a value is enough.

A real example, from the AR(1) example file (linear noise with memory, last
256 values):

```bash
.venv/bin/python -c "from series_io import load_series; from chaos_metrics import surrogate_bands as sb; from utils import band_table; x = load_series(open('examples/ar1.csv', 'rb').read()).values[-256:]; print(band_table(sb(x, 'shuffle'), sb(x, 'iaaft')).to_string())"
```

```text
                             Estimate        Shuffled: range Shuffled: p           IAAFT: range IAAFT: p
Metric
Lyapunov exponent (per step)        –  no value in any of 39       1.000  no value in any of 39    1.000
Hurst (DFA)                      1.30           0.34 to 0.62       0.050           1.09 to 1.37    0.250
Correlation dimension            2.31           2.58 to 2.98       0.050           2.05 to 2.48    1.000
Sample entropy                   1.34           1.82 to 2.48       0.050           1.14 to 1.65    0.650
```

Three metrics are outside the shuffled range (p = 0.050) and inside the IAAFT
range: the series has memory, and linear noise explains it. The same command
on `examples/logistic_map.csv` puts the Lyapunov exponent (0.685), the
correlation dimension and sample entropy outside both ranges. On
`examples/volatility_clustering.csv` (GARCH returns: no chaos) the correlation
dimension and sample entropy are outside both ranges too. That is why leaving
the IAAFT range is not proof of chaos.

How often each case happened, from `scripts/false_alarm_rates.py`: 200
windows of 256 points for each kind of series, with the app's copies (39 of
each kind, seed 0). "Any" means at least one of the four metrics. GARCH(1,1)
returns have variance (1 − alpha − beta) + alpha × (last return)² + beta ×
(last variance): calm and wild stretches, but no memory in the returns.

| Series | Outside shuffled range | Outside IAAFT range |
| --- | --- | --- |
| Logistic map, r = 4 | Lyapunov, correlation dimension, sample entropy: 100%; Hurst: 3.5% | the same three: 100%; Hurst: 0.5% |
| Logistic map, r = 4, plus noise of 30% of its SD | any: 100% | any: 100% (sample entropy 100%, correlation dimension 41.5%) |
| Logistic map, r = 4, plus noise of 60% of its SD | any: 32.5% | any: 27% (sample entropy 24%, correlation dimension 9.5%) |
| Normal noise | any: 14.5% | any: 7.5% (each metric 0% to 4.5%) |
| AR(1), coefficient 0.5 | any: 71.5% | any: 7.5% (each metric 0% to 4.5%) |
| AR(1), coefficient 0.9 | any: 100% | any: 3.5% (each metric 0% to 1.5%) |
| GARCH, alpha 0.10, beta 0.85 (as in the simulated market) | any: 18% | any: 10% (correlation dimension 6.5%, sample entropy 5%) |
| GARCH, alpha 0.15, beta 0.84 (as in the GARCH example file) | any: 40.5% | any: 36.5% (correlation dimension 27%, sample entropy 27.5%) |
| GARCH, alpha 0.30, beta 0.69 (strong clustering) | any: 75.5% | any: 75% (correlation dimension 64.5%, sample entropy 58.5%) |

To print this table yourself (about 14 minutes with 6 processes in a Linux
container, with `--plain`; `--fast` uses 20 windows and takes about a minute):

```bash
.venv/bin/python scripts/false_alarm_rates.py --plain --workers 6
```

Limits of the surrogate ranges:

- They inherit the limits of the metrics. On the sharp rhythms that fool the
  Lyapunov estimate (see above), the IAAFT rule holds back only some of the
  false values. In the test
  `test_lyapunov_gate_hides_false_values_when_a_linear_copy_has_one` it hid 2
  of 6; the other 4 still show.
- Plain IAAFT treats the series as a loop, so the jump from the last value to
  the first counts as signal. With plain copies, linear series with strong
  memory left the IAAFT range too often: with AR(1) 0.9, 11% of windows for
  Hurst, 9.5% for correlation dimension and 9% for sample entropy, against 5%
  expected. So the app makes its copies from the series followed by its
  mirror image, which has no jump, and keeps a random stretch of the original
  length.
- This changes the null. Each copy still has exactly the same values, but the
  mirrored copies spread wider than plain IAAFT copies. On AR(1) 0.5, a copy's
  lag-1 autocorrelation differs from the series' by about 0.04 (standard
  deviation), against 0.006 for plain copies. So the ranges are wider and the
  test is conservative: on normal noise and AR(1) 0.5 and 0.9, each metric
  left the mirrored range in at most 4.5% of windows (plain copies: up to
  11%). Wider ranges can also hide a real effect. In these runs the loss was
  small: on the noisy logistic map, correlation dimension left the range in
  41.5% of windows with mirrored copies and 45% with plain ones (30% noise),
  and 9.5% against 8% (60% noise). `--plain` prints both side by side.
  `iaaft_surrogate(x, rng, mirror=False)` in `chaos_metrics.py` makes the
  plain copies.
- A window of 256 values is short. With four metrics and two ranges, some
  "outside" results are chance (see the table).

## Your own series

The "Your series" tab reads a CSV file with a header row, a date column and a
value column, for example:

```text
date,close
2024-01-02,101.03
2024-01-03,100.31
```

- **Columns:** the tab guesses the date column (a column named date, time or
  timestamp, else the first one) and the value column (close, price, value or
  return, else the first column with numbers). You can change both.
- **Transform:** you choose it. *Use the values as they are* suits a series that
  already moves around a steady level, such as returns. *Log returns* suits
  prices, and is the default for a column named close or price. *First
  differences* suits a level that can be zero or negative.
- **Order:** rows are sorted by date, and the tab says so if the file was
  newest first or out of order.
- **Repeats and gaps:** rows that repeat an earlier row exactly are left out,
  and so are rows with no value; the tab says how many. A date with two
  different values is an error. Uneven dates (weekends, holidays, missing
  days) are reported but not filled: the metrics treat the rows as evenly spaced.
- **Limits:** up to 5 MB and 50,000 rows, and at least 120 values after the
  transform. The metrics use a window of 256 values (the latest, unless you
  move the slider), because their cost grows with the square of the length.
- **Dates:** year-month-day (2024-01-31) is best, with or without a time;
  dates with a time zone are converted to UTC. The tab also reads
  month/day/year, day/month/year, day.month.year and 31-Jan-24, each with an
  optional time such as `0:00` or `14:30`, and says which one it used. The
  whole column must use one layout. If both month/day/year and day/month/year
  fit every row (no day is above 12, as in monthly data), the file is refused:
  save the dates as year-month-day.
- Separators can be commas, semicolons, tabs or bars. Numbers need a dot as
  the decimal mark and no thousands separators. A row with more fields than
  the header (for example an unquoted 1,234.5 or a separator at the end of
  the line) is an error that names the row.
- Files should be UTF-8. A file that is not is read as Windows-1252 (Western
  European) text, and the tab says so.

Every problem stops with a message that names the row and the value, for
example `Could not read 'abc' in column 'close' (row 6 after the header) as a
number.` The file is read in memory and not stored. The app never downloads
prices: export them from your own source.

Four example files in [`examples/`](examples/) work without an upload and
show the layout: the logistic map, an AR(1) series (linear noise with
memory), GARCH returns (volatility clustering) and simulated prices on
business days.

## Development

Run the Python tests from the repository root. They need only the packages
from the quick start. The 113 tests took 38 seconds on Python 3.11 and 43
seconds on Python 3.15 in a Linux container, and longer on a busy machine.
Most of that is the surrogate checks, which compute each metric on 39 copies.

```bash
.venv/bin/python -m unittest discover -s tests -v
```

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Bare `pytest` also works if you install pytest; `pyproject.toml` holds its
settings. The browser demo has its own tests, which need Node.js:

```bash
node --test tests/browser_demo.test.mjs
```

Changes are listed in [CHANGELOG.md](CHANGELOG.md).

- [`app.py`](app.py) — Streamlit views and replay controls
- [`data_feed.py`](data_feed.py) — seeded market simulator, reference signals and example recipes
- [`chaos_metrics.py`](chaos_metrics.py) — metric estimators and surrogate ranges
- [`series_io.py`](series_io.py) — CSV reading and cleaning for "Your series"
- [`examples/`](examples/) — example CSV files
- [`scripts/false_alarm_rates.py`](scripts/false_alarm_rates.py) — the surrogate false-alarm table
- [`docs/`](docs/) — the browser demo
- [`tests/`](tests/) — known-answer, surrogate, CSV, replay, and app tests

## License

[MIT](LICENSE)