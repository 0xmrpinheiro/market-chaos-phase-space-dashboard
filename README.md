# Market Chaos & Phase-Space Dashboard

**[Try Chaos vs. Noise in your browser](https://0xmrpinheiro.github.io/market-chaos-phase-space-dashboard/)**
— the lightweight demo needs no installation. The full Streamlit dashboard runs locally below.

An interactive Python and Streamlit dashboard for exploring phase space,
volatility, and chaos metrics on **simulated market data**. Watch a seeded price
simulation, then compare the phase-space plot of a chaotic logistic map with
independent noise. No account, API key, or market data connection is needed.

![Streamlit dashboard showing the logistic map's curved phase-space plot next to the scattered plot for independent noise, each above a table of estimated and expected metrics](docs/dashboard.png)

**Supported:** Python 3.11, 3.12, 3.13, 3.14 and 3.15 on Linux, macOS and Windows.
CI runs the tests on each of these, and runs the quick start below on each system.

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
  phase-space plot and in four standard metrics, on simulated data.
- It is **not** a chaos detector. The metrics have known limits (see
  [How far to trust them](#how-far-to-trust-them)), and they cannot tell
  whether a real market is chaotic.
- It is **not** a trading signal and does not predict prices. It never
  connects to a market. The symbol box is only a label.

## Try it

1. **Chaos vs. noise:** The logistic map (`x[t+1] = 4x[t](1−x[t])`) traces a
   curve when each value is plotted against the next. Independent uniform noise
   has no equivalent update rule, so its points spread across the same axes.
   A table under each plot compares four metrics with the values to expect.
2. **Market simulation:** Adjust drift, volatility, or observation noise, and see
   how new ticks change the price chart and the consecutive-return scatter plot.
   The low, medium, and high settings give returns with a long-run standard
   deviation of 0.5%, 1%, and 2% per tick. The chart window controls visible
   history; the metrics use up to the latest 256 ticks.
3. **Play simulation** pauses or resumes new ticks. **Restart replay** reseeds
   the generator and redraws the initial sample with the selected settings.
   The symbol is a label, not a live ticker lookup.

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

## Development

Run the Python tests from the repository root. They need only the packages
from the quick start.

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
- [`data_feed.py`](data_feed.py) — seeded market simulator and reference signals
- [`chaos_metrics.py`](chaos_metrics.py) — metric estimators
- [`tests/`](tests/) — known-answer, replay, and app smoke tests

## License

[MIT](LICENSE)