# Market Chaos & Phase-Space Dashboard

An interactive Python and Streamlit dashboard for exploring phase space,
volatility, and chaos metrics on **simulated market data**. Watch a seeded price
simulation, then compare the phase-space plot of a chaotic logistic map with
independent noise. No account, API key, or market data connection is needed.

**[Try Chaos vs. Noise in your browser](https://0xmrpinheiro.github.io/market-chaos-phase-space-dashboard/)**
— the lightweight demo needs no installation. The full Streamlit dashboard runs locally below.

![Streamlit dashboard showing the logistic map's curved phase-space plot next to the scattered plot for independent noise](docs/dashboard.png)

## Quick start

Use Python 3.11 or newer. Installing packages requires an internet connection;
the simulation runs locally after that.

```bash
git clone https://github.com/0xmrpinheiro/market-chaos-phase-space-dashboard.git
cd market-chaos-phase-space-dashboard
```

**macOS / Linux**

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

Open `http://localhost:8501`. Both tabs have charts immediately; there is no
need to wait for the price buffer to fill.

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
| Lyapunov exponent | How quickly two similar stretches of the series drift apart. A dash means no clear rate was found, which is the normal result for noise. |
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

Each row covers at least 300 runs; ± is the spread between single windows.
The Lyapunov estimate has limits:

- It suits series that jump from value to value, like the logistic map. Slowly
  changing series always give a dash.
- Random swings with a regular rhythm can fool it. For most rhythms tested, it gave
  a false value in under 4% of 120-point windows and under 1% of 256-point windows.
- The worst case was a sharp rhythm that repeats every 2.3 points: 13% and 7%.
- Measurement noise of about 1% lowers it: the logistic map then reads 0.61.

## Development

From the repository root, with the virtual environment activated:

```bash
python -m unittest discover -s tests -v
```

- [`app.py`](app.py) — Streamlit views and replay controls
- [`data_feed.py`](data_feed.py) — seeded market simulator and reference signals
- [`chaos_metrics.py`](chaos_metrics.py) — metric estimators
- [`tests/`](tests/) — known-answer, replay, and app smoke tests

## License

[MIT](LICENSE)