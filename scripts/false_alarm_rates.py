"""How often each metric leaves its surrogate range, on series with known answers.

This prints the tables in the README section "Surrogate ranges in plain words".
Each window is a fresh 256-point series. The copies are made exactly as the app
makes them: 39 shuffled and 39 mirrored IAAFT copies, seed 0. With --plain,
each window also gets 39 plain IAAFT copies (no mirror image), to compare the
two, and the spread of the copies' lag-1 autocorrelation is printed.

    python scripts/false_alarm_rates.py              # the README's run
    python scripts/false_alarm_rates.py --fast       # 20 windows, a quick look
    python scripts/false_alarm_rates.py --windows 100 --workers 4 --plain

Run it from the repository root or from anywhere: it finds the modules itself.
The rates are counts over windows, so with few windows they move a lot.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chaos_metrics import (  # noqa: E402
    SURROGATE_COUNT,
    SurrogateBand,
    iaaft_surrogate,
    make_surrogates,
    window_metrics,
)
from data_feed import ar1_series, garch_returns  # noqa: E402

WINDOW = 256
README_WINDOWS = 200
FAST_WINDOWS = 20
METRICS = ("lyapunov", "hurst", "corr_dim", "sampen")
NAMES = {
    "lyapunov": "Lyapunov",
    "hurst": "Hurst",
    "corr_dim": "correlation dimension",
    "sampen": "sample entropy",
}


def logistic(seed: int, noise: float = 0.0) -> np.ndarray:
    """Logistic map at r = 4 from a random start, plus noise as a share of its SD."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.1, 0.9)
    out = np.empty(WINDOW + 100)
    for i in range(len(out)):
        x = 4 * x * (1 - x)
        out[i] = x
    out = out[100:]
    return out + noise * out.std() * rng.standard_normal(WINDOW)


# Label, then a function of the seed. GARCH(1,1): variance[t+1] =
# (1 - alpha - beta) + alpha * return[t]**2 + beta * variance[t].
SERIES = {
    "logistic": ("Logistic map, r = 4", lambda s: logistic(s)),
    "logistic_noise30": (
        "Logistic map, r = 4, plus normal noise of 30% of its SD", lambda s: logistic(s, 0.3)
    ),
    "logistic_noise60": (
        "Logistic map, r = 4, plus normal noise of 60% of its SD", lambda s: logistic(s, 0.6)
    ),
    "normal": ("Normal noise", lambda s: np.random.default_rng(s).standard_normal(WINDOW)),
    "ar05": ("AR(1), coefficient 0.5", lambda s: ar1_series(WINDOW, 0.5, seed=s)),
    "ar09": ("AR(1), coefficient 0.9", lambda s: ar1_series(WINDOW, 0.9, seed=s)),
    "garch_market": (
        "GARCH(1,1), alpha 0.10, beta 0.85 (the simulated market)",
        lambda s: garch_returns(WINDOW, 0.10, 0.85, seed=s),
    ),
    "garch_example": (
        "GARCH(1,1), alpha 0.15, beta 0.84 (the GARCH example file)",
        lambda s: garch_returns(WINDOW, 0.15, 0.84, seed=s),
    ),
    "garch_strong": (
        "GARCH(1,1), alpha 0.30, beta 0.69 (strong clustering)",
        lambda s: garch_returns(WINDOW, 0.30, 0.69, seed=s),
    ),
}


def lag1(x: np.ndarray) -> float:
    return float(np.corrcoef(x[:-1], x[1:])[0, 1])


def outside(x: np.ndarray, observed: dict, copies: list[np.ndarray], kind: str) -> dict:
    on_copies = [window_metrics(c) for c in copies]
    return {
        name: SurrogateBand(
            kind, observed[name], tuple(m[name] for m in on_copies), name == "lyapunov"
        ).outside
        for name in METRICS
    }


def job(task: tuple[str, int, bool]) -> dict:
    name, seed, plain = task
    x = SERIES[name][1](seed)
    observed = window_metrics(x)
    mirrored = make_surrogates(x, "iaaft")  # exactly the app's copies
    result = {
        "name": name,
        "shuffle": outside(x, observed, make_surrogates(x, "shuffle"), "shuffle"),
        "iaaft": outside(x, observed, mirrored, "iaaft"),
    }
    if plain:
        rng = np.random.default_rng(0)
        copies = [iaaft_surrogate(x, rng, mirror=False) for _ in range(SURROGATE_COUNT)]
        result["plain"] = outside(x, observed, copies, "iaaft")
        base = lag1(x)
        result["lag1"] = {
            "iaaft": [lag1(c) - base for c in mirrored],
            "plain": [lag1(c) - base for c in copies],
        }
    return result


def percent(flags: list[bool]) -> str:
    return f"{100 * np.mean(flags):.1f}%"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--windows", type=int, default=README_WINDOWS,
                        help=f"windows per series (default {README_WINDOWS}, as in the README)")
    parser.add_argument("--fast", action="store_true",
                        help=f"only {FAST_WINDOWS} windows per series, for a quick look")
    parser.add_argument("--plain", action="store_true",
                        help="also compare with plain IAAFT copies (no mirror image)")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1),
                        help="processes to use (default: up to 4)")
    parser.add_argument("--series", nargs="+", choices=sorted(SERIES), default=list(SERIES),
                        help="which series to run (default: all)")
    args = parser.parse_args()
    windows = FAST_WINDOWS if args.fast else args.windows

    tasks = [(name, 1000 + i, args.plain) for name in args.series for i in range(windows)]
    start = time.time()
    with Pool(args.workers) as pool:
        results = pool.map(job, tasks, chunksize=2)

    print(f"{windows} windows of {WINDOW} points per series; {SURROGATE_COUNT} copies of each "
          "kind, seed 0, as in the app. 'any' = at least one of the four metrics.\n")
    print("| Series | Outside shuffled range | Outside IAAFT range |")
    print("| --- | --- | --- |")
    for name in args.series:
        rows = [r for r in results if r["name"] == name]
        cells = []
        for kind in ("shuffle", "iaaft"):
            each = ", ".join(f"{NAMES[m]} {percent([r[kind][m] for r in rows])}" for m in METRICS)
            cells.append(f"any: {percent([any(r[kind].values()) for r in rows])} ({each})")
        print(f"| {SERIES[name][0]} | {cells[0]} | {cells[1]} |")

    if args.plain:
        print("\nMirrored IAAFT (the app) against plain IAAFT: share of windows outside the range.\n")
        print("| Series | Any: mirrored / plain | "
              + " | ".join(f"{NAMES[m].capitalize()}: mirrored / plain" for m in METRICS) + " |")
        print("| --- " * (len(METRICS) + 2) + "|")
        for name in args.series:
            rows = [r for r in results if r["name"] == name]
            cells = [f"{percent([any(r['iaaft'].values()) for r in rows])} / "
                     f"{percent([any(r['plain'].values()) for r in rows])}"]
            cells += [f"{percent([r['iaaft'][m] for r in rows])} / "
                      f"{percent([r['plain'][m] for r in rows])}" for m in METRICS]
            print(f"| {SERIES[name][0]} | " + " | ".join(cells) + " |")
        print("\nLag-1 autocorrelation of each copy minus that of its series "
              "(mean and standard deviation over all copies):")
        for name in args.series:
            rows = [r for r in results if r["name"] == name]
            parts = []
            for kind, label in (("iaaft", "mirrored"), ("plain", "plain")):
                diffs = np.concatenate([r["lag1"][kind] for r in rows])
                parts.append(f"{label} {diffs.mean():+.3f} +- {diffs.std():.3f}")
            print(f"  {SERIES[name][0]}: " + "; ".join(parts))

    print(f"\nTook {time.time() - start:.0f} s with {args.workers} workers.")


if __name__ == "__main__":
    main()
