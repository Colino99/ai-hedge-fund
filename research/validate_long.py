"""Out-of-sample check of the SPY-core + trend blends on a longer history.

The 30% core was picked by looking at Feb 2015 - Nov 2026. Here the same
rules run on an earlier window that played no part in that choice
(including 2008), and on the full history.

    python validate_long.py etf_monthly_adj_close_2006.csv
"""

from __future__ import annotations

import sys
from datetime import date

import numpy as np

from etf_trend_monthly import COST_PER_TURNOVER, LOOKBACK, stats, weights

CORES = (0.0, 0.3, 0.5, 0.7, 1.0)
IN_SAMPLE_START = date(2015, 2, 1)   # first earned month of the window the 30% was chosen on


def load_aligned(path):
    tickers, series, starts = [], [], set()
    for line in open(path):
        parts = line.strip().split(",")
        tickers.append(parts[0])
        starts.add((parts[1], parts[3]))
        series.append([float(x) for x in parts[4:]])
    if len(starts) != 1:
        raise SystemExit(f"series are not aligned (start, count): {sorted(starts)}")
    start, _ = starts.pop()
    return tickers, np.array(series).T, date.fromisoformat(start)


def month_of(start, i):
    m = start.month - 1 + i
    return date(start.year + m // 12, m % 12 + 1, 1)


def run(closes, spy, core):
    rets = closes[1:] / closes[:-1] - 1.0
    out, held = [], np.zeros(closes.shape[1])
    for t in range(LOOKBACK, len(closes) - 1):
        target = (1 - core) * weights(closes[: t + 1])
        target[spy] += core
        month = rets[t]
        out.append(target @ month - np.abs(target - held).sum() * COST_PER_TURNOVER)
        held = target * (1 + month) / (1 + target @ month)
    return np.array(out)


def table(title, results, mask):
    n = int(mask.sum())
    print(f"\n{title}  ({n} meses, {n / 12:.1f} años)")
    if n < 12:
        print("  sin datos suficientes")
        return
    print(f"{'Núcleo SPY':12}{'CAGR':>8}{'Vol':>8}{'Sharpe':>8}{'MaxDD':>8}")
    for core, r in results.items():
        cagr, vol, sharpe, dd, _ = stats(r[mask])
        print(f"{core:12.0%}{cagr:8.1%}{vol:8.1%}{sharpe:8.2f}{dd:8.1%}")


def main(path):
    tickers, closes, start = load_aligned(path)
    spy = tickers.index("SPY")
    results = {c: run(closes, spy, c) for c in CORES}
    # Return i is earned over the month after month-end LOOKBACK + i.
    earned = [month_of(start, LOOKBACK + 1 + i) for i in range(len(results[0.0]))]
    earned = np.array(earned)
    print(f"Datos: {start} a {month_of(start, len(closes) - 1)}, {len(tickers)} ETFs")
    table("Fuera de muestra (antes de feb 2015)", results, earned < IN_SAMPLE_START)
    table("Dentro de muestra (feb 2015 en adelante)", results, earned >= IN_SAMPLE_START)
    table("Historia completa", results, np.ones(len(earned), bool))
    crisis = (earned >= date(2007, 11, 1)) & (earned <= date(2009, 2, 1))
    if crisis.any():
        print("\nCrisis 2008 (nov 2007 - feb 2009), rentabilidad acumulada:")
        for core, r in results.items():
            print(f"  núcleo {core:4.0%}: {np.prod(1 + r[crisis]) - 1:+.1%}")


if __name__ == "__main__":
    main(sys.argv[1])
