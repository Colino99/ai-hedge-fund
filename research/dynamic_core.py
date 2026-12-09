"""Fixed SPY core vs a core held only while SPY's own trend is positive.

When SPY's trend score is negative, the core's slice goes to the trend
sleeve instead (which may itself hold bonds, gold or cash).

    python dynamic_core.py etf_monthly_adj_close_2006.csv
"""

from __future__ import annotations

import sys

import numpy as np

from etf_trend_monthly import COST_PER_TURNOVER, LOOKBACK, score, stats, weights
from validate_long import IN_SAMPLE_START, load_aligned, month_of


def run(closes, spy, core, dynamic):
    rets = closes[1:] / closes[:-1] - 1.0
    out, held = [], np.zeros(closes.shape[1])
    for t in range(LOOKBACK, len(closes) - 1):
        history = closes[: t + 1]
        on = (not dynamic) or score(history)[spy] > 0
        sleeve = weights(history)
        target = (1 - core) * sleeve if on else sleeve.copy()
        if on:
            target[spy] += core
        month = rets[t]
        out.append(target @ month - np.abs(target - held).sum() * COST_PER_TURNOVER)
        held = target * (1 + month) / (1 + target @ month)
    return np.array(out)


def main(path):
    tickers, closes, start = load_aligned(path)
    spy = tickers.index("SPY")
    n = len(closes) - 1 - LOOKBACK
    earned = np.array([month_of(start, LOOKBACK + 1 + i) for i in range(n)])
    periods = {
        "Fuera de muestra (2007-2015)": earned < IN_SAMPLE_START,
        "Dentro de muestra (2015-2026)": earned >= IN_SAMPLE_START,
        "Historia completa": np.ones(n, bool),
    }
    cases = [("Solo tendencia", 0.0, False)]
    for core in (0.3, 0.5):
        cases += [(f"Núcleo fijo {core:.0%}", core, False), (f"Núcleo variable {core:.0%}", core, True)]
    cases.append(("Solo SPY", 1.0, False))
    results = {name: run(closes, spy, core, dyn) for name, core, dyn in cases}
    for title, mask in periods.items():
        print(f"\n{title}  ({int(mask.sum()) / 12:.1f} años)")
        print(f"{'':24}{'CAGR':>8}{'Vol':>8}{'Sharpe':>8}{'MaxDD':>8}")
        for name, r in results.items():
            cagr, vol, sharpe, dd, _ = stats(r[mask])
            print(f"{name:24}{cagr:8.1%}{vol:8.1%}{sharpe:8.2f}{dd:8.1%}")


if __name__ == "__main__":
    main(sys.argv[1])
