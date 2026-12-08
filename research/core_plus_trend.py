"""Blend a fixed SPY core with the trend sleeve from etf_trend_monthly.py.

    python core_plus_trend.py etf_monthly_adj_close.csv
"""

from __future__ import annotations

import sys

import numpy as np

from etf_trend_monthly import COST_PER_TURNOVER, LOOKBACK, load, stats, weights


def main(path):
    tickers, closes = load(path)
    rets = closes[1:] / closes[:-1] - 1.0
    spy = tickers.index("SPY")
    print(f"{'Núcleo SPY':12}{'CAGR':>8}{'Vol':>8}{'Sharpe':>8}{'MaxDD':>8}{'x capital':>11}")
    for core in (0.0, 0.3, 0.5, 0.7, 1.0):
        out, held = [], np.zeros(len(tickers))
        for t in range(LOOKBACK, len(closes) - 1):
            target = (1 - core) * weights(closes[: t + 1])
            target[spy] += core
            month = rets[t]
            out.append(target @ month - np.abs(target - held).sum() * COST_PER_TURNOVER)
            held = target * (1 + month) / (1 + target @ month)
        cagr, vol, sharpe, dd, mult = stats(np.array(out))
        print(f"{core:12.0%}{cagr:8.1%}{vol:8.1%}{sharpe:8.2f}{dd:8.1%}{mult:11.2f}")


if __name__ == "__main__":
    main(sys.argv[1])
