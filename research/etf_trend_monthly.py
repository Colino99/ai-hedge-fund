"""Monthly backtest of the trend analyst on a multi-asset ETF universe.

A simplified, monthly-bar version of hedge_fund/signals/trend.py: the same
two readings (12-1 momentum and the gap to a ~200-day average, here 10
months), each scaled by the asset's own volatility. It is NOT the fund
engine: no daily bars, no drawdown brakes, no market-impact model.

Decisions use closes up to month-end t and earn the return of month t+1.

    python etf_trend_monthly.py etf_monthly_adj_close.csv
"""

from __future__ import annotations

import sys

import numpy as np

MAX_POSITION = 0.25      # ten diversified funds, so a wider cap than the 15% used for single stocks
COST_PER_TURNOVER = 0.001  # 10 bps on every dollar traded
VOL_FLOOR = 0.05
MOMENTUM_WEIGHT = 0.6
LOOKBACK = 12            # months


def load(path):
    tickers, series = [], []
    for line in open(path):
        parts = line.strip().split(",")
        tickers.append(parts[0])
        series.append([float(x) for x in parts[4:]])
    return tickers, np.array(series).T  # months x assets


def score(closes):
    """Trend conviction in [-1, 1] from closes up to and including the last row."""
    window = closes[-(LOOKBACK + 1):]
    returns = window[1:] / window[:-1] - 1.0
    vol = np.maximum(returns.std(axis=0, ddof=1) * np.sqrt(12), VOL_FLOOR)
    momentum = closes[-2] / closes[-(LOOKBACK + 1)] - 1.0   # 12 months ago to 1 month ago
    ma_gap = closes[-1] / closes[-10:].mean(axis=0) - 1.0
    return MOMENTUM_WEIGHT * np.tanh(momentum / vol) + (1 - MOMENTUM_WEIGHT) * np.tanh(ma_gap / (vol / 2))


def weights(closes):
    """Long-only, conviction-weighted, capped per position; the rest stays in cash."""
    conviction = np.maximum(score(closes), 0.0)
    if conviction.sum() == 0:
        return np.zeros_like(conviction)
    target = conviction / conviction.sum()
    for _ in range(20):  # hand the excess of capped names to the others
        over = target > MAX_POSITION
        if not over.any():
            break
        excess = (target[over] - MAX_POSITION).sum()
        target[over] = MAX_POSITION
        room = (~over) & (target > 0)
        if not room.any():
            break
        target[room] += excess * target[room] / target[room].sum()
    return np.minimum(target, MAX_POSITION)


def stats(returns):
    equity = np.cumprod(1 + returns)
    years = len(returns) / 12
    cagr = equity[-1] ** (1 / years) - 1
    vol = returns.std(ddof=1) * np.sqrt(12)
    drawdown = (equity / np.maximum.accumulate(equity) - 1).min()
    return cagr, vol, returns.mean() * 12 / vol, drawdown, equity[-1]


def main(path):
    tickers, closes = load(path)
    asset_returns = closes[1:] / closes[:-1] - 1.0   # row i: month i -> i+1
    first = LOOKBACK                                  # first month-end with a full lookback

    strategy, held, turnover_total, invested = [], np.zeros(len(tickers)), 0.0, []
    for t in range(first, len(closes) - 1):
        target = weights(closes[: t + 1])
        turnover = np.abs(target - held).sum()
        month = asset_returns[t]
        strategy.append(target @ month - turnover * COST_PER_TURNOVER)
        turnover_total += turnover
        invested.append(target.sum())
        held = target * (1 + month) / (1 + target @ month)   # weights drift with prices
    strategy = np.array(strategy)

    window = asset_returns[first:]
    spy, ief = tickers.index("SPY"), tickers.index("IEF")
    rows = {
        "Tendencia (estrategia)": strategy,
        "SPY (comprar y mantener)": window[:, spy],
        "60/40 SPY/IEF": 0.6 * window[:, spy] + 0.4 * window[:, ief],
        "10 ETFs a partes iguales": window.mean(axis=1),
    }
    print(f"Meses: {len(strategy)}  ({len(strategy) / 12:.1f} años)")
    print(f"{'':28}{'CAGR':>8}{'Vol':>8}{'Sharpe':>8}{'MaxDD':>8}{'x capital':>11}")
    for name, r in rows.items():
        cagr, vol, sharpe, dd, mult = stats(r)
        print(f"{name:28}{cagr:8.1%}{vol:8.1%}{sharpe:8.2f}{dd:8.1%}{mult:11.2f}")
    print(f"Rotación anual: {turnover_total / (len(strategy) / 12):.0%}   Inversión media: {np.mean(invested):.0%}")

    print("\nPor año (estrategia vs SPY):")
    for y in range(2015, 2027):
        idx = [i for i in range(len(strategy)) if 2014 + (first + 1 + i) // 12 == y]
        if idx:
            s = np.prod(1 + strategy[idx]) - 1
            b = np.prod(1 + window[idx, spy]) - 1
            print(f"  {y}  {s:+7.1%}  {b:+7.1%}  ({len(idx)} meses)")

    last = weights(closes)
    print("\nCartera objetivo a cierre del último mes:")
    for tk, w in sorted(zip(tickers, last), key=lambda x: -x[1]):
        if w > 0:
            print(f"  {tk:5}{w:6.1%}")
    print(f"  Caja {1 - last.sum():6.1%}")


if __name__ == "__main__":
    main(sys.argv[1])
