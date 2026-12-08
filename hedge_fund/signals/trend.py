"""Price-only quant analysts: trend following and dip buying.

Both read nothing but daily closes, so they form views on anything with a
price history: single stocks, regional and sector ETFs, bonds, gold. That is
what lets one mandate span markets the fundamental analysts cannot read.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np

from hedge_fund.data.protocol import DataClient
from hedge_fund.models import Signal
from hedge_fund.signals.base import QuantModel

_TRADING_DAYS = 252
_SKIP_DAYS = 21          # the 12-1 convention: the latest month is reversal, not trend
_MA_DAYS = 200
_LOOKBACK_CALENDAR_DAYS = 420   # enough calendar days to hold 253 sessions
_VOL_FLOOR = 0.05        # annualized; keeps a dead-flat series from dividing to infinity


def _closes(ticker: str, date: str, data_client: DataClient) -> np.ndarray:
    """Daily closes on or before *date*, oldest first."""
    as_of = datetime.strptime(date[:10], "%Y-%m-%d").date()
    start = (as_of - timedelta(days=_LOOKBACK_CALENDAR_DAYS)).isoformat()
    bars = data_client.get_prices(ticker, start, as_of.isoformat())
    # Point-in-time: a provider that over-returns must not leak later bars.
    kept = sorted((b for b in bars if b.time[:10] <= as_of.isoformat()), key=lambda b: b.time)
    return np.array([b.close for b in kept], dtype=float)


def _annualized_vol(closes: np.ndarray) -> float:
    returns = np.diff(closes) / closes[:-1]
    return max(float(np.std(returns, ddof=1)) * np.sqrt(_TRADING_DAYS), _VOL_FLOOR)


def _abstain(name: str, ticker: str, date: str, sessions: int, needed: int) -> Signal:
    return Signal(
        model_name=name, ticker=ticker, date=date, value=0.0,
        reasoning=f"only {sessions} sessions of history, needs {needed}",
        metadata={"abstained": True},
    )


class TrendModel(QuantModel):
    """Time-series momentum: long what has been rising, short what has been falling.

    Two readings, each scaled by the asset's own volatility so a bond and a
    growth stock are judged on the same footing:

    - 12-1 momentum: the return from 12 months ago to 1 month ago.
    - The gap between the last close and its 200-day average.
    """

    investment_approach = "long_short"
    horizon_days = 21  # rebalanced monthly in the literature (Moskowitz, Ooi & Pedersen)

    def __init__(self, *, momentum_weight: float = 0.6) -> None:
        if not 0.0 <= momentum_weight <= 1.0:
            raise ValueError("momentum_weight must be between 0 and 1")
        self._momentum_weight = momentum_weight

    @property
    def name(self) -> str:
        return "trend"

    def predict(self, ticker: str, date: str, data_client: DataClient) -> Signal:
        closes = _closes(ticker, date, data_client)
        needed = _TRADING_DAYS + 1
        if len(closes) < needed:
            return _abstain(self.name, ticker, date, len(closes), needed)

        vol = _annualized_vol(closes[-needed:])
        momentum = closes[-1 - _SKIP_DAYS] / closes[-needed] - 1.0
        ma_gap = closes[-1] / float(np.mean(closes[-_MA_DAYS:])) - 1.0

        momentum_score = float(np.tanh(momentum / vol))
        # The gap to a 200-day average moves about half as far as a year's return.
        ma_score = float(np.tanh(ma_gap / (vol / 2.0)))
        value = self._momentum_weight * momentum_score + (1.0 - self._momentum_weight) * ma_score

        return Signal(
            model_name=self.name, ticker=ticker, date=date,
            value=self._normalize_to_signal(value),
            reasoning=(
                f"12-1 momentum {momentum:+.1%}, {ma_gap:+.1%} vs 200-day average, "
                f"volatility {vol:.0%}"
            ),
            components={"momentum_12_1": momentum, "ma_gap": ma_gap, "volatility": vol},
        )


class DipModel(QuantModel):
    """Buy short-term weakness inside a long-term uptrend.

    Only speaks when the close is above its 200-day average; there, conviction
    grows as the 14-day RSI falls below 50. It never shorts: an overbought
    reading in an uptrend is not a reason to bet against it.
    """

    investment_approach = "long_only"
    horizon_days = 5  # a pullback either bounces within days or the trend has broken

    @property
    def name(self) -> str:
        return "dip"

    def predict(self, ticker: str, date: str, data_client: DataClient) -> Signal:
        closes = _closes(ticker, date, data_client)
        if len(closes) < _MA_DAYS:
            return _abstain(self.name, ticker, date, len(closes), _MA_DAYS)

        ma_gap = closes[-1] / float(np.mean(closes[-_MA_DAYS:])) - 1.0
        rsi = _rsi(closes)
        value = max(0.0, (50.0 - rsi) / 50.0) if ma_gap > 0 else 0.0

        return Signal(
            model_name=self.name, ticker=ticker, date=date, value=value,
            reasoning=f"RSI {rsi:.0f}, {ma_gap:+.1%} vs 200-day average",
            components={"rsi_14": rsi, "ma_gap": ma_gap},
        )


def _rsi(closes: np.ndarray, period: int = 14) -> float:
    """Simple-average RSI over the last *period* changes; 50 when nothing moved."""
    changes = np.diff(closes[-(period + 1):])
    gains = float(np.sum(changes[changes > 0]))
    losses = float(-np.sum(changes[changes < 0]))
    if gains + losses == 0:
        return 50.0
    return 100.0 * gains / (gains + losses)
