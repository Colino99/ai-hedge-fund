"""Tests for the price-only analysts (TrendModel, DipModel)."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from hedge_fund.data.models import Price
from hedge_fund.signals import ALPHA_MODEL_REGISTRY, DipModel, TrendModel

AS_OF = "2025-06-30"


class MockPriceClient:
    """Serves a fixed close series ending on AS_OF, one bar per calendar day."""

    def __init__(self, closes, end=AS_OF, extra_future=0):
        last = date.fromisoformat(end)
        days = [last - timedelta(days=len(closes) - 1 - i) for i in range(len(closes))]
        self._bars = [_bar(d, c) for d, c in zip(days, closes)]
        # Bars after AS_OF, at an absurd price: a model that reads them is leaking.
        self._bars += [_bar(last + timedelta(days=i + 1), 1e9) for i in range(extra_future)]

    def get_prices(self, ticker, start_date, end_date, **kwargs):
        return list(self._bars)


def _bar(day, close):
    return Price(open=close, close=close, high=close, low=close, volume=1000, time=day.isoformat())


def _drift(n, daily):
    """A series compounding at *daily*, with a small zigzag so volatility is not zero."""
    out, level = [], 100.0
    for i in range(n):
        level *= 1 + daily + (0.004 if i % 2 else -0.004)
        out.append(level)
    return out


class TestTrend:
    def test_registered(self):
        assert ALPHA_MODEL_REGISTRY["trend"] is TrendModel
        assert ALPHA_MODEL_REGISTRY["dip"] is DipModel

    def test_rising_series_is_bullish(self):
        sig = TrendModel().predict("X", AS_OF, MockPriceClient(_drift(300, 0.001)))
        assert sig.value > 0.5
        assert sig.components["momentum_12_1"] > 0

    def test_falling_series_is_bearish(self):
        sig = TrendModel().predict("X", AS_OF, MockPriceClient(_drift(300, -0.001)))
        assert sig.value < -0.5

    def test_value_stays_in_bounds(self):
        sig = TrendModel().predict("X", AS_OF, MockPriceClient(_drift(300, 0.01)))
        assert -1.0 <= sig.value <= 1.0

    def test_short_history_abstains(self):
        sig = TrendModel().predict("X", AS_OF, MockPriceClient(_drift(100, 0.001)))
        assert sig.value == 0.0
        assert sig.metadata["abstained"] is True

    def test_ignores_bars_after_the_date(self):
        clean = TrendModel().predict("X", AS_OF, MockPriceClient(_drift(300, -0.001)))
        leaky = TrendModel().predict("X", AS_OF, MockPriceClient(_drift(300, -0.001), extra_future=5))
        assert leaky.value == clean.value

    def test_rejects_bad_weight(self):
        with pytest.raises(ValueError):
            TrendModel(momentum_weight=1.5)


class TestDip:
    def test_pullback_in_uptrend_is_bullish(self):
        closes = _drift(300, 0.002)
        for _ in range(12):  # twelve straight down days, still far above the average
            closes.append(closes[-1] * 0.995)
        sig = DipModel().predict("X", AS_OF, MockPriceClient(closes))
        assert sig.value > 0.5
        assert sig.components["ma_gap"] > 0

    def test_weakness_in_downtrend_is_ignored(self):
        sig = DipModel().predict("X", AS_OF, MockPriceClient(_drift(300, -0.002)))
        assert sig.value == 0.0

    def test_never_shorts(self):
        sig = DipModel().predict("X", AS_OF, MockPriceClient(_drift(300, 0.01)))
        assert sig.value == 0.0

    def test_short_history_abstains(self):
        sig = DipModel().predict("X", AS_OF, MockPriceClient(_drift(50, 0.001)))
        assert sig.metadata["abstained"] is True
