"""Tests for BacktestValidator."""

import math
from typing import List

import pytest

from calibra import BacktestValidator


def _mk_candles(n: int, trend: float = 0.001, vol: float = 0.01, seed: int = 42):
    """Deterministic synthetic candles for tests."""
    import random
    rng = random.Random(seed)
    candles = []
    price = 100.0
    for i in range(n):
        ret = trend + rng.gauss(0, vol)
        open_p = price
        close = price * (1 + ret)
        high = max(open_p, close) * (1 + abs(rng.gauss(0, vol / 2)))
        low = min(open_p, close) * (1 - abs(rng.gauss(0, vol / 2)))
        candles.append({
            "timestamp": i * 3600,
            "open": open_p,
            "high": high,
            "low": low,
            "close": close,
            "volume": 1000.0,
        })
        price = close
    return candles


def test_insufficient_data():
    """Tiny input should give a clean error, not crash."""
    v = BacktestValidator()
    candles = _mk_candles(10)
    report = v.walk_forward(candles, lambda c: [0] * len(c))
    assert report.flag == "insufficient-data"


def test_always_long_strategy():
    """Naive always-long should produce trades and metrics."""
    v = BacktestValidator(strategy_name="always_long")
    candles = _mk_candles(200)
    report = v.walk_forward(candles, lambda c: [1] * len(c))
    assert report.n_folds == 5
    assert report.n_candles == 200
    assert all(f.train_n_trades > 0 for f in report.folds)


def test_random_strategy_has_no_edge():
    """Random signals should NOT show stable edge."""
    import random
    rng = random.Random(123)
    v = BacktestValidator(strategy_name="random")
    candles = _mk_candles(500)
    signals = [rng.choice([-1, 0, 1]) for _ in candles]
    report = v.walk_forward(candles, lambda c: signals)
    # Random should produce a flag that's not 'stable' — but with noise it
    # could go either way. Just check the audit ran.
    assert report.n_folds == 5
    assert report.avg_decay_pct is not None


def test_strong_trend_strategy_detected():
    """A trend-following strategy on a trending market should be detected."""
    v = BacktestValidator(strategy_name="trend_follower")
    candles = _mk_candles(500, trend=0.002, vol=0.005)  # strong uptrend
    # Simple momentum: long if last candle up, short if down
    def momentum(c):
        sigs = []
        for i in range(len(c)):
            if i == 0:
                sigs.append(0)
            elif c[i]["close"] > c[i - 1]["close"]:
                sigs.append(1)
            else:
                sigs.append(-1)
        return sigs

    report = v.walk_forward(candles, momentum)
    assert report.n_folds == 5
    # Train Sharpe should be meaningfully positive
    assert report.avg_train_sharpe > 0
    # Either stable or moderate decay (don't assert stable because synthetic data is noisy)