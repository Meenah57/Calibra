"""Tests for RegimeDetector."""

import math

import pytest

from calibra import RegimeDetector


def _mk_candles(n: int, trend: float = 0.0, vol: float = 0.01, seed: int = 42):
    """Generate deterministic candles."""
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


def test_strong_uptrend_detected():
    """Sustained positive drift should classify as trending_up."""
    d = RegimeDetector()
    candles = _mk_candles(200, trend=0.003, vol=0.005)  # strong uptrend
    snap = d.detect(candles)
    assert snap.regime == "trending_up"
    assert snap.trend_pct > 5
    assert snap.confidence > 0.6


def test_strong_downtrend_detected():
    d = RegimeDetector()
    candles = _mk_candles(200, trend=-0.003, vol=0.005)
    snap = d.detect(candles)
    assert snap.regime == "trending_down"


def test_chop_detected():
    """Low vol, no trend → chop."""
    d = RegimeDetector()
    candles = _mk_candles(200, trend=0.0, vol=0.003)  # very low vol
    snap = d.detect(candles)
    assert snap.regime in ("chop", "squeeze")
    assert snap.volatility_annualized < 0.5


def test_high_vol_detected():
    d = RegimeDetector()
    candles = _mk_candles(200, trend=0.0, vol=0.04)  # high vol
    snap = d.detect(candles)
    assert snap.regime == "high_vol"
    assert snap.volatility_annualized > 1.0


def test_squeeze_detected():
    """Very low vol → squeeze."""
    d = RegimeDetector()
    candles = _mk_candles(200, trend=0.0, vol=0.0001)  # ultra low vol
    snap = d.detect(candles)
    assert snap.regime == "squeeze"


def test_insufficient_data():
    d = RegimeDetector()
    snap = d.detect(_mk_candles(5))
    assert snap.regime == "unknown"
    assert snap.confidence == 0.0


def test_granularity_4h():
    """Granularity should affect annualization."""
    d = RegimeDetector()
    candles = _mk_candles(50, trend=0.001, vol=0.005, seed=99)
    snap_1h = d.detect(candles, granularity_hours=1.0)
    snap_4h = d.detect(candles, granularity_hours=4.0)
    # Same raw vol, but 4h bars annualize differently
    # 4h bars → fewer observations per year → different annualized vol
    assert snap_1h.volatility_annualized != snap_4h.volatility_annualized


def test_custom_thresholds():
    """Custom thresholds should change classification."""
    d = RegimeDetector(high_vol_threshold=0.5)  # stricter
    candles = _mk_candles(200, trend=0.0, vol=0.04)  # would normally be high_vol
    snap = d.detect(candles)
    assert snap.regime == "high_vol"  # still high_vol since vol > 0.5


def test_snapshot_to_dict():
    d = RegimeDetector()
    candles = _mk_candles(100, trend=0.001, vol=0.005, seed=1)
    snap = d.detect(candles)
    d_dict = snap.to_dict()
    assert "regime" in d_dict
    assert "volatility_annualized" in d_dict
    assert "computed_at" in d_dict


def test_regime_breakdown_by_function():
    """regime_breakdown should slice records by callable."""
    from calibra import IntentEnvelope, TradeRecord, regime_breakdown

    # Make some records at different timestamps
    records = []
    for i, regime in enumerate(["trending_up", "chop", "trending_up"]):
        intent = IntentEnvelope(
            symbol="BTCUSDT", side="buy", size_pct=0.1,
            thesis=f"trade {i}", confidence=0.7,
            timestamp=float(i * 1000),
        )
        records.append(TradeRecord(
            intent=intent,
            filled_price=100, closed_price=110,
            pnl_pct=10.0, thesis_was_correct=True, closed_at=1.0,
        ))

    snapshots = [
        # pretend regime detector returned these at the same timestamps
        type("S", (), {"computed_at": 0.0, "regime": "trending_up"})(),
        type("S", (), {"computed_at": 1000.0, "regime": "chop"})(),
        type("S", (), {"computed_at": 2000.0, "regime": "trending_up"})(),
    ]
    breakdown = regime_breakdown(records, snapshots)
    assert "trending_up" in breakdown
    assert "chop" in breakdown
    assert breakdown["trending_up"]["n_trades"] == 2
    assert breakdown["chop"]["n_trades"] == 1