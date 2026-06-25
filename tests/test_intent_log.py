"""Tests for IntentLog."""

import tempfile
from pathlib import Path

import pytest

from calibra import IntentEnvelope, IntentLog, TradeRecord


def test_envelope_validation():
    """IntentEnvelope rejects invalid input."""
    # Valid
    IntentEnvelope(symbol="BTCUSDT", side="buy", size_pct=0.1, thesis="test thesis", confidence=0.5)

    # Bad side
    with pytest.raises(ValueError):
        IntentEnvelope(symbol="BTCUSDT", side="long", size_pct=0.1, thesis="test", confidence=0.5)

    # Bad confidence
    with pytest.raises(ValueError):
        IntentEnvelope(symbol="BTCUSDT", side="buy", size_pct=0.1, thesis="test", confidence=1.5)

    # Bad size
    with pytest.raises(ValueError):
        IntentEnvelope(symbol="BTCUSDT", side="buy", size_pct=1.5, thesis="test", confidence=0.5)

    # Bad thesis (too short)
    with pytest.raises(ValueError):
        IntentEnvelope(symbol="BTCUSDT", side="buy", size_pct=0.1, thesis="hi", confidence=0.5)


def test_record_and_retrieve():
    log = IntentLog()
    intent = IntentEnvelope(
        symbol="BTCUSDT", side="buy", size_pct=0.1,
        thesis="RSI oversold", confidence=0.7,
    )
    iid = log.record(intent)
    assert iid == intent.intent_id

    records = log.get_records()
    assert len(records) == 1
    assert records[0].intent.symbol == "BTCUSDT"
    assert records[0].is_closed is False


def test_record_outcome():
    log = IntentLog()
    intent = IntentEnvelope(
        symbol="BTCUSDT", side="buy", size_pct=0.1,
        thesis="RSI oversold bounce setup", confidence=0.8,
    )
    log.record(intent)
    log.record_outcome(
        intent_id=intent.intent_id,
        filled_price=67000,
        closed_price=68500,
        pnl_pct=2.24,
        thesis_was_correct=True,
        hold_hours=18,
    )
    records = log.get_records(only_closed=True)
    assert len(records) == 1
    r = records[0]
    assert r.is_closed is True
    assert r.realized_outcome == 1
    assert r.pnl_pct == 2.24


def test_persistence():
    with tempfile.NamedTemporaryFile(suffix=".db") as f:
        path = f.name
    # First session
    log1 = IntentLog(store=path)
    intent = IntentEnvelope(
        symbol="ETHUSDT", side="sell", size_pct=0.05,
        thesis="Mean reversion setup", confidence=0.6,
    )
    log1.record(intent)
    log1.close()
    # Second session — should see the same record
    log2 = IntentLog(store=path)
    records = log2.get_records()
    assert len(records) == 1
    assert records[0].intent.symbol == "ETHUSDT"
    log2.close()


def test_coverage():
    log = IntentLog()
    for i in range(10):
        log.record(IntentEnvelope(
            symbol="BTCUSDT", side="buy", size_pct=0.1,
            thesis=f"thesis {i}", confidence=0.5 + i * 0.05,
        ))
    cov = log.coverage()
    assert cov["total_intents"] == 10
    assert cov["total_outcomes"] == 0
    assert cov["outcome_coverage_pct"] == 0.0


def test_filter_by_symbol():
    log = IntentLog()
    for sym in ("BTCUSDT", "ETHUSDT", "BTCUSDT"):
        log.record(IntentEnvelope(
            symbol=sym, side="buy", size_pct=0.1, thesis="test thesis", confidence=0.5,
        ))
    btc = log.get_records(symbol="BTCUSDT")
    assert len(btc) == 2
    eth = log.get_records(symbol="ETHUSDT")
    assert len(eth) == 1