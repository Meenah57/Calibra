"""Tests for ConfidenceCalibrator."""

import math

import pytest

from calibra import ConfidenceCalibrator, IntentEnvelope, IntentLog, TradeRecord


def _mk_record(confidence: float, won: bool):
    intent = IntentEnvelope(
        symbol="BTCUSDT", side="buy", size_pct=0.1,
        thesis="test thesis", confidence=confidence,
    )
    return TradeRecord(
        intent=intent,
        filled_price=100,
        closed_price=110 if won else 90,
        pnl_pct=10.0 if won else -10.0,
        thesis_was_correct=won,
        closed_at=1.0,
    )


def test_perfect_calibration():
    """When stated confidence = actual win rate, verdict should be good."""
    records = []
    # 80% confidence, 80% win rate
    for _ in range(16):
        records.append(_mk_record(0.8, True))
    for _ in range(4):
        records.append(_mk_record(0.8, False))
    cal = ConfidenceCalibrator()
    report = cal.report(records)
    assert report.n_trades == 20
    assert report.brier_score < 0.2
    assert report.verdict in ("well-calibrated", "good")


def test_overconfidence():
    """Agent says 90% but only hits 50% — should flag as overconfident."""
    records = []
    for _ in range(10):
        records.append(_mk_record(0.9, True))
    for _ in range(10):
        records.append(_mk_record(0.9, False))
    cal = ConfidenceCalibrator()
    report = cal.report(records)
    assert report.overall_calibration_error > 0.3
    assert report.verdict == "poor"
    assert "overconfident" in report.recommendation.lower()


def test_no_data():
    cal = ConfidenceCalibrator()
    report = cal.report([])
    assert report.n_trades == 0
    assert report.verdict == "no-data"


def test_buckets():
    records = [_mk_record(c, c > 0.5) for c in [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]]
    cal = ConfidenceCalibrator()
    report = cal.report(records)
    assert len(report.buckets) == 10
    nonempty = [b for b in report.buckets if b.n_trades > 0]
    assert len(nonempty) >= 2


def test_brier_score_perfect():
    """Perfect predictions give Brier score = 0."""
    # All say 1.0, all win → 0
    records = [_mk_record(1.0, True) for _ in range(5)]
    cal = ConfidenceCalibrator()
    report = cal.report(records)
    assert math.isclose(report.brier_score, 0.0, abs_tol=0.01)


def test_brier_score_worst():
    """Worst predictions give Brier score close to 1."""
    # Says 1.0 but always loses
    records = [_mk_record(1.0, False) for _ in range(5)]
    cal = ConfidenceCalibrator()
    report = cal.report(records)
    assert report.brier_score > 0.9