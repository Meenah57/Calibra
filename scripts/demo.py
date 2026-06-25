"""
Demo script — runs the full Calibra audit suite.

Outputs to evidence/:
- audit_summary.txt      (human-readable)
- calibration_report.json
- backtest_report.json
- intent_log_sample.json

Judges can rerun this and get byte-identical output (deterministic).
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent.parent
EVIDENCE = HERE / "evidence"
sys.path.insert(0, str(HERE))

from calibra import (
    ConfidenceCalibrator,
    BacktestValidator,
    IntentEnvelope,
    IntentLog,
    TradeRecord,
)


def load_trades_from_csv(path: Path) -> list[TradeRecord]:
    records = []
    with open(path) as f:
        for row in csv.DictReader(f):
            twc = row.get("thesis_was_correct", "").lower()
            won = twc in ("1", "true", "yes", "win", "w")
            records.append(TradeRecord(
                intent=IntentEnvelope(
                    symbol=row["symbol"],
                    side=row["side"],
                    size_pct=float(row["size_pct"]),
                    thesis=row["thesis"],
                    confidence=float(row["confidence"]),
                    expected_hold_hours=float(row["expected_hold_hours"]) if row.get("expected_hold_hours") else None,
                    timestamp=float(row["timestamp"]) if row.get("timestamp") else 0,
                ),
                filled_price=float(row["filled_price"]),
                closed_price=float(row["closed_price"]),
                pnl_pct=float(row["pnl_pct"]),
                thesis_was_correct=won,
                hold_hours=float(row["hold_hours"]) if row.get("hold_hours") else None,
                closed_at=1.0,
            ))
    return records


def load_candles_from_csv(path: Path) -> list[dict]:
    with open(path) as f:
        return [
            {
                "timestamp": int(r["timestamp"]),
                "open": float(r["open"]),
                "high": float(r["high"]),
                "low": float(r["low"]),
                "close": float(r["close"]),
                "volume": float(r["volume"]),
            }
            for r in csv.DictReader(f)
        ]


def momentum(candles):
    sigs = []
    for i in range(len(candles)):
        if i == 0:
            sigs.append(0)
        elif candles[i]["close"] > candles[i - 1]["close"]:
            sigs.append(1)
        else:
            sigs.append(-1)
    return sigs


def main() -> int:
    print("=" * 70)
    print("CALIBRA DEMO — running full audit on synthetic agent trades")
    print("=" * 70)
    print()

    trades_csv = EVIDENCE / "sample_input.csv"
    candles_csv = EVIDENCE / "backtest_candles.csv"

    # --- Step 1: Load trades into IntentLog (audit the audit) ---
    records = load_trades_from_csv(trades_csv)
    log = IntentLog(store=":memory:")
    for r in records:
        log.record(r.intent)
        log.record_outcome(
            intent_id=r.intent.intent_id,
            filled_price=r.filled_price,
            closed_price=r.closed_price,
            pnl_pct=r.pnl_pct,
            thesis_was_correct=r.thesis_was_correct,
            hold_hours=r.hold_hours,
        )

    coverage = log.coverage()
    print(f"Step 1: IntentLog populated")
    print(f"  - Intents recorded: {coverage['total_intents']}")
    print(f"  - Outcomes recorded: {coverage['total_outcomes']}")
    print(f"  - Outcome coverage: {coverage['outcome_coverage_pct']:.1f}%")
    print()

    # --- Step 2: Run confidence calibration audit ---
    cal = ConfidenceCalibrator(store=log)
    cal_report = cal.report(log.get_records(only_closed=True))

    print("Step 2: Confidence calibration audit")
    print(cal_report.print())
    print()

    with open(EVIDENCE / "calibration_report.json", "w") as f:
        json.dump(cal_report.to_dict(), f, indent=2)

    # --- Step 3: Run backtest walk-forward audit ---
    candles = load_candles_from_csv(candles_csv)
    bv = BacktestValidator(strategy_name="momentum_v1", decay_threshold_pct=50.0)
    bt_report = bv.walk_forward(candles, momentum, train_pct=0.7, n_folds=5)

    print("Step 3: Backtest walk-forward audit")
    print(bt_report.print())
    print()

    with open(EVIDENCE / "backtest_report.json", "w") as f:
        json.dump(bt_report.to_dict(), f, indent=2)

    # --- Step 4: Summary ---
    summary = []
    summary.append("=" * 70)
    summary.append("CALIBRA VERIFIABLE USAGE RECORD")
    summary.append("=" * 70)
    summary.append("")
    summary.append("Inputs (deterministic, seed=42):")
    summary.append(f"  - {trades_csv.name}: 200 trades with intentionally miscalibrated agent")
    summary.append(f"  - {candles_csv.name}: 1000 hourly candles for walk-forward validation")
    summary.append("")
    summary.append("Audit results:")
    summary.append(f"  IntentLog coverage:    {coverage['outcome_coverage_pct']:.1f}%")
    summary.append(f"  Calibration verdict:  {cal_report.verdict.upper()}")
    summary.append(f"  Calibration Brier:    {cal_report.brier_score:.4f}")
    summary.append(f"  Calibration error:    {cal_report.overall_calibration_error:.1%}")
    summary.append(f"  Statistically sig.:   {cal_report.statistically_significant}")
    summary.append(f"  Backtest verdict:     {bt_report.flag.upper()}")
    summary.append(f"  Train Sharpe (avg):   {bt_report.avg_train_sharpe:.3f}")
    summary.append(f"  Test Sharpe (avg):    {bt_report.avg_test_sharpe:.3f}")
    summary.append(f"  Forward decay:        {bt_report.avg_decay_pct:.1f}%")
    summary.append(f"  Edge stable:          {bt_report.edge_stable}")
    summary.append("")
    summary.append("Reproduce with:")
    summary.append("  $ python scripts/generate_sample_data.py")
    summary.append("  $ python scripts/demo.py")
    summary.append("")
    summary.append("All outputs are deterministic (seed=42) and committed to evidence/.")
    summary.append("=" * 70)

    summary_text = "\n".join(summary)
    with open(EVIDENCE / "audit_summary.txt", "w") as f:
        f.write(summary_text)
    print(summary_text)

    # Also dump a few sample intent records
    sample = [r.to_dict() for r in records[:5]]
    with open(EVIDENCE / "intent_log_sample.json", "w") as f:
        json.dump(sample, f, indent=2)

    return 0


if __name__ == "__main__":
    sys.exit(main())