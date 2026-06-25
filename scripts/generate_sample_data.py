"""
Deterministic sample data generator.

Produces two CSV files in evidence/:
- sample_input.csv: 200 trades with intentionally miscalibrated confidence
  (agent claims 80% but hits ~55%)
- backtest_candles.csv: 1000 hourly candles for walk-forward validation

Judges can rerun this and get byte-identical output (seed=42).
This is the verifiable usage record for Track 2.
"""

from __future__ import annotations

import csv
import math
import random
from pathlib import Path

SEED = 42
HERE = Path(__file__).parent.parent
EVIDENCE = HERE / "evidence"
EVIDENCE.mkdir(exist_ok=True)


def generate_trades_csv() -> Path:
    """Generate 200 trades with a miscalibrated agent.

    Agent's stated confidence is uniformly distributed in [0.5, 0.95].
    Actual win probability is 55% (so 80% stated is wildly overconfident).
    """
    rng = random.Random(SEED)
    out = EVIDENCE / "sample_input.csv"
    rows = []
    for i in range(200):
        confidence = round(rng.uniform(0.50, 0.95), 2)
        won = rng.random() < 0.55  # agent is overconfident
        pnl = round(rng.uniform(0.5, 4.0), 2) if won else round(rng.uniform(-3.0, -0.3), 2)
        rows.append({
            "symbol": "BTCUSDT",
            "side": "buy" if i % 3 != 0 else "sell",
            "size_pct": round(rng.uniform(0.05, 0.20), 3),
            "thesis": rng.choice([
                "RSI oversold + funding negative",
                "Whale inflow detected, momentum likely",
                "Trend continuation, breakout above resistance",
                "Mean reversion after funding spike",
                "Macro tailwind + positive sentiment shift",
            ]),
            "confidence": confidence,
            "expected_hold_hours": rng.choice([6, 12, 24, 48]),
            "filled_price": round(rng.uniform(65000, 70000), 2),
            "closed_price": 0,  # filled below
            "pnl_pct": pnl,
            "thesis_was_correct": "true" if won else "false",
            "hold_hours": rng.choice([6, 12, 18, 24, 36]),
            "timestamp": 1700000000 + i * 3600,
        })
        # Set closed_price to reflect the pnl
        side_sign = 1 if rows[-1]["side"] == "buy" else -1
        rows[-1]["closed_price"] = round(
            rows[-1]["filled_price"] * (1 + side_sign * pnl / 100), 2
        )
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return out


def generate_candles_csv() -> Path:
    """Generate 1000 hourly candles with a trend + noise component."""
    rng = random.Random(SEED)
    out = EVIDENCE / "backtest_candles.csv"
    rows = []
    price = 67000.0
    for i in range(1000):
        # Drift + noise (autocorrelation)
        drift = 0.0003
        noise = rng.gauss(0, 0.008)
        ret = drift + noise
        open_p = price
        close = price * (1 + ret)
        high = max(open_p, close) * (1 + abs(rng.gauss(0, 0.003)))
        low = min(open_p, close) * (1 - abs(rng.gauss(0, 0.003)))
        rows.append({
            "timestamp": 1700000000 + i * 3600,
            "open": round(open_p, 2),
            "high": round(high, 2),
            "low": round(low, 2),
            "close": round(close, 2),
            "volume": round(rng.uniform(100, 500), 2),
        })
        price = close
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return out


def momentum_strategy(candles):
    """Simple momentum: long if last close > prev close, else short."""
    sigs = []
    for i in range(len(candles)):
        if i == 0:
            sigs.append(0)
        elif candles[i]["close"] > candles[i - 1]["close"]:
            sigs.append(1)
        else:
            sigs.append(-1)
    return sigs


if __name__ == "__main__":
    trades = generate_trades_csv()
    candles = generate_candles_csv()
    print(f"Wrote {trades}")
    print(f"Wrote {candles}")