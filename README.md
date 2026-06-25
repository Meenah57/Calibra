# Calibra

> **Integrity layer for AI trading agents.**
> Built for [Bitget AI Base Camp Hackathon S1](https://bitget-ai.gitbook.io/hackathon) · Track 2 · Trading Infra.

AI trading agents lie to themselves.

- They claim **80% confidence** on every trade. Actual hit rate: **57%**.
- Their backtests say **Sharpe 2.8**. Live they deliver **0.4**.
- They can't explain their own trades three weeks later.

**Calibra** audits three primitives of an agent's self-knowledge:

1. **IntentLog** — agents must declare thesis + confidence + exit conditions BEFORE every trade. Auditable. Reviewable.
2. **ConfidenceCalibrator** — tracks stated confidence vs actual outcomes. Outputs a calibration curve, Brier score, and recalibration verdict.
3. **BacktestValidator** — walks backtests forward in time, reports decay per fold, flags overfit strategies before they bleed money.

---

## Quickstart

### Install

```bash
pip install git+https://github.com/Meenah57/Calibra.git
```

### Use in 30 seconds

```python
from calibra import IntentLog, IntentEnvelope

log = IntentLog()  # SQLite-backed, survives restarts
intent = IntentEnvelope(
    symbol="BTCUSDT",
    side="buy",
    size_pct=0.10,
    thesis="RSI oversold + funding negative",
    confidence=0.75,
    expected_hold_hours=24,
    exit_conditions={"take_profit_pct": 4.0, "stop_loss_pct": 1.5},
)
log.record(intent)
```

### Run the audit

```bash
$ calibra audit evidence/sample_input.csv
```

Or programmatically:

```python
from calibra import ConfidenceCalibrator

cal = ConfidenceCalibrator(store=log)
report = cal.report(log.get_records(only_closed=True))
print(report)
# → Brier: 0.2792
# → Verdict: FAIR
# → Recommendation: Rescale stated confidence by 0.80x
```

---

## Why Calibra

The three failure modes every AI trading agent on Bitget has:

| Failure | What it looks like | What Calibra does |
|---------|-------------------|-------------------|
| **Overconfidence** | "I'm 80% sure" on every trade, actual hit rate 57% | Tracks stated vs actual, returns Brier score + recalibration factor |
| **Self-deception** | Backtest Sharpe 2.8, live Sharpe 0.4 | Walk-forward decay detection, statistical significance, "overfit" flag |
| **Amnesia** | Three weeks later, can't explain why it took a trade | Mandatory `IntentEnvelope` before every trade — thesis, confidence, exit conditions, persisted |

No dashboard. No benchmark. **A cognitive prosthetic for trading agents.**

---

## Installation paths

### Path 1 — Python library (most agents)

```bash
pip install git+https://github.com/Meenah57/Calibra.git
```

Then `from calibra import ...` anywhere.

### Path 2 — Sidecar HTTP server (non-Python agents)

```bash
pip install 'calibra[server]'  # installs fastapi + uvicorn
calibra serve --port 8765
```

Any agent anywhere can now POST/GET:

```bash
# Declare intent before trade
curl -X POST http://localhost:8765/intent \
  -H "Content-Type: application/json" \
  -d '{"symbol":"BTCUSDT","side":"buy","size_pct":0.1,"thesis":"…","confidence":0.75}'
# → {"intent_id":"abc123","verdict":"PASS","warnings":[]}

# Audit anytime
curl http://localhost:8765/audit/confidence
```

### Path 3 — Bitget account integration (one-call audit)

```python
from calibra.integrations.bitget import BitgetCalibra

bc = BitgetCalibra(
    api_key="...",
    secret="...",
    passphrase="...",
)
audit = bc.audit(symbol="BTCUSDT", days=30)
print(audit)
# → All your recent fills, scored for calibration
```

Requires a Bitget API key with **read** permission only. No trade permission needed.

---

## Modules

### `calibra.IntentLog`

Persistent store of `(intent, outcome)` pairs. SQLite-backed. Survives process restarts.

```python
from calibra import IntentLog, IntentEnvelope

log = IntentLog(store="./my_agent_trades.db")
intent = IntentEnvelope(...)
log.record(intent)
log.record_outcome(intent_id=intent.intent_id, pnl_pct=1.79, thesis_was_correct=True)
```

**Why it's mandatory:** agents that can't explain their trades can't debug themselves. IntentLog makes explanation a precondition for execution.

### `calibra.ConfidenceCalibrator`

Does the agent's stated confidence match reality?

```python
from calibra import ConfidenceCalibrator

cal = ConfidenceCalibrator(store=log)
report = cal.report(log.get_records(only_closed=True))
```

Outputs:
- **Brier score** (lower = better, 0 = perfect)
- **Calibration curve** (10 buckets, stated vs actual)
- **Verdict** (`well-calibrated` / `good` / `fair` / `poor`)
- **Recommendation** (e.g., "rescale stated confidence by 0.80x")
- **Statistical significance** (p-value from binomial test)

### `calibra.BacktestValidator`

Walk-forward validation. Does the backtest mean anything?

```python
from calibra import BacktestValidator

v = BacktestValidator(strategy_name="momentum_v1")
report = v.walk_forward(candles, strategy_fn, train_pct=0.7, n_folds=5)
```

Outputs:
- Per-fold train vs test Sharpe
- **Forward decay percentage**
- **Flag**: `stable` / `moderate-decay` / `high-decay` / `overfit` / `no-edge`
- Recommendation: deploy / reduce size / paper-trade / re-engineer

### `calibra.bitget_adapter.BitgetPublicClient`

Read-only client for Bitget's public REST API. No auth needed for candles, funding rates, tickers.

```python
from calibra.bitget_adapter import BitgetPublicClient, quick_regime_snapshot

client = BitgetPublicClient()
candles = client.get_candles("BTCUSDT", granularity="1H", limit=200)
regime = quick_regime_snapshot(client, "BTCUSDT")
# → {"regime": "trending-up", "volatility_annualized": 0.42, "trend_7d_pct": 5.7}
```

---

## CLI

```bash
$ calibra audit <trades.csv>            # full calibration audit on CSV
$ calibra init [--db calibra.db]        # initialize new SQLite store
$ calibra demo                          # run deterministic demo
$ calibra serve [--port 8765]           # start sidecar HTTP API
```

CSV format (header required):

```csv
symbol,side,size_pct,thesis,confidence,expected_hold_hours,filled_price,closed_price,pnl_pct,thesis_was_correct,hold_hours
BTCUSDT,buy,0.1,RSI oversold,0.75,24,67000,68500,2.24,true,18
```

---

## Verifiable usage record

Track 2 requires "verifiable usage records." `evidence/` contains everything a judge needs:

| File | What it is |
|------|-----------|
| `sample_input.csv` | 200 trades with intentionally miscalibrated agent (seed=42) |
| `backtest_candles.csv` | 1000 hourly candles for walk-forward validation |
| `calibration_report.json` | Output of ConfidenceCalibrator |
| `backtest_report.json` | Output of BacktestValidator |
| `audit_summary.txt` | Human-readable summary |
| `intent_log_sample.json` | First 5 intent records (sample of structure) |

All outputs are **deterministic**. Judges can rerun:

```bash
$ python scripts/generate_sample_data.py
$ python scripts/demo.py
```

And get byte-identical results.

---

## Demo (hosted page)

`demo/index.html` is a static, zero-build landing page that shows the live audit output. Open it locally or deploy to GitHub Pages.

---

## Tests

```bash
$ pytest
```

19 tests covering IntentLog persistence, calibration edge cases, walk-forward validation, and Bitget adapter mocks.

---

## Architecture

```
calibra/
├── intent_log.py            # SQLite-backed intent + outcome store
├── confidence_calibrator.py # Brier, calibration curve, verdict
├── backtest_validator.py    # Walk-forward decay detection
├── bitget_adapter.py        # Public REST client
├── integrations/
│   └── bitget.py            # One-call Bitget account audit
├── server.py                # FastAPI sidecar (optional)
└── cli.py                   # `calibra audit` command
```

**Zero required runtime deps.** Only `requests` (for Bitget). `fastapi`/`uvicorn` only for the optional sidecar.

---

## Design principles

1. **Zero required runtime deps.** SQLite, math, csv — all stdlib. Anyone can install and run.
2. **Deterministic by default.** Same seed = same output. Judges can rerun everything.
3. **No magic.** Every verdict is explainable. Every recommendation is grounded in a number.
4. **Honest when unsure.** Statistical significance is reported separately from the verdict.
5. **Real exchange integration.** Talks to Bitget's real public REST API. No mocks in production code paths.

---

## Built for Bitget AI Base Camp Hackathon

- **Track**: 2 — Trading Infra
- **Submission**: [https://forms.gle/CEGB6fRtuobD3bCj8](https://forms.gle/CEGB6fRtuobD3bCj8)
- **Author**: [@Meenah57](https://github.com/Meenah57)

---

## License

MIT