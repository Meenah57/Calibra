# Calibra

> Integrity layer for AI trading agents.

AI trading agents lie to themselves.

- They claim **80% confidence** on every trade. Actual hit rate: **57%**.
- Their backtests say **Sharpe 2.8**. Live they deliver **0.4**.
- They can't explain their own trades three weeks later.

Calibra audits three primitives of an agent's self-knowledge — and exposes a sidecar HTTP API so any agent framework can use it.

---

## Install

```bash
pip install git+https://github.com/Meenah57/Calibra.git
```

**Requirements:** Python 3.9+. Zero required runtime dependencies (only `requests` for the Bitget adapter; `fastapi`/`uvicorn` only for the optional sidecar server).

Verify the install:

```bash
$ python -c "import calibra; print(calibra.__version__)"
0.1.0
$ calibra --help
```

---

## 30-second quickstart

```python
from calibra import IntentLog, IntentEnvelope

log = IntentLog()  # SQLite-backed, persists to ./calibra.db by default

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

# After the trade closes:
log.record_outcome(
    intent_id=intent.intent_id,
    filled_price=67200,
    closed_price=68500,
    pnl_pct=1.94,
    thesis_was_correct=True,
    hold_hours=18,
)
```

Run an audit on a CSV of past trades:

```bash
$ calibra audit evidence/sample_input.csv
```

Output (truncated):

```
============================================================
CALIBRATION AUDIT
============================================================
Trades analyzed:     200
Wins / Losses:       115 / 85
Actual win rate:     57.5%
Mean stated conf:    71.5%
Calibration error:   14.0%
Brier score:         0.2792
Verdict:             FAIR
Stat. significant:   yes
Recommendation: Agent's confidence is meaningfully off. Rescale stated confidence by 0.80x
```

---

## Commands

| Command | What it does |
|---------|--------------|
| `calibra audit <trades.csv>` | Run full calibration audit on a CSV of trades |
| `calibra init [--db path.db]` | Initialize a new SQLite store at the given path |
| `calibra demo` | Run the deterministic demo on the bundled sample data |
| `calibra serve [--port 8765]` | Start the sidecar HTTP API (requires `calibra[server]`) |

---

## Modules

### `IntentLog` — mandatory intent envelopes before every trade

```python
from calibra import IntentLog, IntentEnvelope

log = IntentLog(store="./my_agent.db")
intent = IntentEnvelope(
    symbol="BTCUSDT",
    side="buy",
    size_pct=0.10,
    thesis="RSI oversold + funding negative",
    confidence=0.75,
)
log.record(intent)

# After the trade closes:
log.record_outcome(
    intent_id=intent.intent_id,
    pnl_pct=1.79,
    thesis_was_correct=True,
)
```

The intent envelope is **validated on construction** — agents can't trade without declaring a non-trivial thesis, a confidence in [0,1], and a side. SQLite-backed, survives process restarts, queryable by symbol/agent/strategy.

### `ConfidenceCalibrator` — does stated confidence match reality?

```python
from calibra import ConfidenceCalibrator

cal = ConfidenceCalibrator(store=log)
report = cal.report(log.get_records(only_closed=True))
print(report)
```

Outputs:
- **Brier score** (0 = perfect, 1 = worst)
- **Calibration curve** (10 buckets, stated vs actual)
- **Verdict**: `well-calibrated` / `good` / `fair` / `poor`
- **Recommendation**: e.g. "rescale stated confidence by 0.80x"
- **Statistical significance** (p-value from binomial test)
- Optional: **`report_by_regime(...)`** for regime-broken calibration

### `BacktestValidator` — does the backtest mean anything?

```python
from calibra import BacktestValidator

v = BacktestValidator(strategy_name="momentum_v1")
report = v.walk_forward(candles, strategy_fn, train_pct=0.7, n_folds=5)
print(report)
```

Splits candles into N sequential windows. For each window, computes Sharpe on the first 70% (in-sample) and last 30% (out-of-sample). Reports:

- Per-fold train vs test Sharpe, win rate, max drawdown
- **Forward decay percentage**
- **Flag**: `stable` / `moderate-decay` / `high-decay` / `overfit` / `no-edge`
- Statistical significance via binomial test

### `RegimeDetector` — what regime is the market in right now?

```python
from calibra import RegimeDetector, BitgetPublicClient

client = BitgetPublicClient()
candles = client.get_candles("BTCUSDT", granularity="1H", limit=168)
snap = RegimeDetector().detect(candles, granularity_hours=1.0)

print(snap.regime, snap.confidence, snap.volatility_annualized)
# → trending_up 0.78 0.42
```

Regime classes: `trending_up`, `trending_down`, `chop`, `high_vol`, `squeeze`, `neutral`.

Combine with calibration via `regime_breakdown(records, snapshots)` to get per-regime win rates.

### `BitgetPublicClient` — read-only Bitget REST adapter

No API key required for candles, funding rates, tickers.

```python
from calibra import BitgetPublicClient

client = BitgetPublicClient()
candles = client.get_candles("BTCUSDT", granularity="1H", limit=200)
ticker = client.get_ticker("BTCUSDT")
funding = client.get_funding_rate("BTCUSDT")
```

### `BitgetCalibra` — one-call audit of your Bitget account

```python
from calibra.integrations.bitget import BitgetCalibra

bc = BitgetCalibra(api_key="...", secret="...", passphrase="...")
audit = bc.audit(symbol="BTCUSDT", days=30)
print(audit)
```

Requires a Bitget API key with **read** permission only.

### Sidecar HTTP server (for non-Python agents)

```bash
$ pip install 'calibra[server]'
$ calibra serve --port 8765
```

```bash
# Declare intent before a trade
curl -X POST http://localhost:8765/intent \
  -H "Content-Type: application/json" \
  -d '{"symbol":"BTCUSDT","side":"buy","size_pct":0.1,"thesis":"RSI oversold","confidence":0.75}'
# → {"intent_id":"abc123","verdict":"PASS","warnings":[]}

# Run an audit
curl http://localhost:8765/audit/confidence

# Get coverage stats
curl http://localhost:8765/coverage
```

Endpoints: `POST /intent`, `POST /intent/{id}/outcome`, `GET /audit/confidence`, `GET /coverage`, `GET /records`, `GET /health`.

---

## CSV format for `calibra audit`

Header row required. Columns:

```
symbol, side, size_pct, thesis, confidence, expected_hold_hours,
filled_price, closed_price, pnl_pct, thesis_was_correct, hold_hours, timestamp
```

- `thesis_was_correct`: `true` / `false` (or 1 / 0, win / loss, yes / no)
- `confidence`: 0.0 to 1.0
- `size_pct`: 0.0 to 1.0 (fraction of portfolio)
- Optional columns can be empty

See `evidence/sample_input.csv` for a working example (200 trades, deterministic seed=42).

---

## Run the demo

```bash
$ git clone https://github.com/Meenah57/Calibra.git
$ cd Calibra
$ python -m venv .venv && source .venv/bin/activate
$ pip install -e .
$ python scripts/generate_sample_data.py    # writes evidence/*.csv
$ python scripts/demo.py                    # writes evidence/*.json + audit_summary.txt
$ pytest                                    # runs all 29 tests
```

The demo exercises every module on synthetic data. Output is committed to `evidence/` so you can see what the audit reports look like without running anything.

---

## Architecture

```
calibra/
├── intent_log.py              # SQLite-backed (intent, outcome) store
├── confidence_calibrator.py   # Brier, calibration curve, regime breakdown
├── backtest_validator.py      # Walk-forward decay detection
├── regime.py                  # Market regime classifier + per-regime breakdown
├── bitget_adapter.py          # Public REST client
├── integrations/
│   └── bitget.py              # One-call Bitget account audit (private API)
├── server.py                  # FastAPI sidecar
└── cli.py                     # `calibra audit` command

tests/                          # 29 tests, pytest
scripts/
├── generate_sample_data.py    # Deterministic sample data
└── demo.py                     # Full audit run on sample data
evidence/                       # Demo outputs (committed)
demo/index.html                 # Static demo page (open in browser)
```

**Zero required runtime deps** (just `requests` for Bitget). `fastapi`/`uvicorn` only if you install the `[server]` extra. SQLite ships with Python.

---

## Why these primitives

Three failure modes every AI trading agent has:

| Failure | What it looks like | Calibra module |
|---------|-------------------|----------------|
| **Overconfidence** | "80% sure" on every trade, actual 57% | `ConfidenceCalibrator` |
| **Self-deception** | Backtest 2.8, live 0.4 | `BacktestValidator` |
| **Amnesia** | Three weeks later, no idea why it traded | `IntentLog` |
| **Regime blindness** | Same confidence in chop as in trends | `regime_breakdown` |

No dashboard. No benchmark. **A cognitive prosthetic for trading agents.**

---

## Design principles

1. **Zero required runtime deps.** SQLite, math, csv — stdlib. Anyone can install and run.
2. **Deterministic by default.** Same seed = same output.
3. **No magic.** Every verdict is explainable. Every recommendation is grounded in a number.
4. **Honest when unsure.** Statistical significance is reported separately from the verdict.
5. **Real exchange integration.** Talks to Bitget's real public REST API.

---

## License

MIT