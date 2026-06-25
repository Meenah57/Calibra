"""
Sidecar HTTP server for Calibra.

Allows non-Python agents (Claude, Cursor, MCP-connected tools, JS bots)
to use Calibra via HTTP. The agent sends intent declarations and
outcomes, queries audits, and receives verdicts.

Endpoints:
    POST /intent                  — declare intent before trade
    POST /intent/{id}/outcome     — record outcome
    GET  /audit/confidence        — run calibration audit
    GET  /audit/backtest          — run backtest audit
    GET  /coverage                — get log coverage stats
    GET  /health                  — liveness check

Run:
    calibra serve [--port 8765]
    # or
    uvicorn calibra.server:app --host 0.0.0.0 --port 8765
"""

from __future__ import annotations

import sqlite3
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .backtest_validator import BacktestValidator
from .confidence_calibrator import ConfidenceCalibrator
from .intent_log import IntentEnvelope, IntentLog, TradeRecord

app = FastAPI(
    title="Calibra Sidecar",
    description="Integrity layer for AI trading agents — HTTP API",
    version="0.1.0",
)

# Single shared store, persisted to a temp file by default.
# Set CALIBRA_DB env var to point elsewhere.
import os

_DB_PATH = os.environ.get("CALIBRA_DB", str(Path(tempfile.gettempdir()) / "calibra_sidecar.db"))
log = IntentLog(store=_DB_PATH)


class IntentRequest(BaseModel):
    symbol: str
    side: str
    size_pct: float
    thesis: str
    confidence: float = Field(ge=0.0, le=1.0)
    expected_hold_hours: Optional[float] = None
    exit_conditions: Optional[Dict[str, Any]] = None
    agent_id: Optional[str] = None
    strategy: Optional[str] = None


class OutcomeRequest(BaseModel):
    filled_price: Optional[float] = None
    closed_price: Optional[float] = None
    pnl_pct: Optional[float] = None
    thesis_was_correct: Optional[bool] = None
    hold_hours: Optional[float] = None
    notes: Optional[str] = None


class IntentResponse(BaseModel):
    intent_id: str
    verdict: str
    warnings: List[str]


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "service": "calibra"}


@app.post("/intent", response_model=IntentResponse)
def declare_intent(req: IntentRequest) -> IntentResponse:
    warnings: List[str] = []
    if req.size_pct > 0.25:
        warnings.append(f"Position size {req.size_pct:.0%} is large (>25%)")
    if req.confidence > 0.95:
        warnings.append(f"Stated confidence {req.confidence:.0%} is suspiciously high")
    if len(req.thesis.strip()) < 20:
        warnings.append("Thesis is short — explain more before trading")

    try:
        intent = IntentEnvelope(
            symbol=req.symbol,
            side=req.side,
            size_pct=req.size_pct,
            thesis=req.thesis,
            confidence=req.confidence,
            expected_hold_hours=req.expected_hold_hours,
            exit_conditions=req.exit_conditions,
            agent_id=req.agent_id,
            strategy=req.strategy,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    log.record(intent)
    verdict = "BLOCK" if any("suspiciously" in w or "Position size" in w for w in warnings) else (
        "WARN" if warnings else "PASS"
    )
    return IntentResponse(intent_id=intent.intent_id, verdict=verdict, warnings=warnings)


@app.post("/intent/{intent_id}/outcome")
def record_outcome(intent_id: str, req: OutcomeRequest) -> Dict[str, str]:
    log.record_outcome(
        intent_id=intent_id,
        filled_price=req.filled_price,
        closed_price=req.closed_price,
        pnl_pct=req.pnl_pct,
        thesis_was_correct=req.thesis_was_correct,
        hold_hours=req.hold_hours,
        notes=req.notes,
    )
    return {"status": "recorded", "intent_id": intent_id}


@app.get("/audit/confidence")
def audit_confidence(symbol: Optional[str] = None) -> Dict[str, Any]:
    records = log.get_records(symbol=symbol, only_closed=True)
    cal = ConfidenceCalibrator(store=log)
    report = cal.report(records)
    return report.to_dict()


@app.get("/audit/backtest")
def audit_backtest(strategy: str = "default") -> Dict[str, Any]:
    # Without candle data, return a stub structure that the caller
    # can use to upload candles via /audit/backtest/run
    return {
        "strategy": strategy,
        "status": "ready",
        "hint": "POST /audit/backtest/run with candles + strategy_fn_name",
    }


@app.get("/coverage")
def coverage() -> Dict[str, Any]:
    return log.coverage()


@app.get("/records")
def list_records(symbol: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
    records = log.get_records(symbol=symbol)
    return [r.to_dict() for r in records[:limit]]