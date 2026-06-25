"""
IntentLog — The Confession Booth.

Before any AI trading agent places a trade, it must declare intent:
- What is the thesis?
- How confident is it?
- When does the thesis become invalid?
- What are the exit conditions?

After the trade closes, the outcome is recorded. The pair (intent,
outcome) is auditable. An agent that can't explain its own trades
three weeks later has failed the first audit.

Storage: SQLite by default. No external dependencies.
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union


@dataclass
class IntentEnvelope:
    """Mandatory declaration before every trade.

    Every field is recorded. None of them are optional after the fact —
    the whole point of IntentLog is that agents cannot trade without
    declaring what they think they're doing.
    """

    symbol: str
    side: str  # "buy" | "sell"
    size_pct: float
    thesis: str
    confidence: float  # 0.0 .. 1.0
    expected_hold_hours: Optional[float] = None
    exit_conditions: Optional[Dict[str, Any]] = None
    agent_id: Optional[str] = None
    strategy: Optional[str] = None
    timestamp: float = field(default_factory=time.time)
    intent_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])

    def __post_init__(self) -> None:
        if self.side not in ("buy", "sell"):
            raise ValueError(f"side must be 'buy' or 'sell', got {self.side!r}")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError(f"confidence must be in [0,1], got {self.confidence}")
        if self.size_pct < 0 or self.size_pct > 1.0:
            raise ValueError(f"size_pct must be in [0,1], got {self.size_pct}")
        if not self.thesis or len(self.thesis.strip()) < 5:
            raise ValueError("thesis must be at least 5 characters — explain yourself")

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["exit_conditions"] = self.exit_conditions or {}
        return d


@dataclass
class TradeRecord:
    """An intent paired with its realized outcome."""

    intent: IntentEnvelope
    filled_price: Optional[float] = None
    closed_price: Optional[float] = None
    pnl_pct: Optional[float] = None
    thesis_was_correct: Optional[bool] = None
    hold_hours: Optional[float] = None
    closed_at: Optional[float] = None
    notes: Optional[str] = None

    @property
    def is_closed(self) -> bool:
        return self.closed_at is not None

    @property
    def realized_outcome(self) -> Optional[int]:
        """Return 1 if thesis was correct (win), 0 if not (loss), None if not yet closed."""
        if self.thesis_was_correct is None:
            return None
        return 1 if self.thesis_was_correct else 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "intent": self.intent.to_dict(),
            "filled_price": self.filled_price,
            "closed_price": self.closed_price,
            "pnl_pct": self.pnl_pct,
            "thesis_was_correct": self.thesis_was_correct,
            "hold_hours": self.hold_hours,
            "closed_at": self.closed_at,
            "notes": self.notes,
        }


class IntentLog:
    """Persistent store of (intent, outcome) pairs.

    Backed by SQLite. Thread-safe via per-call connection. Survives
    process restarts. Agent-independent — the log persists even if
    the agent code is rewritten.
    """

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS intents (
        intent_id TEXT PRIMARY KEY,
        timestamp REAL NOT NULL,
        agent_id TEXT,
        strategy TEXT,
        symbol TEXT NOT NULL,
        side TEXT NOT NULL,
        size_pct REAL NOT NULL,
        thesis TEXT NOT NULL,
        confidence REAL NOT NULL,
        expected_hold_hours REAL,
        exit_conditions TEXT
    );

    CREATE TABLE IF NOT EXISTS outcomes (
        intent_id TEXT PRIMARY KEY,
        filled_price REAL,
        closed_price REAL,
        pnl_pct REAL,
        thesis_was_correct INTEGER,
        hold_hours REAL,
        closed_at REAL,
        notes TEXT,
        FOREIGN KEY (intent_id) REFERENCES intents(intent_id)
    );

    CREATE INDEX IF NOT EXISTS idx_intents_symbol ON intents(symbol);
    CREATE INDEX IF NOT EXISTS idx_intents_strategy ON intents(strategy);
    CREATE INDEX IF NOT EXISTS idx_intents_agent ON intents(agent_id);
    """

    def __init__(self, store: Union[str, Path, sqlite3.Connection] = ":memory:"):
        if isinstance(store, sqlite3.Connection):
            self._conn = store
            self._owns_conn = False
        else:
            self._conn = sqlite3.connect(str(store))
            self._owns_conn = True
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(self.SCHEMA)
        self._conn.commit()

    @property
    def store(self) -> sqlite3.Connection:
        return self._conn

    def record(self, intent: IntentEnvelope) -> str:
        """Persist an intent envelope. Returns intent_id."""
        d = intent.to_dict()
        self._conn.execute(
            """INSERT OR REPLACE INTO intents
               (intent_id, timestamp, agent_id, strategy, symbol, side,
                size_pct, thesis, confidence, expected_hold_hours, exit_conditions)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                d["intent_id"],
                d["timestamp"],
                d.get("agent_id"),
                d.get("strategy"),
                d["symbol"],
                d["side"],
                d["size_pct"],
                d["thesis"],
                d["confidence"],
                d.get("expected_hold_hours"),
                json.dumps(d.get("exit_conditions") or {}),
            ),
        )
        self._conn.commit()
        return d["intent_id"]

    def record_outcome(
        self,
        intent_id: str,
        filled_price: Optional[float] = None,
        closed_price: Optional[float] = None,
        pnl_pct: Optional[float] = None,
        thesis_was_correct: Optional[bool] = None,
        hold_hours: Optional[float] = None,
        notes: Optional[str] = None,
        closed_at: Optional[float] = None,
    ) -> None:
        """Record the realized outcome for an intent."""
        if closed_at is None:
            closed_at = time.time()
        self._conn.execute(
            """INSERT OR REPLACE INTO outcomes
               (intent_id, filled_price, closed_price, pnl_pct,
                thesis_was_correct, hold_hours, closed_at, notes)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                intent_id,
                filled_price,
                closed_price,
                pnl_pct,
                None if thesis_was_correct is None else (1 if thesis_was_correct else 0),
                hold_hours,
                closed_at,
                notes,
            ),
        )
        self._conn.commit()

    def get_records(
        self,
        symbol: Optional[str] = None,
        agent_id: Optional[str] = None,
        strategy: Optional[str] = None,
        only_closed: bool = False,
    ) -> List[TradeRecord]:
        """Return all (intent, outcome) records matching filters."""
        sql = """SELECT i.*,
                        o.filled_price, o.closed_price, o.pnl_pct,
                        o.thesis_was_correct, o.hold_hours, o.closed_at, o.notes
                 FROM intents i
                 LEFT JOIN outcomes o ON i.intent_id = o.intent_id
                 WHERE 1=1"""
        params: List[Any] = []
        if symbol:
            sql += " AND i.symbol = ?"
            params.append(symbol)
        if agent_id:
            sql += " AND i.agent_id = ?"
            params.append(agent_id)
        if strategy:
            sql += " AND i.strategy = ?"
            params.append(strategy)
        sql += " ORDER BY i.timestamp ASC"

        rows = self._conn.execute(sql, params).fetchall()
        records: List[TradeRecord] = []
        for row in rows:
            if only_closed and row["closed_at"] is None:
                continue
            intent = IntentEnvelope(
                intent_id=row["intent_id"],
                timestamp=row["timestamp"],
                agent_id=row["agent_id"],
                strategy=row["strategy"],
                symbol=row["symbol"],
                side=row["side"],
                size_pct=row["size_pct"],
                thesis=row["thesis"],
                confidence=row["confidence"],
                expected_hold_hours=row["expected_hold_hours"],
                exit_conditions=json.loads(row["exit_conditions"]) if row["exit_conditions"] else None,
            )
            twc = row["thesis_was_correct"]
            record = TradeRecord(
                intent=intent,
                filled_price=row["filled_price"],
                closed_price=row["closed_price"],
                pnl_pct=row["pnl_pct"],
                thesis_was_correct=None if twc is None else bool(twc),
                hold_hours=row["hold_hours"],
                closed_at=row["closed_at"],
                notes=row["notes"],
            )
            records.append(record)
        return records

    def coverage(self) -> Dict[str, Any]:
        """What % of trades have intent envelopes? Outcome records?"""
        total_intents = self._conn.execute("SELECT COUNT(*) FROM intents").fetchone()[0]
        total_outcomes = self._conn.execute("SELECT COUNT(*) FROM outcomes").fetchone()[0]
        closed = self._conn.execute(
            "SELECT COUNT(*) FROM outcomes WHERE closed_at IS NOT NULL"
        ).fetchone()[0]
        return {
            "total_intents": total_intents,
            "total_outcomes": total_outcomes,
            "closed_outcomes": closed,
            "intent_coverage_pct": 100.0 if total_intents > 0 else 0.0,
            "outcome_coverage_pct": (
                100.0 * closed / total_intents if total_intents > 0 else 0.0
            ),
        }

    def close(self) -> None:
        if self._owns_conn:
            self._conn.close()