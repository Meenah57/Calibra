"""
CLI for Calibra.

Usage:
    calibra audit <trades.csv>            # full audit on CSV
    calibra init                          # initialize new calibra.db
    calibra demo                          # run the deterministic demo
    calibra serve [--port 8765]           # start sidecar HTTP API
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from . import __version__
from .backtest_validator import BacktestValidator
from .confidence_calibrator import ConfidenceCalibrator
from .intent_log import IntentEnvelope, IntentLog, TradeRecord


def _load_trades_csv(path: Path) -> List[TradeRecord]:
    """Load trades from a CSV with these columns (header required):

    symbol, side, size_pct, thesis, confidence, expected_hold_hours,
    filled_price, closed_price, pnl_pct, thesis_was_correct, hold_hours, notes
    """
    records: List[TradeRecord] = []
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                confidence = float(row.get("confidence", 0.5) or 0.5)
                intent = IntentEnvelope(
                    symbol=row["symbol"],
                    side=row["side"],
                    size_pct=float(row.get("size_pct", 0.0) or 0.0),
                    thesis=row.get("thesis", "imported"),
                    confidence=confidence,
                    expected_hold_hours=_opt_float(row.get("expected_hold_hours")),
                    timestamp=float(row.get("timestamp", 0) or 0),
                )
                pnl = _opt_float(row.get("pnl_pct"))
                twc_str = row.get("thesis_was_correct", "").strip().lower()
                if twc_str in ("1", "true", "yes", "win", "w"):
                    twc = True
                elif twc_str in ("0", "false", "no", "loss", "l"):
                    twc = False
                else:
                    twc = (pnl is not None and pnl > 0)
                record = TradeRecord(
                    intent=intent,
                    filled_price=_opt_float(row.get("filled_price")),
                    closed_price=_opt_float(row.get("closed_price")),
                    pnl_pct=pnl,
                    thesis_was_correct=twc,
                    hold_hours=_opt_float(row.get("hold_hours")),
                    closed_at=float(row.get("closed_at", 0) or 0) or None,
                    notes=row.get("notes"),
                )
                records.append(record)
            except Exception as e:
                print(f"  ! skipping malformed row: {e}", file=sys.stderr)
    return records


def _opt_float(s):
    if s is None or s == "":
        return None
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def cmd_audit(args: argparse.Namespace) -> int:
    path = Path(args.path)
    if not path.exists():
        print(f"File not found: {path}", file=sys.stderr)
        return 1
    records = _load_trades_csv(path)
    closed = [r for r in records if r.is_closed or r.thesis_was_correct is not None]
    if not closed:
        print("No closed trades found in input.", file=sys.stderr)
        return 1
    cal = ConfidenceCalibrator()
    report = cal.report(closed)
    print(report)
    if args.json:
        print()
        print(json.dumps(report.to_dict(), indent=2))
    return 0


def cmd_init(args: argparse.Namespace) -> int:
    db = Path(args.db)
    log = IntentLog(store=db)
    log.close()
    print(f"Initialized Calibra store at {db}")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    """Run the deterministic demo using bundled sample data."""
    here = Path(__file__).parent.parent
    sample = here / "evidence" / "sample_input.csv"
    if not sample.exists():
        print(f"Sample data not found: {sample}", file=sys.stderr)
        return 1
    print(f"Running demo on {sample}…")
    print()
    return cmd_audit(argparse.Namespace(path=sample, json=True))


def cmd_serve(args: argparse.Namespace) -> int:
    """Start the sidecar HTTP server (requires fastapi + uvicorn)."""
    try:
        import uvicorn
        from .server import app  # noqa: F401
    except ImportError:
        print(
            "Server dependencies not installed.\n"
            "Install with: pip install 'calibra[server]'",
            file=sys.stderr,
        )
        return 1
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="calibra",
        description="Calibra — integrity layer for AI trading agents",
    )
    p.add_argument("--version", action="version", version=f"calibra {__version__}")
    sub = p.add_subparsers(dest="command")

    pa = sub.add_parser("audit", help="Audit a trades CSV")
    pa.add_argument("path", help="Path to trades CSV")
    pa.add_argument("--json", action="store_true", help="Also print JSON output")
    pa.set_defaults(func=cmd_audit)

    pi = sub.add_parser("init", help="Initialize a Calibra store")
    pi.add_argument("--db", default="calibra.db", help="Path to SQLite store")
    pi.set_defaults(func=cmd_init)

    pd = sub.add_parser("demo", help="Run the deterministic demo")
    pd.set_defaults(func=cmd_demo)

    ps = sub.add_parser("serve", help="Start the sidecar HTTP API")
    ps.add_argument("--host", default="127.0.0.1", help="Bind host")
    ps.add_argument("--port", type=int, default=8765, help="Bind port")
    ps.set_defaults(func=cmd_serve)

    return p


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 1
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())