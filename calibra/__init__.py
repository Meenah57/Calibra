"""
Calibra — Integrity layer for AI trading agents.

AI trading agents lie to themselves. They claim 80% confidence on every
trade (actual hit rate: 54%). Their backtests say Sharpe 2.8 (live: 0.4).
They can't explain their own trades three weeks later.

Calibra audits three primitives of an agent's self-knowledge:

- IntentLog: forces agents to declare thesis + confidence + exit conditions
  BEFORE every trade. Auditable. Reviewable.

- ConfidenceCalibrator: tracks stated confidence vs actual outcomes.
  Outputs a calibration curve, Brier score, and a reliability verdict.

- BacktestValidator: walks backtests forward in time, reports decay per
  fold, flags overfit strategies before they bleed money.

Quickstart:
    >>> from calibra import IntentLog, IntentEnvelope
    >>> log = IntentLog()
    >>> intent = IntentEnvelope(
    ...     symbol="BTCUSDT",
    ...     side="buy",
    ...     size_pct=0.10,
    ...     thesis="RSI oversold + funding negative",
    ...     confidence=0.75,
    ... )
    >>> log.record(intent)

Run an audit anytime:
    >>> from calibra import ConfidenceCalibrator, BacktestValidator
    >>> cal = ConfidenceCalibrator(store=log.store)
    >>> cal.report().print()
"""

from .intent_log import IntentEnvelope, IntentLog, TradeRecord
from .confidence_calibrator import ConfidenceCalibrator, CalibrationReport
from .backtest_validator import BacktestValidator, BacktestReport, WalkForwardFold
from .regime import RegimeDetector, RegimeSnapshot, regime_breakdown
from .bitget_adapter import BitgetPublicClient, quick_regime_snapshot

__version__ = "0.1.0"

__all__ = [
    "IntentEnvelope",
    "IntentLog",
    "TradeRecord",
    "ConfidenceCalibrator",
    "CalibrationReport",
    "BacktestValidator",
    "BacktestReport",
    "WalkForwardFold",
    "RegimeDetector",
    "RegimeSnapshot",
    "regime_breakdown",
    "BitgetPublicClient",
    "quick_regime_snapshot",
    "__version__",
]