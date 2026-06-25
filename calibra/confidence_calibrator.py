"""
ConfidenceCalibrator — Does your agent's stated confidence match reality?

A trading agent that says "I'm 80% confident" on every trade is not
calibrated. The CalibrationCalibrator answers: when the agent says X%,
how often is it actually right?

Outputs:
- Brier score (lower is better; 0 = perfect, 1 = worst)
- Per-bucket reliability (the calibration curve)
- A plain-English verdict ("poor", "fair", "good", "well-calibrated")
- Suggested recalibration

Stats:
- For binary outcomes (win/loss), we use the standard Brier score
- Reliability is grouped into 10 buckets by stated confidence
- Statistical significance via binomial test for sample size
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

from .intent_log import IntentLog, TradeRecord


@dataclass
class ReliabilityBucket:
    """One bucket of the calibration curve."""

    confidence_low: float
    confidence_high: float
    n_trades: int
    avg_stated_confidence: float
    actual_win_rate: float
    calibration_error: float  # |avg_stated - actual_win_rate|


@dataclass
class CalibrationReport:
    """The result of a calibration audit."""

    n_trades: int
    n_wins: int
    n_losses: int
    brier_score: float
    mean_stated_confidence: float
    actual_win_rate: float
    overall_calibration_error: float
    buckets: List[ReliabilityBucket]
    verdict: str  # "well-calibrated" | "good" | "fair" | "poor"
    recommendation: str
    statistically_significant: bool
    p_value: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_trades": self.n_trades,
            "n_wins": self.n_wins,
            "n_losses": self.n_losses,
            "brier_score": round(self.brier_score, 4),
            "mean_stated_confidence": round(self.mean_stated_confidence, 4),
            "actual_win_rate": round(self.actual_win_rate, 4),
            "overall_calibration_error": round(self.overall_calibration_error, 4),
            "buckets": [
                {
                    "confidence_range": [b.confidence_low, b.confidence_high],
                    "n_trades": b.n_trades,
                    "avg_stated_confidence": round(b.avg_stated_confidence, 4),
                    "actual_win_rate": round(b.actual_win_rate, 4),
                    "calibration_error": round(b.calibration_error, 4),
                }
                for b in self.buckets
            ],
            "verdict": self.verdict,
            "recommendation": self.recommendation,
            "statistically_significant": self.statistically_significant,
            "p_value": None if self.p_value is None else round(self.p_value, 6),
        }

    def print(self) -> str:
        """Return a human-readable audit report."""
        lines = []
        lines.append("=" * 60)
        lines.append("CALIBRATION AUDIT")
        lines.append("=" * 60)
        lines.append(f"Trades analyzed:     {self.n_trades}")
        lines.append(f"Wins / Losses:       {self.n_wins} / {self.n_losses}")
        lines.append(f"Actual win rate:     {self.actual_win_rate:.1%}")
        lines.append(f"Mean stated conf:    {self.mean_stated_confidence:.1%}")
        lines.append(f"Calibration error:   {self.overall_calibration_error:.1%}")
        lines.append(f"Brier score:         {self.brier_score:.4f}")
        lines.append(f"Verdict:             {self.verdict.upper()}")
        lines.append(
            f"Stat. significant:   {'yes' if self.statistically_significant else 'no (need more trades)'}"
        )
        if self.p_value is not None:
            lines.append(f"  p-value:           {self.p_value:.4f}")
        lines.append("")
        lines.append("Calibration curve (by stated confidence bucket):")
        lines.append(f"  {'Range':<14}{'N':>6}{'Stated':>10}{'Actual':>10}{'Error':>10}")
        for b in self.buckets:
            if b.n_trades == 0:
                continue
            lines.append(
                f"  {b.confidence_low:.0%}-{b.confidence_high:.0%}    "
                f"{b.n_trades:>6}{b.avg_stated_confidence:>9.1%}"
                f"{b.actual_win_rate:>9.1%}{b.calibration_error:>9.1%}"
            )
        lines.append("")
        lines.append(f"Recommendation: {self.recommendation}")
        lines.append("=" * 60)
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.print()


class ConfidenceCalibrator:
    """Audit an agent's stated confidence against realized outcomes."""

    # 10 equal-width buckets across [0, 1]
    N_BUCKETS = 10

    def __init__(self, store: Union[str, sqlite3.Connection, IntentLog, None] = None):
        if isinstance(store, IntentLog):
            self._store = store.store
        elif isinstance(store, sqlite3.Connection):
            self._store = store
        elif store is None or store == ":memory:":
            self._store = sqlite3.connect(":memory:")
            self._store.row_factory = sqlite3.Row
        else:
            # Path
            self._store = sqlite3.connect(str(store))
            self._store.row_factory = sqlite3.Row

    @staticmethod
    def _brier_score(outcomes: List[int], confidences: List[float]) -> float:
        if not outcomes:
            return 0.0
        return sum((c - o) ** 2 for o, c in zip(outcomes, confidences)) / len(outcomes)

    @staticmethod
    def _binomial_pvalue(n: int, k: int, p: float = 0.5) -> float:
        """Two-sided binomial test p-value, no scipy needed.

        Uses a normal approximation — fine for n >= 20.
        """
        if n < 10:
            return None  # too small to be meaningful
        mean = n * p
        std = math.sqrt(n * p * (1 - p))
        if std == 0:
            return 1.0
        z = (k - mean) / std
        # Two-tailed
        return 2 * (1 - _normal_cdf(abs(z)))

    @staticmethod
    def _regime_pvalue(n: int, k: int, p: float) -> Optional[float]:
        """Same binomial test but caller controls the null hypothesis p."""
        return ConfidenceCalibrator._binomial_pvalue(n, k, p)

    def fit(self, records: List[TradeRecord]) -> None:
        """Load closed trade records. Stash in memory for fast scoring."""
        self._records = [r for r in records if r.is_closed and r.realized_outcome is not None]
        return None

    def report_by_regime(
        self,
        records: List[TradeRecord],
        regime_for_timestamp: callable,
    ) -> Dict[str, CalibrationReport]:
        """Compute a separate CalibrationReport per market regime.

        Args:
            records: trade records to audit
            regime_for_timestamp: callable(ts: float) -> str (regime name)

        Returns: dict mapping regime name → CalibrationReport
        """
        by_regime: Dict[str, List[TradeRecord]] = {}
        for r in records:
            if not r.is_closed or r.realized_outcome is None:
                continue
            regime = regime_for_timestamp(r.intent.timestamp)
            by_regime.setdefault(regime, []).append(r)
        out: Dict[str, CalibrationReport] = {}
        for regime, rs in by_regime.items():
            out[regime] = self.report(rs)
        return out

    def report(self, records: Optional[List[TradeRecord]] = None) -> CalibrationReport:
        """Compute the full calibration report."""
        if records is not None:
            self.fit(records)
        records = getattr(self, "_records", [])
        records = [r for r in records if r.is_closed and r.realized_outcome is not None]

        if not records:
            return CalibrationReport(
                n_trades=0,
                n_wins=0,
                n_losses=0,
                brier_score=0.0,
                mean_stated_confidence=0.0,
                actual_win_rate=0.0,
                overall_calibration_error=0.0,
                buckets=[],
                verdict="no-data",
                recommendation="No closed trades with outcomes yet. Run the agent for a while.",
                statistically_significant=False,
                p_value=None,
            )

        outcomes = [r.realized_outcome for r in records]
        confidences = [r.intent.confidence for r in records]
        n = len(records)
        n_wins = sum(outcomes)

        brier = self._brier_score(outcomes, confidences)
        mean_stated = sum(confidences) / n
        actual_wr = n_wins / n
        overall_error = abs(mean_stated - actual_wr)

        # Build buckets
        buckets: List[ReliabilityBucket] = []
        for i in range(self.N_BUCKETS):
            low = i / self.N_BUCKETS
            high = (i + 1) / self.N_BUCKETS
            in_bucket = [
                (o, c)
                for o, c in zip(outcomes, confidences)
                if low <= c < high or (i == self.N_BUCKETS - 1 and c == 1.0)
            ]
            if in_bucket:
                bucket_outcomes = [o for o, _ in in_bucket]
                bucket_confs = [c for _, c in in_bucket]
                avg_conf = sum(bucket_confs) / len(bucket_confs)
                actual = sum(bucket_outcomes) / len(bucket_outcomes)
                buckets.append(
                    ReliabilityBucket(
                        confidence_low=low,
                        confidence_high=high,
                        n_trades=len(in_bucket),
                        avg_stated_confidence=avg_conf,
                        actual_win_rate=actual,
                        calibration_error=abs(avg_conf - actual),
                    )
                )
            else:
                buckets.append(
                    ReliabilityBucket(
                        confidence_low=low,
                        confidence_high=high,
                        n_trades=0,
                        avg_stated_confidence=0.0,
                        actual_win_rate=0.0,
                        calibration_error=0.0,
                    )
                )

        # Verdict
        if overall_error < 0.05 and brier < 0.20:
            verdict = "well-calibrated"
        elif overall_error < 0.10 and brier < 0.25:
            verdict = "good"
        elif overall_error < 0.20:
            verdict = "fair"
        else:
            verdict = "poor"

        # Recommendation
        if verdict == "well-calibrated":
            rec = "Agent's confidence is honest. Trust it."
        elif verdict == "good":
            rec = "Slight miscalibration. Use stated confidence with a small discount."
        elif verdict == "fair":
            rec = (
                "Agent's confidence is meaningfully off. "
                "Rescale stated confidence by "
                f"{actual_wr / mean_stated:.2f}x before sizing positions."
            )
        else:
            if mean_stated > actual_wr:
                rec = (
                    f"Agent is overconfident — claims {mean_stated:.0%}, "
                    f"hits {actual_wr:.0%}. Halve stated confidence before using it."
                )
            else:
                rec = (
                    f"Agent is underconfident — claims {mean_stated:.0%}, "
                    f"hits {actual_wr:.0%}. You may be leaving edge on the table."
                )

        # Statistical significance: is the gap real, or noise from few trades?
        pval = self._binomial_pvalue(n, n_wins, p=mean_stated)
        significant = pval is not None and pval < 0.05

        return CalibrationReport(
            n_trades=n,
            n_wins=n_wins,
            n_losses=n - n_wins,
            brier_score=brier,
            mean_stated_confidence=mean_stated,
            actual_win_rate=actual_wr,
            overall_calibration_error=overall_error,
            buckets=buckets,
            verdict=verdict,
            recommendation=rec,
            statistically_significant=significant,
            p_value=pval,
        )


def _normal_cdf(x: float) -> float:
    """Cumulative distribution function for the standard normal."""
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))