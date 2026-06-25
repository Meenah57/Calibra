"""
Regime detector — classifies the current market regime from candles.

Why this lives in Calibra:
Confidence is regime-conditional. An agent that's 80% accurate in a
trending market might be 40% accurate in chop. Calibra's calibration
audit can be sliced by regime, but only if the regime is detected first.

Regime classes:
- trending_up   : positive drift, moderate vol
- trending_down : negative drift, moderate vol
- chop          : low vol, no clear direction
- high_vol      : elevated vol, no clear direction
- squeeze       : very low vol (often precedes breakout)

Heuristic:
- Realized volatility (annualized) over a window
- Trend = cumulative return over the window
- Thresholds chosen to be intuitive rather than optimized
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence


@dataclass
class RegimeSnapshot:
    """One classification of the market regime at a point in time."""

    regime: str
    confidence: float  # 0..1, how confident the classifier is
    trend_pct: float
    volatility_annualized: float
    n_candles: int
    window_hours: int
    computed_at: float = field(default_factory=lambda: __import__("time").time())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "regime": self.regime,
            "confidence": round(self.confidence, 3),
            "trend_pct": round(self.trend_pct, 3),
            "volatility_annualized": round(self.volatility_annualized, 3),
            "n_candles": self.n_candles,
            "window_hours": self.window_hours,
            "computed_at": self.computed_at,
        }


class RegimeDetector:
    """Classify market regime from OHLCV candles.

    Pure function — no external state. Pass in candles, get a snapshot.

    Example:
        >>> from calibra.regime import RegimeDetector
        >>> from calibra.bitget_adapter import BitgetPublicClient
        >>> client = BitgetPublicClient()
        >>> candles = client.get_candles("BTCUSDT", granularity="1H", limit=168)
        >>> snap = RegimeDetector().detect(candles)
        >>> print(snap.regime, snap.confidence)
    """

    # Thresholds (annualized vol, trend magnitude)
    HIGH_VOL_THRESHOLD = 1.0
    LOW_VOL_THRESHOLD = 0.30
    TREND_THRESHOLD = 0.05
    STRONG_TREND_THRESHOLD = 0.15
    SQUEEZE_THRESHOLD = 0.20

    def __init__(
        self,
        high_vol_threshold: float = HIGH_VOL_THRESHOLD,
        low_vol_threshold: float = LOW_VOL_THRESHOLD,
        trend_threshold: float = TREND_THRESHOLD,
        squeeze_threshold: float = SQUEEZE_THRESHOLD,
    ):
        self.high_vol_threshold = high_vol_threshold
        self.low_vol_threshold = low_vol_threshold
        self.trend_threshold = trend_threshold
        self.squeeze_threshold = squeeze_threshold

    def detect(
        self,
        candles: Sequence[Dict[str, Any]],
        granularity_hours: float = 1.0,
    ) -> RegimeSnapshot:
        """Classify regime from candles.

        Args:
            candles: list of {timestamp, open, high, low, close, volume}
            granularity_hours: hours per candle (1.0 for hourly, 4.0 for 4h, etc.)
        """
        n = len(candles)
        if n < 20:
            return RegimeSnapshot(
                regime="unknown",
                confidence=0.0,
                trend_pct=0.0,
                volatility_annualized=0.0,
                n_candles=n,
                window_hours=int(n * granularity_hours),
            )

        closes = [float(c["close"]) for c in candles]
        returns = [
            (closes[i] - closes[i - 1]) / closes[i - 1]
            for i in range(1, len(closes))
            if closes[i - 1] > 0
        ]
        if len(returns) < 5:
            return RegimeSnapshot(
                regime="unknown",
                confidence=0.0,
                trend_pct=0.0,
                volatility_annualized=0.0,
                n_candles=n,
                window_hours=int(n * granularity_hours),
            )

        # Realized volatility (annualized)
        mean_r = sum(returns) / len(returns)
        var = sum((r - mean_r) ** 2 for r in returns) / (len(returns) - 1)
        std = math.sqrt(var)
        candles_per_year = (24 / granularity_hours) * 365
        realized_vol = std * math.sqrt(candles_per_year)

        # Trend: cumulative return over the window
        trend = (closes[-1] - closes[0]) / closes[0] if closes[0] > 0 else 0.0

        # Classify
        regime, confidence = self._classify(trend=trend, vol=realized_vol)

        return RegimeSnapshot(
            regime=regime,
            confidence=confidence,
            trend_pct=trend * 100,
            volatility_annualized=realized_vol,
            n_candles=n,
            window_hours=int(n * granularity_hours),
        )

    def _classify(self, trend: float, vol: float) -> tuple[str, float]:
        """Map (trend, vol) to (regime, confidence)."""
        abs_trend = abs(trend)

        # Squeeze: very low vol, ambiguous direction
        if vol < self.squeeze_threshold:
            return ("squeeze", 0.85)

        # High-vol regime: vol dominates trend
        if vol > self.high_vol_threshold:
            return ("high_vol", 0.80)

        # Low-vol + small trend = chop
        if vol < self.low_vol_threshold and abs_trend < self.trend_threshold:
            return ("chop", 0.85)

        # Strong trend regime
        if abs_trend > self.STRONG_TREND_THRESHOLD:
            regime = "trending_up" if trend > 0 else "trending_down"
            # Confidence scales with how strong the trend is
            conf = min(0.95, 0.70 + abs_trend)
            return (regime, conf)

        # Mild trend regime
        if abs_trend > self.trend_threshold:
            regime = "trending_up" if trend > 0 else "trending_down"
            return (regime, 0.65)

        # Otherwise: neutral / ranging
        return ("neutral", 0.55)


def regime_breakdown(
    records: List[Any],  # List[TradeRecord]
    regimes: List[RegimeSnapshot],
) -> Dict[str, Dict[str, float]]:
    """Slice calibration metrics by the regime at the time of trade.

    Use case: "agent's win rate is 71% in trending_up, 41% in chop."
    This is what makes the calibration audit regime-aware.
    """
    if not records or not regimes:
        return {}

    # Build (timestamp → regime) map
    regime_by_ts: Dict[float, str] = {}
    for snap in regimes:
        # Each snapshot covers a window; map the midpoint timestamp
        # (callers can provide more granular snapshots if needed)
        regime_by_ts[snap.computed_at] = snap.regime

    # Group records by closest regime snapshot
    by_regime: Dict[str, List[Any]] = {}
    for r in records:
        # Find nearest regime snapshot
        ts = getattr(r.intent, "timestamp", 0)
        nearest_regime = "unknown"
        if regime_by_ts:
            nearest_ts = min(regime_by_ts.keys(), key=lambda k: abs(k - ts))
            nearest_regime = regime_by_ts[nearest_ts]
        by_regime.setdefault(nearest_regime, []).append(r)

    out: Dict[str, Dict[str, float]] = {}
    for regime, rs in by_regime.items():
        closed = [r for r in rs if r.is_closed and r.realized_outcome is not None]
        if not closed:
            continue
        wins = sum(r.realized_outcome for r in closed)
        n = len(closed)
        avg_conf = sum(r.intent.confidence for r in closed) / n
        brier = sum(
            (r.intent.confidence - r.realized_outcome) ** 2 for r in closed
        ) / n
        out[regime] = {
            "n_trades": n,
            "win_rate": wins / n,
            "mean_stated_confidence": avg_conf,
            "brier_score": brier,
            "calibration_error": abs(avg_conf - wins / n),
        }
    return out