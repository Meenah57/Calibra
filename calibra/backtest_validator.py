"""
BacktestValidator — Does your agent's backtest mean anything?

The most common AI trading agent failure mode: backtest shows Sharpe 2.8,
live delivers Sharpe 0.4. The agent (and its owner) didn't notice the
gap until money was already gone.

The BacktestValidator walks the backtest forward in time:
- Train on window N, test on window N+1
- Slide the window
- Report decay per fold
- Flag if forward performance degrades > X%

Stats:
- Sharpe ratio (annualized)
- Win rate
- Max drawdown
- Profit factor
- Statistical significance of the edge (binomial test on win rate)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

# A strategy function takes a list of candles and returns a list of signals.
# Signal = +1 (long), -1 (short), 0 (flat).
Candle = Dict[str, float]  # {"timestamp", "open", "high", "low", "close", "volume"}
Signal = int
StrategyFn = Callable[[Sequence[Candle]], List[Signal]]


@dataclass
class WalkForwardFold:
    """One train/test fold of the walk-forward analysis."""

    fold_index: int
    train_start: int
    train_end: int
    test_start: int
    test_end: int
    train_sharpe: float
    test_sharpe: float
    train_win_rate: float
    test_win_rate: float
    train_max_drawdown: float
    test_max_drawdown: float
    train_n_trades: int
    test_n_trades: int
    decay_pct: float  # (train_sharpe - test_sharpe) / train_sharpe * 100

    def to_dict(self) -> Dict[str, Any]:
        return {
            "fold": self.fold_index,
            "train_range": [self.train_start, self.train_end],
            "test_range": [self.test_start, self.test_end],
            "train_sharpe": round(self.train_sharpe, 4),
            "test_sharpe": round(self.test_sharpe, 4),
            "train_win_rate": round(self.train_win_rate, 4),
            "test_win_rate": round(self.test_win_rate, 4),
            "train_max_dd": round(self.train_max_drawdown, 4),
            "test_max_dd": round(self.test_max_drawdown, 4),
            "train_n_trades": self.train_n_trades,
            "test_n_trades": self.test_n_trades,
            "decay_pct": round(self.decay_pct, 2),
        }


@dataclass
class BacktestReport:
    """Full walk-forward backtest audit."""

    strategy_name: str
    n_candles: int
    n_folds: int
    folds: List[WalkForwardFold]
    avg_train_sharpe: float
    avg_test_sharpe: float
    avg_decay_pct: float
    edge_stable: bool
    flag: str  # "stable" | "moderate-decay" | "high-decay" | "overfit" | "no-edge"
    recommendation: str
    statistical_significance: bool
    p_value: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "strategy_name": self.strategy_name,
            "n_candles": self.n_candles,
            "n_folds": self.n_folds,
            "folds": [f.to_dict() for f in self.folds],
            "avg_train_sharpe": round(self.avg_train_sharpe, 4),
            "avg_test_sharpe": round(self.avg_test_sharpe, 4),
            "avg_decay_pct": round(self.avg_decay_pct, 2),
            "edge_stable": self.edge_stable,
            "flag": self.flag,
            "recommendation": self.recommendation,
            "statistical_significance": self.statistical_significance,
            "p_value": None if self.p_value is None else round(self.p_value, 6),
        }

    def print(self) -> str:
        lines = []
        lines.append("=" * 70)
        lines.append(f"BACKTEST AUDIT — {self.strategy_name}")
        lines.append("=" * 70)
        lines.append(f"Candles:               {self.n_candles}")
        lines.append(f"Walk-forward folds:    {self.n_folds}")
        lines.append(f"Avg train Sharpe:      {self.avg_train_sharpe:.3f}")
        lines.append(f"Avg test Sharpe:       {self.avg_test_sharpe:.3f}")
        lines.append(f"Avg decay:             {self.avg_decay_pct:.1f}%")
        lines.append(f"Stat. significant:     {'yes' if self.statistical_significance else 'no'}")
        if self.p_value is not None:
            lines.append(f"  p-value:             {self.p_value:.4f}")
        lines.append(f"Flag:                  {self.flag.upper()}")
        lines.append("")
        lines.append(
            f"  {'Fold':<6}{'Train SR':>11}{'Test SR':>10}"
            f"{'Train WR':>11}{'Test WR':>10}{'Decay':>9}"
        )
        for f in self.folds:
            lines.append(
                f"  {f.fold_index:<6}{f.train_sharpe:>10.3f}{f.test_sharpe:>10.3f}"
                f"{f.train_win_rate:>10.1%}{f.test_win_rate:>10.1%}"
                f"{f.decay_pct:>8.1f}%"
            )
        lines.append("")
        lines.append(f"Recommendation: {self.recommendation}")
        lines.append("=" * 70)
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.print()


class BacktestValidator:
    """Walk-forward validator for trading strategies.

    Usage:
        validator = BacktestValidator(strategy_name="momentum_v1")
        report = validator.walk_forward(
            candles=my_candles,
            strategy_fn=lambda c: compute_signals(c),
        )
        print(report)
    """

    def __init__(
        self,
        strategy_name: str = "unnamed_strategy",
        decay_threshold_pct: float = 50.0,
        min_trades_per_fold: int = 5,
    ):
        self.strategy_name = strategy_name
        self.decay_threshold_pct = decay_threshold_pct
        self.min_trades_per_fold = min_trades_per_fold

    def walk_forward(
        self,
        candles: Sequence[Candle],
        strategy_fn: StrategyFn,
        train_pct: float = 0.7,
        n_folds: int = 5,
    ) -> BacktestReport:
        """Run walk-forward analysis.

        Splits candles into `n_folds` sequential windows. For each window,
        the first `train_pct` is treated as in-sample (train), the rest as
        out-of-sample (test). We measure Sharpe on each side, compute decay.

        Note: this is intentionally simplified. True walk-forward retrains the
        strategy on each train window. Here we run the same strategy_fn on
        both train and test — this measures whether the strategy's *signal*
        is stable, not whether the parameter optimization is stable.
        """
        n = len(candles)
        if n < 50:
            return BacktestReport(
                strategy_name=self.strategy_name,
                n_candles=n,
                n_folds=0,
                folds=[],
                avg_train_sharpe=0.0,
                avg_test_sharpe=0.0,
                avg_decay_pct=0.0,
                edge_stable=False,
                flag="insufficient-data",
                recommendation=f"Need at least 50 candles, got {n}.",
                statistical_significance=False,
                p_value=None,
            )

        # Compute signals once for the full series
        signals = strategy_fn(candles)
        if len(signals) != n:
            raise ValueError(
                f"strategy_fn returned {len(signals)} signals for {n} candles"
            )

        fold_size = n // n_folds
        folds: List[WalkForwardFold] = []
        for i in range(n_folds):
            start = i * fold_size
            end = (i + 1) * fold_size if i < n_folds - 1 else n
            train_end = start + int((end - start) * train_pct)

            train_candles = candles[start:train_end]
            test_candles = candles[train_end:end]
            train_signals = signals[start:train_end]
            test_signals = signals[train_end:end]

            train_metrics = self._compute_metrics(train_candles, train_signals)
            test_metrics = self._compute_metrics(test_candles, test_signals)

            decay = 0.0
            if train_metrics["sharpe"] > 0:
                decay = (
                    (train_metrics["sharpe"] - test_metrics["sharpe"])
                    / train_metrics["sharpe"]
                    * 100
                )

            folds.append(
                WalkForwardFold(
                    fold_index=i,
                    train_start=start,
                    train_end=train_end,
                    test_start=train_end,
                    test_end=end,
                    train_sharpe=train_metrics["sharpe"],
                    test_sharpe=test_metrics["sharpe"],
                    train_win_rate=train_metrics["win_rate"],
                    test_win_rate=test_metrics["win_rate"],
                    train_max_drawdown=train_metrics["max_dd"],
                    test_max_drawdown=test_metrics["max_dd"],
                    train_n_trades=train_metrics["n_trades"],
                    test_n_trades=test_metrics["n_trades"],
                    decay_pct=decay,
                )
            )

        avg_train = sum(f.train_sharpe for f in folds) / len(folds)
        avg_test = sum(f.test_sharpe for f in folds) / len(folds)
        avg_decay = sum(f.decay_pct for f in folds) / len(folds)

        # Aggregate stats for significance
        total_wins = sum(
            int(f.test_win_rate * f.test_n_trades) for f in folds
        )
        total_trades = sum(f.test_n_trades for f in folds)
        pval = self._binomial_pvalue(total_trades, total_wins, p=0.5)
        significant = pval is not None and pval < 0.05

        # Flag
        if avg_test <= 0:
            flag = "no-edge"
            edge_stable = False
            rec = (
                f"Strategy has no edge out-of-sample (avg test Sharpe: {avg_test:.2f}). "
                "Do not deploy live."
            )
        elif avg_decay < 20:
            flag = "stable"
            edge_stable = True
            rec = (
                f"Edge is stable (decay {avg_decay:.1f}%). "
                f"Train Sharpe {avg_train:.2f}, test Sharpe {avg_test:.2f}. "
                "Safe to deploy with normal risk controls."
            )
        elif avg_decay < 50:
            flag = "moderate-decay"
            edge_stable = False
            rec = (
                f"Edge decays {avg_decay:.1f}% out-of-sample. "
                "Reduce position size by 50% when deploying live. "
                "Re-validate monthly."
            )
        elif avg_decay < 80:
            flag = "high-decay"
            edge_stable = False
            rec = (
                f"Edge decays {avg_decay:.1f}% out-of-sample. Likely regime-specific. "
                "Paper-trade for at least 30 days before going live."
            )
        else:
            flag = "overfit"
            edge_stable = False
            rec = (
                f"Edge decays {avg_decay:.1f}% out-of-sample — almost certainly overfit. "
                "Do NOT deploy live. Re-engineer the strategy."
            )

        return BacktestReport(
            strategy_name=self.strategy_name,
            n_candles=n,
            n_folds=n_folds,
            folds=folds,
            avg_train_sharpe=avg_train,
            avg_test_sharpe=avg_test,
            avg_decay_pct=avg_decay,
            edge_stable=edge_stable,
            flag=flag,
            recommendation=rec,
            statistical_significance=significant,
            p_value=pval,
        )

    @staticmethod
    def _compute_metrics(
        candles: Sequence[Candle], signals: Sequence[int]
    ) -> Dict[str, float]:
        """Compute Sharpe, win rate, max DD, n_trades from signals vs candles."""
        if len(candles) < 2:
            return {
                "sharpe": 0.0,
                "win_rate": 0.0,
                "max_dd": 0.0,
                "n_trades": 0,
            }

        # Convert signals into trade PnL series
        # When signal != 0, we're in a position. PnL is the next candle's return.
        returns = []
        wins = 0
        trades = 0
        for i in range(len(candles) - 1):
            if signals[i] != 0:
                ret = (candles[i + 1]["close"] - candles[i]["close"]) / candles[i]["close"]
                ret *= signals[i]  # long: +1, short: -1
                returns.append(ret)
                trades += 1
                if ret > 0:
                    wins += 1

        if not returns:
            return {"sharpe": 0.0, "win_rate": 0.0, "max_dd": 0.0, "n_trades": 0}

        # Sharpe (annualized assuming hourly)
        mean = sum(returns) / len(returns)
        var = sum((r - mean) ** 2 for r in returns) / max(len(returns) - 1, 1)
        std = math.sqrt(var) if var > 0 else 1e-9
        sharpe = (mean / std) * math.sqrt(24 * 365) if std > 0 else 0.0

        # Max drawdown
        equity = 1.0
        peak = 1.0
        max_dd = 0.0
        for r in returns:
            equity *= (1 + r)
            peak = max(peak, equity)
            dd = (peak - equity) / peak
            max_dd = max(max_dd, dd)

        win_rate = wins / trades if trades > 0 else 0.0

        return {
            "sharpe": sharpe,
            "win_rate": win_rate,
            "max_dd": max_dd,
            "n_trades": trades,
        }

    @staticmethod
    def _binomial_pvalue(n: int, k: int, p: float = 0.5) -> Optional[float]:
        if n < 10:
            return None
        mean = n * p
        std = math.sqrt(n * p * (1 - p))
        if std == 0:
            return 1.0
        z = (k - mean) / std
        return 2 * (1 - _normal_cdf(abs(z)))


def _normal_cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))