"""
Bitget integration for Calibra.

Auto-pulls fills from your Bitget account and runs the full audit.
Requires Bitget API key with READ permission (no trade permission needed).

This module imports requests + hmac lazily so the core library stays
zero-dep for users who only need IntentLog / Calibrator / Validator.
"""

from __future__ import annotations

import base64
import hmac
import hashlib
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from ..confidence_calibrator import CalibrationReport, ConfidenceCalibrator
from ..intent_log import IntentEnvelope, IntentLog, TradeRecord

BASE_URL = "https://api.bitget.com"


@dataclass
class BitgetAudit:
    """Combined result of a full Bitget account audit."""

    handle: str
    n_intents: int
    n_outcomes: int
    coverage: Dict[str, Any]
    calibration: CalibrationReport

    def print(self) -> str:
        lines = []
        lines.append("=" * 60)
        lines.append(f"BITGET AUDIT — {self.handle}")
        lines.append("=" * 60)
        lines.append(f"Intents recorded:     {self.n_intents}")
        lines.append(f"Outcomes recorded:    {self.n_outcomes}")
        lines.append(f"Intent coverage:      {self.coverage['intent_coverage_pct']:.1f}%")
        lines.append(f"Outcome coverage:     {self.coverage['outcome_coverage_pct']:.1f}%")
        lines.append("")
        lines.append(self.calibration.print())
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "handle": self.handle,
            "n_intents": self.n_intents,
            "n_outcomes": self.n_outcomes,
            "coverage": self.coverage,
            "calibration": self.calibration.to_dict(),
        }


class BitgetCalibra:
    """Convenience wrapper: connect a Bitget account, run full audit.

    Example:
        >>> from calibra.integrations.bitget import BitgetCalibra
        >>> bc = BitgetCalibra(api_key="...", secret="...", passphrase="...")
        >>> bc.audit(symbol="BTCUSDT", days=30).print()
    """

    def __init__(
        self,
        api_key: str,
        secret: str,
        passphrase: str,
        product_type: str = "USDT-FUTURES",
    ):
        self.api_key = api_key
        self.secret = secret
        self.passphrase = passphrase
        self.product_type = product_type
        self._log = IntentLog(store=":memory:")

    def _sign(self, ts: str, method: str, path: str, body: str = "") -> Dict[str, str]:
        prehash = ts + method + path + body
        digest = hmac.new(
            self.secret.encode("utf-8"),
            prehash.encode("utf-8"),
            hashlib.sha256,
        ).digest()
        return {
            "ACCESS-KEY": self.api_key,
            "ACCESS-SIGN": base64.b64encode(digest).decode(),
            "ACCESS-TIMESTAMP": ts,
            "ACCESS-PASSPHRASE": self.passphrase,
            "Content-Type": "application/json",
        }

    def _request(self, method: str, path: str, params: Optional[Dict[str, Any]] = None) -> Any:
        import requests
        ts = str(int(time.time() * 1000))
        headers = self._sign(ts, method, path)
        url = f"{BASE_URL}{path}"
        resp = requests.request(
            method, url, params=params or {}, headers=headers, timeout=10
        )
        resp.raise_for_status()
        data = resp.json()
        if data.get("code") != "00000":
            raise RuntimeError(
                f"Bitget API error: {data.get('msg')} (code={data.get('code')})"
            )
        return data.get("data")

    def pull_fills(
        self,
        symbol: str,
        days: int = 30,
    ) -> List[TradeRecord]:
        """Pull recent fill history from Bitget and emit TradeRecords.

        Bitget returns fills, not (intent, outcome) pairs. We synthesize
        an IntentEnvelope with confidence=None and a thesis derived from
        the trade itself, so the calibration can run on any fills even
        if the agent didn't originally log intents.

        For agents that DID log intents via IntentLog, prefer using
        ConfidenceCalibrator directly on the IntentLog store.
        """
        # Bitget fills endpoint
        import time as _t
        end_ts = int(_t.time() * 1000)
        start_ts = end_ts - days * 24 * 60 * 60 * 1000

        path = "/api/v2/mix/order/fill-history"
        params = {
            "symbol": symbol,
            "productType": self.product_type,
            "startTime": str(start_ts),
            "endTime": str(end_ts),
            "limit": "100",
        }
        rows = self._request("GET", path, params) or []

        records: List[TradeRecord] = []
        for r in rows:
            try:
                side = (r.get("side") or "").lower()
                size = float(r.get("baseVolume", 0) or 0)
                price = float(r.get("price", 0) or 0)
                pnl = float(r.get("profit", 0) or 0)
                # Bitget doesn't give "thesis was correct" directly —
                # we infer from realized PnL > 0
                thesis_was_correct = pnl > 0
                intent = IntentEnvelope(
                    symbol=symbol,
                    side="buy" if "long" in side or "buy" in side else "sell",
                    size_pct=0.0,  # unknown
                    thesis=f"Auto-imported from Bitget fill @ {price}",
                    confidence=0.5,  # unknown — default to neutral
                    timestamp=int(r.get("cTime", _t.time() * 1000)) / 1000.0,
                )
                self._log.record(intent)
                self._log.record_outcome(
                    intent_id=intent.intent_id,
                    filled_price=price,
                    closed_price=price,
                    pnl_pct=pnl,
                    thesis_was_correct=thesis_was_correct,
                )
            except Exception:
                # skip malformed rows
                continue
        return self._log.get_records(symbol=symbol)

    def audit(
        self,
        symbol: str,
        days: int = 30,
    ) -> BitgetAudit:
        """Run a full audit on a Bitget account for one symbol."""
        records = self.pull_fills(symbol=symbol, days=days)
        cal = ConfidenceCalibrator(store=self._log)
        report = cal.report(records)
        coverage = self._log.coverage()
        return BitgetAudit(
            handle=f"{self.api_key[:6]}…{self.api_key[-4:]}",
            n_intents=coverage["total_intents"],
            n_outcomes=coverage["total_outcomes"],
            coverage=coverage,
            calibration=report,
        )