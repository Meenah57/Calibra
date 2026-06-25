"""
Bitget public REST adapter for Calibra.

Pulls candles and funding-rate data from Bitget's public endpoints
(no API key required). Used by BacktestValidator for real historical
data and by the demo page for live regime context.

Bitget API docs: https://bitgetlimited.github.io/apidoc/en/mix/
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import requests

BASE_URL = "https://api.bitget.com"


class BitgetPublicClient:
    """Read-only client for Bitget public market data. No auth needed."""

    def __init__(self, timeout: float = 10.0):
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "calibra/0.1"})
        self.timeout = timeout

    def _get(self, path: str, params: Optional[Dict[str, Any]] = None) -> Any:
        url = f"{BASE_URL}{path}"
        resp = self.session.get(url, params=params or {}, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        if data.get("code") != "00000":
            raise BitgetError(f"Bitget API error: {data.get('msg')} (code={data.get('code')})")
        return data.get("data")

    def get_candles(
        self,
        symbol: str,
        granularity: str = "1H",
        limit: int = 200,
        product_type: str = "USDT-FUTURES",
    ) -> List[Dict[str, Any]]:
        """Fetch historical candles.

        granularity: '1m', '5m', '15m', '30m', '1H', '4H', '12H', '1D', '1W'
        """
        path = "/api/v2/mix/market/candles"
        params = {
            "symbol": symbol,
            "granularity": granularity,
            "limit": str(min(limit, 1000)),
            "productType": product_type,
        }
        rows = self._get(path, params)
        out = []
        for r in rows:
            # Bitget returns: [ts, open, high, low, close, base_vol, quote_vol, ...]
            out.append(
                {
                    "timestamp": int(r[0]),
                    "open": float(r[1]),
                    "high": float(r[2]),
                    "low": float(r[3]),
                    "close": float(r[4]),
                    "volume": float(r[5]),
                }
            )
        # Bitget returns newest-first; reverse for chronological order
        out.reverse()
        return out

    def get_funding_rate(
        self,
        symbol: str,
        product_type: str = "USDT-FUTURES",
    ) -> Dict[str, Any]:
        """Fetch current funding rate for a symbol."""
        path = "/api/v2/mix/market/current-fund-rate"
        params = {"symbol": symbol, "productType": product_type}
        rows = self._get(path, params)
        if not rows:
            return {}
        r = rows[0]
        return {
            "symbol": r.get("symbol"),
            "funding_rate": float(r.get("fundingRate", 0)),
            "next_settle_time": int(r.get("nextUpdate", 0)),
            "funding_interval_h": int(r.get("fundingRateInterval", 8)),
        }

    def get_ticker(
        self,
        symbol: str,
        product_type: str = "USDT-FUTURES",
    ) -> Dict[str, Any]:
        """Fetch 24h ticker."""
        path = "/api/v2/mix/market/ticker"
        params = {"symbol": symbol, "productType": product_type}
        rows = self._get(path, params)
        if not rows:
            return {}
        r = rows[0]
        return {
            "symbol": r.get("symbol"),
            "last_price": float(r.get("lastPr", 0)),
            "mark_price": float(r.get("markPrice", 0)),
            "index_price": float(r.get("indexPrice", 0)),
            "change_24h_pct": float(r.get("chgUtc", 0)),
            "volume_24h": float(r.get("usdtVolume", 0)),
            "open_interest": float(r.get("holdingAmount", 0)),
        }


class BitgetError(Exception):
    pass


def quick_regime_snapshot(client: BitgetPublicClient, symbol: str) -> Dict[str, Any]:
    """One-call regime snapshot for demo / dashboard use."""
    candles = client.get_candles(symbol, granularity="1H", limit=168)  # 7d hourly
    if not candles:
        return {"regime": "unknown", "volatility": 0.0, "trend": 0.0}

    closes = [c["close"] for c in candles]
    returns = [
        (closes[i] - closes[i - 1]) / closes[i - 1]
        for i in range(1, len(closes))
    ]
    if not returns:
        return {"regime": "unknown", "volatility": 0.0, "trend": 0.0}

    # Realized volatility (annualized)
    mean_r = sum(returns) / len(returns)
    var = sum((r - mean_r) ** 2 for r in returns) / max(len(returns) - 1, 1)
    std = math.sqrt(var) if var > 0 else 0
    realized_vol = std * math.sqrt(24 * 365)

    # Trend: signed move over the period
    trend = (closes[-1] - closes[0]) / closes[0]

    # Classify
    if abs(trend) < 0.03 and realized_vol < 0.4:
        regime = "chop"
    elif trend > 0.05 and realized_vol < 0.8:
        regime = "trending-up"
    elif trend < -0.05 and realized_vol < 0.8:
        regime = "trending-down"
    elif realized_vol > 1.0:
        regime = "high-vol"
    else:
        regime = "neutral"

    return {
        "regime": regime,
        "volatility_annualized": round(realized_vol, 3),
        "trend_7d_pct": round(trend * 100, 2),
        "n_candles": len(candles),
    }


import math  # noqa: E402  (kept here to keep public API import path stable)