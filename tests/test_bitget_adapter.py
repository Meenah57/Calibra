"""Tests for Bitget public client. Uses mocked HTTP to avoid network deps."""

import pytest
import responses

from calibra.bitget_adapter import BitgetPublicClient


@responses.activate
def test_get_candles_parses_correctly():
    client = BitgetPublicClient()
    # Bitget format: [ts, open, high, low, close, base_vol, quote_vol]
    responses.add(
        responses.GET,
        "https://api.bitget.com/api/v2/mix/market/candles",
        json={
            "code": "00000",
            "data": [
                ["1700000000000", "67000", "67500", "66800", "67200", "100", "6700000"],
                ["1699996400000", "66800", "67200", "66500", "67000", "120", "8000000"],
            ],
        },
        status=200,
    )
    candles = client.get_candles("BTCUSDT")
    assert len(candles) == 2
    # Should be in chronological order (oldest first)
    assert candles[0]["timestamp"] < candles[1]["timestamp"]
    assert candles[1]["close"] == 67200.0


@responses.activate
def test_get_ticker_parses():
    client = BitgetPublicClient()
    responses.add(
        responses.GET,
        "https://api.bitget.com/api/v2/mix/market/ticker",
        json={
            "code": "00000",
            "data": [{
                "symbol": "BTCUSDT",
                "lastPr": "67000",
                "markPrice": "67010",
                "indexPrice": "67005",
                "chgUtc": "0.025",
                "usdtVolume": "1234567",
                "holdingAmount": "50000",
            }],
        },
        status=200,
    )
    t = client.get_ticker("BTCUSDT")
    assert t["last_price"] == 67000.0
    assert t["open_interest"] == 50000.0


@responses.activate
def test_api_error_raises():
    client = BitgetPublicClient()
    responses.add(
        responses.GET,
        "https://api.bitget.com/api/v2/mix/market/ticker",
        json={"code": "40001", "msg": "invalid symbol"},
        status=200,
    )
    with pytest.raises(Exception):
        client.get_ticker("NOPE")