"""
Tests of the Finnhub data provider with a fake client (no network, no API key).

"""

import pandas as pd
import pytest

from tests.conftest import make_ohlcv
from vol_decay.utils import data_and_forecast as daf
from vol_decay.utils import finnhub_provider as fhp


class AccessDenied(Exception):
    status_code = 403


class FakeFinnhubClient:
    def __init__(self, n_days: int = 1600, candles_error: Exception | None = None):
        self.n_days = n_days
        self.candles_error = candles_error
        self.candle_calls = 0

    def stock_candles(self, symbol, resolution, _from, to):
        self.candle_calls += 1
        if self.candles_error is not None:
            raise self.candles_error
        if symbol == "UNKNOWN":
            return {"s": "no_data"}
        data = make_ohlcv(self.n_days, tz="UTC")
        return {
            "s": "ok",
            "t": [int(ts.timestamp()) for ts in data.index],
            "o": data["Open"].tolist(),
            "h": data["High"].tolist(),
            "l": data["Low"].tolist(),
            "c": data["Close"].tolist(),
            "v": data["Volume"].tolist(),
        }

    def company_profile2(self, symbol):
        return {"name": "Fake Corp."}

    def earnings_calendar(self, _from, to, symbol):
        return {
            "earningsCalendar": [
                {"date": "2026-10-30", "epsEstimate": 1.0, "epsActual": 1.1},
                {"date": "2027-01-29", "epsEstimate": 1.2, "epsActual": None},
            ]
        }


@pytest.fixture
def fake_client(monkeypatch):
    client = FakeFinnhubClient()
    monkeypatch.setattr(fhp, "finnhub_client", lambda: client)
    return client


def test_provider_switch(monkeypatch, fake_client):
    monkeypatch.setenv("VOL_DECAY_DATA_PROVIDER", "Finnhub")
    assert daf.data_provider() == "finnhub"
    assert daf.load_ticker_data("aapl")["name"] == "Fake Corp."
    monkeypatch.setenv("VOL_DECAY_DATA_PROVIDER", "other")
    with pytest.raises(ValueError, match="Unknown data provider"):
        daf.data_provider()


def test_fetch_ticker_data_finnhub_matches_yfinance_shape(fake_client):
    result = fhp.fetch_ticker_data_finnhub("aapl")
    assert set(result) == {
        "name",
        "price",
        "low",
        "ann_volatility",
        "30_d_volatility_vix",
        "ma50",
        "ma200",
        "earnings",
    }
    assert len(result["price"]) == 1600
    assert not result["ann_volatility"].empty
    # earnings: dates as index, upcoming EPS still missing
    assert list(result["earnings"].columns) == ["EPS Estimate", "Reported EPS"]
    assert result["earnings"]["Reported EPS"].isna().sum() == 1


def test_unknown_symbol_and_missing_plan_access(fake_client):
    with pytest.raises(ValueError, match="not found"):
        fhp.fetch_ticker_data_finnhub("UNKNOWN")
    fake_client.candles_error = AccessDenied("You don't have access to this resource.")
    with pytest.raises(ValueError, match="does not include historical daily candles"):
        fhp.fetch_ticker_data_finnhub("AAPL")


def test_missing_api_key(monkeypatch):
    monkeypatch.setattr(fhp, "get_setting", lambda name: None)
    with pytest.raises(ValueError, match="FINNHUB_API_KEY"):
        fhp.get_api_key()


def test_download_universe_finnhub(monkeypatch, fake_client):
    fake_client.n_days = 63
    monkeypatch.setattr(fhp, "read_symbols", lambda: ["AAA", "UNKNOWN", "BBB"])
    monkeypatch.setattr(fhp.time, "sleep", lambda seconds: None)
    universe = fhp.download_universe_finnhub()
    assert sorted(universe["Close"].columns) == ["AAA", "BBB"]
    assert set(universe.columns.get_level_values(0)) == {
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
    }


def test_download_universe_finnhub_stops_without_plan_access(monkeypatch, fake_client):
    fake_client.candles_error = AccessDenied("no access")
    monkeypatch.setattr(fhp, "read_symbols", lambda: ["AAA", "BBB", "CCC"])
    monkeypatch.setattr(fhp.time, "sleep", lambda seconds: None)
    with pytest.raises(ValueError, match="does not include historical daily candles"):
        fhp.download_universe_finnhub()
    assert fake_client.candle_calls == 1


def test_earnings_errors_are_ignored(fake_client):
    def broken(**kwargs):
        raise RuntimeError("rate limited")

    fake_client.earnings_calendar = broken
    assert fhp.fetch_earnings_dates_finnhub(fake_client, "AAPL") is None
    assert isinstance(fhp.fetch_ticker_data_finnhub("AAPL")["price"], pd.Series)
