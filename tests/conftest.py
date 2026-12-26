"""
Shared, network-free test fixtures: a fake yfinance.Ticker / yfinance.download and a
cheap stand-in for the Prophet forecast.

"""

import numpy as np
import pandas as pd
import pytest
import streamlit as st


def make_ohlcv(
    n_days: int, seed: int = 0, tz: str = "America/New_York", start: float = 100.0
) -> pd.DataFrame:
    """Random-walk OHLCV data on business days, shaped like yfinance's history()."""
    rng = np.random.default_rng(seed)
    index = pd.bdate_range(end="2026-11-30", periods=n_days, tz=tz)
    close = start * np.cumprod(1 + rng.normal(0.0005, 0.01, n_days))
    low = close * (1 - rng.uniform(0.0, 0.01, n_days))
    high = close * (1 + rng.uniform(0.0, 0.01, n_days))
    return pd.DataFrame(
        {
            "Open": close,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": np.full(n_days, 1_000_000.0),
        },
        index=index,
    )


class FakeTicker:
    """Minimal stand-in for yfinance.Ticker."""

    def __init__(
        self,
        n_days: int = 1600,
        info: dict | None = None,
        with_earnings: bool = True,
        history_error: Exception | None = None,
    ) -> None:
        self.n_days = n_days
        self._info = {"longName": "Fake Corp."} if info is None else info
        self.with_earnings = with_earnings
        self.history_error = history_error

    def history(self, **kwargs) -> pd.DataFrame:
        if self.history_error is not None:
            raise self.history_error
        if self.n_days == 0:
            return pd.DataFrame()
        return make_ohlcv(self.n_days)

    @property
    def info(self) -> dict:
        return self._info

    def get_earnings_dates(self) -> pd.DataFrame | None:
        if not self.with_earnings:
            return None
        # quarterly dates incl. upcoming ones, whose "Reported EPS" is still NaN
        dates = pd.date_range(
            start="2025-04-15", periods=8, freq="3MS", tz="America/New_York"
        )
        eps = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, np.nan, np.nan]
        return pd.DataFrame({"EPS Estimate": eps, "Reported EPS": eps}, index=dates)


def make_universe(n_tickers: int = 30, n_days: int = 63) -> pd.DataFrame:
    """Shaped like yfinance.download(list, auto_adjust=True): (field, ticker) columns."""
    frames = {
        f"T{i:02d}": make_ohlcv(n_days, seed=i, start=20 + i) for i in range(n_tickers)
    }
    return pd.concat(frames, axis=1).swaplevel(axis=1).sort_index(axis=1)


def fake_prophet_forecast(price: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    tail = price.tail(10)
    forecast = pd.DataFrame(
        {
            "ds": tail.index,
            "yhat": tail.values,
            "yhat_lower": tail.values * 0.95,
            "yhat_upper": tail.values * 1.05,
        }
    )
    return forecast, forecast


@pytest.fixture(autouse=True)
def default_data_provider(monkeypatch):
    # tests must not depend on a provider configured in the developer's shell/.env
    monkeypatch.setenv("VOL_DECAY_DATA_PROVIDER", "yfinance")


@pytest.fixture(autouse=True)
def clear_streamlit_caches():
    # st.cache_data persists across tests within the process
    st.cache_data.clear()
    yield
    st.cache_data.clear()


@pytest.fixture
def fake_yfinance(monkeypatch):
    """
    Route yfinance.Ticker to FakeTicker instances. Returns a dict that maps a
    ticker symbol to the FakeTicker to use (unknown symbols get the default).
    """
    tickers: dict[str, FakeTicker] = {}
    monkeypatch.setattr(
        "vol_decay.utils.data_and_forecast.yfinance.Ticker",
        lambda symbol: tickers.get(symbol, FakeTicker()),
    )
    monkeypatch.setattr(
        "vol_decay.utils.data_and_forecast.yfinance.download",
        lambda symbols, **kwargs: make_universe(),
    )
    for module in ("investments", "investment_plots"):
        monkeypatch.setattr(
            f"vol_decay.{module}.get_prophet_forecast", fake_prophet_forecast
        )
    return tickers
