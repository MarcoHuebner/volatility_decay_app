import numpy as np
import pandas as pd
import pytest

from tests.conftest import FakeTicker, make_ohlcv, make_universe
from vol_decay import constants
from vol_decay.utils.data_and_forecast import (
    clean_universe,
    fetch_display_name,
    fetch_earnings_dates,
    fetch_ticker_data,
    fit_prophet_model,
)


def test_clean_universe_drops_dead_tickers_instead_of_copying_neighbours():
    universe = make_universe(n_tickers=3)
    # T01 is delisted: no data at all
    universe.loc[:, universe.columns.get_level_values(1) == "T01"] = np.nan
    cleaned = clean_universe(universe)
    assert sorted(cleaned["Close"].columns) == ["T00", "T02"]
    assert not cleaned.isna().any().any()


def test_clean_universe_fills_short_gaps_from_the_same_ticker():
    universe = make_universe(n_tickers=3)
    before = universe[("Close", "T01")].iloc[10]
    universe.loc[universe.index[11:13], ("Close", "T01")] = np.nan  # e.g. holidays
    cleaned = clean_universe(universe)
    assert "T01" in cleaned["Close"].columns
    assert (cleaned[("Close", "T01")].iloc[11:13] == before).all()


def test_fetch_ticker_data_rejects_too_short_history(fake_yfinance):
    fake_yfinance["NEW"] = FakeTicker(n_days=constants.min_history - 1)
    with pytest.raises(ValueError, match="trading days of price history"):
        fetch_ticker_data("NEW")


def test_fetch_ticker_data_with_less_than_five_years(fake_yfinance):
    fake_yfinance["YOUNG"] = FakeTicker(n_days=425)
    result = fetch_ticker_data("YOUNG")
    assert len(result["price"]) == 425
    assert not result["ann_volatility"].empty
    assert not result["ma200"].empty


def test_fetch_display_name_fallbacks():
    assert fetch_display_name(FakeTicker(info={"longName": "Long"}), "x") == "Long"
    assert fetch_display_name(FakeTicker(info={"shortName": "Short"}), "x") == "Short"
    assert fetch_display_name(FakeTicker(info={}), "btc-eur") == "BTC-EUR"

    class BrokenInfo(FakeTicker):
        @property
        def info(self):
            raise RuntimeError("rate limited")

    assert fetch_display_name(BrokenInfo(), "abc") == "ABC"


def test_fetch_earnings_dates_never_raises():
    class Broken(FakeTicker):
        def get_earnings_dates(self):
            raise RuntimeError("provider error")

    assert fetch_earnings_dates(Broken()) is None
    assert fetch_earnings_dates(FakeTicker(with_earnings=False)) is None
    assert isinstance(fetch_earnings_dates(FakeTicker()), pd.DataFrame)


@pytest.mark.parametrize("tz", ["Europe/Berlin", "Asia/Tokyo", None])
def test_prophet_forecast_keeps_the_exchange_timezone(tz):
    price = make_ohlcv(120, tz=tz or "UTC")["Close"]
    if tz is None:
        price.index = price.index.tz_localize(None)
    forecast = fit_prophet_model(price, periods=5)
    assert str(forecast["ds"].dt.tz) == str(tz)
    # the historical part lines up with the input dates
    pd.testing.assert_index_equal(
        pd.DatetimeIndex(forecast["ds"].iloc[: len(price)]),
        price.index,
        check_names=False,
        check_freq=False,
    )
