"""
Define functions to fetch and cache stock data from Yahoo Finance (via yfinance) and
calculate forecasts using Prophet.

yfinance is the default data provider. An optional Finnhub provider lives in
vol_decay.utils.finnhub_provider and is only used (and imported) when the setting
VOL_DECAY_DATA_PROVIDER=finnhub is read from the environment, a local .env file or
Streamlit secrets.

"""

import os

import pandas as pd
import streamlit as st
import yfinance
from prophet import Prophet

from vol_decay import constants
from vol_decay.utils.volatility_calculations import empirical_annualized_volatility

SYMBOLS_FILE = "assets/symbols_list.txt"


def get_setting(name: str) -> str | None:
    """
    Read a setting from Streamlit secrets, the environment or a local .env file.

    :param name: str, name of the setting
    :return: str | None, the value or None if it is not set anywhere
    """
    try:
        # raises if no secrets.toml exists at all
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    try:
        from dotenv import load_dotenv  # optional (requirements-finnhub.txt)

        load_dotenv(override=False)
    except ImportError:
        pass
    return os.getenv(name) or None


def data_provider() -> str:
    """Return the configured data provider: "yfinance" (default) or "finnhub"."""
    provider = (get_setting("VOL_DECAY_DATA_PROVIDER") or "yfinance").strip().lower()
    if provider not in ("yfinance", "finnhub"):
        raise ValueError(
            f"Unknown data provider '{provider}', use 'yfinance' or 'finnhub'."
        )
    return provider


def provider_display_name() -> str:
    return "Finnhub" if data_provider() == "finnhub" else "Yahoo Finance (yfinance)"


def load_ticker_data(ticker: str) -> dict[str, None | str | pd.Series | pd.DataFrame]:
    """Fetch the ticker data from the configured data provider."""
    if data_provider() == "finnhub":
        from vol_decay.utils import finnhub_provider

        return finnhub_provider.fetch_ticker_data_finnhub(ticker)
    return fetch_ticker_data(ticker)


def load_universe() -> pd.DataFrame:
    """Download the stock universe from the configured data provider."""
    if data_provider() == "finnhub":
        from vol_decay.utils import finnhub_provider

        return finnhub_provider.download_universe_finnhub()
    return download_universe()


def read_symbols() -> list[str]:
    # currently 1148 symbols, about 170 of them unavailable
    with open(SYMBOLS_FILE) as symbols_file:
        return symbols_file.read().split()


def build_ticker_result(
    closing: pd.Series,
    low: pd.Series,
    name: str,
    earnings: pd.DataFrame | None,
    ticker: str,
) -> dict[str, None | str | pd.Series | pd.DataFrame]:
    """
    Compute the derived series shared by all data providers.

    :param closing: pd.Series, daily (adjusted) closing prices
    :param low: pd.Series, daily low prices
    :param name: str, display name of the asset
    :param earnings: pd.DataFrame | None, earnings dates as index (if available)
    :param ticker: str, ticker symbol (for error messages)
    :return: dict, contains name, stock closing price, ann. vol., 30-day vol.,
                   50-day MA, 200-day MA, earnings dates (if available)
    """
    if len(closing) < constants.min_history:
        raise ValueError(
            f"Ticker {ticker} has only {len(closing)} trading days of price history,"
            f" but at least {constants.min_history} (about one year) are required."
        )
    # Slice the data to (at most) the past five years, to reduce computation time
    starting_date = closing.index[-min(len(closing), constants.five_years)]
    # Calculate the moving averages
    ma50 = closing.rolling(window=50).mean().dropna()
    ma200 = closing.rolling(window=200).mean().dropna()
    # Compute the 30-day volatility (VIX for S&P) and the annualized volatility
    vix = empirical_annualized_volatility(closing, window=30)
    ann_vol = empirical_annualized_volatility(closing)
    # Create a dictionary with the last five years of data (except for price)
    return {
        "name": name,
        "price": closing,
        "low": low,
        "ann_volatility": ann_vol.loc[starting_date:],
        "30_d_volatility_vix": vix.loc[starting_date:],
        "ma50": ma50.loc[starting_date:],
        "ma200": ma200.loc[starting_date:],
        "earnings": earnings,
    }


def fit_prophet_model(price: pd.Series, periods: int) -> pd.DataFrame:
    # define and fit the Prophet model to the price time series data
    model = Prophet(interval_width=0.95)
    model.fit(pd.DataFrame({"ds": price.index.tz_localize(None), "y": price.values}))
    # create a future dataframe and forecast the given period
    future = model.make_future_dataframe(periods=periods)
    forecast = model.predict(future)[["ds", "yhat", "yhat_lower", "yhat_upper"]]
    # add the exchange's own timezone back to the "ds" column (if the index had one)
    if price.index.tz is not None:
        forecast["ds"] = forecast["ds"].dt.tz_localize(price.index.tz)

    return forecast


@st.cache_data(ttl=1800, show_spinner=False)
def get_prophet_forecast(price: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Fit two Prophet models to the price data for different lookback windows
    and forecast the next days of price development.

    :param price: The price data to fit the Prophet models to.
    :return: tuple, two forecast dataframes
    """
    current_forecast = fit_prophet_model(price, 10)
    previous_forecast = fit_prophet_model(price[:-5], 15)

    return current_forecast, previous_forecast


# define yfinance functions
def fetch_earnings_dates(lazy_dict: yfinance.Ticker) -> pd.DataFrame | None:
    # earnings dates are optional decoration (indices, crypto, FX have none),
    # so any provider error should never break the whole page
    try:
        earnings = lazy_dict.get_earnings_dates()
    except Exception:
        return None
    if earnings is None or earnings.empty:
        return None
    return earnings


def fetch_display_name(lazy_dict: yfinance.Ticker, ticker: str) -> str:
    # not every symbol provides a "longName" (and .info can fail entirely)
    try:
        info = lazy_dict.info or {}
    except Exception:
        info = {}
    return info.get("longName") or info.get("shortName") or ticker.upper()


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_ticker_data(ticker: str) -> dict[str, None | str | pd.Series | pd.DataFrame]:
    """
    Fetch the stock data from Yahoo Finance API via yfinance, cache it for one hour
    and calculate the 50-day and 200-day moving average (MA).

    :param ticker: str, ticker symbol of the stock
    :return: dict, contains name, stock closing price, ann. vol., 30-day vol.,
                   50-day MA, 200-day MA, earnings dates (if available)
    """
    # Fetch the stock price data from Yahoo Finance API via yfinance
    lazy_dict = yfinance.Ticker(ticker)

    # Pick the relevant data
    data = lazy_dict.history(period="6y", interval="1d", auto_adjust=True)
    if data.empty:
        raise ValueError(f"Ticker {ticker} not found. Please check the ticker symbol.")

    # Collect closing and daily low prices (forward-fill, drop other missing values)
    closing = data["Close"].ffill().dropna()
    low = data["Low"].ffill().dropna()

    return build_ticker_result(
        closing,
        low,
        name=fetch_display_name(lazy_dict, ticker),
        earnings=fetch_earnings_dates(lazy_dict),
        ticker=ticker,
    )


@st.cache_data(ttl=3600 * 23.75, show_spinner=False)
def download_universe() -> pd.DataFrame:
    """
    Download the data for all (available) symbols in the universe and cache data for
    one day minus 15 minutes overlap.

    :return: pd.DataFrame, stock data for all symbols in the universe
    """
    symbols = read_symbols()

    # download the data for all (available) symbols in the universe
    # takes about 3 minutes for around 1000 symbols
    # auto_adjust=True: "Close" is the split/dividend adjusted close price
    download = yfinance.download(
        symbols, period="3mo", interval="1d", auto_adjust=True, progress=False
    )

    return clean_universe(download)


def clean_universe(download: pd.DataFrame) -> pd.DataFrame:
    """
    Fill short gaps along the time axis and drop tickers with incomplete data.

    :param download: pd.DataFrame, yfinance download with (field, ticker) columns
    :return: pd.DataFrame, only tickers with complete data for every field
    """
    # fill missing values with preceding days (at most three) and then with subsequent
    # days (at most three) e.g. to cover for country-specific public holidays.
    # NOTE: this must run along the time axis (axis=0) - filling along axis=1 would
    # copy prices from a neighbouring ticker's column into gaps of another ticker
    download = download.ffill(limit=3).bfill(limit=3)
    # drop every ticker that is still incomplete in any field (e.g. delisted symbols)
    complete = download.notna().all(axis=0).groupby(level=1).all()
    keep = complete.index[complete]
    return download.loc[:, download.columns.get_level_values(1).isin(keep)]
