"""
Optional Finnhub data provider (https://finnhub.io), an alternative to the default
yfinance provider. Enable it with VOL_DECAY_DATA_PROVIDER=finnhub and FINNHUB_API_KEY
(environment, local .env file or Streamlit secrets) after installing
the "finnhub" extra (uv sync --extra finnhub).

Note that Finnhub's free plan does not include historical daily candles, which the app
needs - this provider requires a paid plan.

"""

import time
from datetime import date, datetime, timedelta

import pandas as pd
import streamlit as st

from vol_decay.utils.data_and_forecast import (
    build_ticker_result,
    clean_universe,
    get_setting,
    read_symbols,
)

# Finnhub allows 60 API calls per minute
FINNHUB_SECONDS_PER_CALL = 1.05


def get_api_key() -> str:
    """Return the Finnhub API key or raise a readable error if it is missing."""
    api_key = get_setting("FINNHUB_API_KEY")
    if not api_key:
        raise ValueError(
            "Finnhub API key missing. Set FINNHUB_API_KEY in .env or Streamlit secrets."
        )
    return api_key


def finnhub_client():
    """Create a Finnhub client (the finnhub-python package is imported lazily)."""
    try:
        import finnhub
    except ImportError as err:
        raise ValueError(
            "The Finnhub provider needs the finnhub-python package"
            " (uv sync --extra finnhub)."
        ) from err
    return finnhub.Client(api_key=get_api_key())


def is_finnhub_access_error(err: Exception) -> bool:
    # HTTP 403: the endpoint is not part of the current Finnhub plan
    return getattr(err, "status_code", None) == 403


def fetch_candles_finnhub(
    client, symbol: str, start: datetime, end: datetime
) -> pd.DataFrame:
    """
    Fetch daily candles from Finnhub (requires a paid plan).

    :return: pd.DataFrame, columns Open, High, Low, Close, Volume (empty if no data)
    """
    try:
        response = client.stock_candles(
            symbol, "D", int(start.timestamp()), int(end.timestamp())
        )
    except Exception as err:
        if is_finnhub_access_error(err):
            raise ValueError(
                "Your Finnhub plan does not include historical daily candles (a paid"
                " feature). Use the yfinance data provider instead."
            ) from err
        raise
    # status "no_data" is returned for unknown symbols or empty ranges
    if not response or response.get("s") != "ok" or not response.get("t"):
        return pd.DataFrame()
    index = pd.to_datetime(response["t"], unit="s", utc=True).normalize()
    return pd.DataFrame(
        {
            "Open": response["o"],
            "High": response["h"],
            "Low": response["l"],
            "Close": response["c"],
            "Volume": response["v"],
        },
        index=index,
    )


def fetch_earnings_dates_finnhub(client, symbol: str) -> pd.DataFrame | None:
    """
    Fetch past and upcoming earnings dates (past year and next 90 days), shaped like
    yfinance's get_earnings_dates(): dates as index and a "Reported EPS" column.
    """
    today = date.today()
    try:
        calendar = client.earnings_calendar(
            _from=(today - timedelta(days=365)).isoformat(),
            to=(today + timedelta(days=90)).isoformat(),
            symbol=symbol,
        ).get("earningsCalendar", [])
    except Exception:
        # earnings dates are optional decoration
        return None
    if not calendar:
        return None
    earnings = pd.DataFrame(calendar)
    index = pd.DatetimeIndex(pd.to_datetime(earnings["date"]), name="Earnings Date")
    return pd.DataFrame(
        {
            "EPS Estimate": earnings.get("epsEstimate").to_numpy(),
            "Reported EPS": earnings.get("epsActual").to_numpy(),
        },
        index=index.tz_localize("America/New_York"),
    ).sort_index()


def fetch_display_name_finnhub(client, symbol: str) -> str:
    try:
        return client.company_profile2(symbol=symbol).get("name") or symbol
    except Exception:
        return symbol


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_ticker_data_finnhub(
    ticker: str,
) -> dict[str, None | str | pd.Series | pd.DataFrame]:
    """
    Fetch the stock data from Finnhub, cache it for one hour and compute the same
    derived series as fetch_ticker_data. Requires a Finnhub plan with candles.

    :param ticker: str, ticker symbol of the stock
    :return: dict, see build_ticker_result
    """
    symbol = ticker.strip().upper()
    client = finnhub_client()
    end = datetime.now()
    data = fetch_candles_finnhub(client, symbol, end - timedelta(days=6 * 365), end)
    if data.empty:
        raise ValueError(f"Ticker {symbol} not found. Please check the ticker symbol.")

    return build_ticker_result(
        data["Close"].ffill().dropna(),
        data["Low"].ffill().dropna(),
        name=fetch_display_name_finnhub(client, symbol),
        earnings=fetch_earnings_dates_finnhub(client, symbol),
        ticker=symbol,
    )


@st.cache_data(ttl=3600 * 23.75, show_spinner=False)
def download_universe_finnhub() -> pd.DataFrame:
    """
    Download three months of daily candles for every symbol in the universe from
    Finnhub. One call per symbol at <= 60 calls per minute, so ~1000 symbols take
    about 20 minutes. Cached for one day minus 15 minutes overlap.

    :return: pd.DataFrame, (field, ticker) columns like yfinance.download
    """
    client = finnhub_client()
    end = datetime.now()
    start = end - timedelta(days=92)

    frames = {}
    for i, symbol in enumerate(read_symbols()):
        if i > 0:
            time.sleep(FINNHUB_SECONDS_PER_CALL)  # respect the rate limit
        try:
            candles = fetch_candles_finnhub(client, symbol, start, end)
        except ValueError:
            # missing plan access affects every symbol - stop right away
            raise
        except Exception:
            continue  # skip symbols that fail for other reasons
        if not candles.empty:
            frames[symbol] = candles

    if not frames:
        raise ValueError("Finnhub returned no data for the stock universe.")
    universe = pd.concat(frames, axis=1).swaplevel(axis=1).sort_index(axis=1)
    return clean_universe(universe)
