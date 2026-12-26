"""
Define the calculations for the investments page: ticker data and risk metrics, the
derivatives backtest and the median return grid. The corresponding figures are defined
in vol_decay.investment_plots.

"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import streamlit as st
from numpy.lib.stride_tricks import sliding_window_view

from vol_decay import constants
from vol_decay.utils.data_and_forecast import get_prophet_forecast, load_ticker_data
from vol_decay.utils.kelly_calculations import kelly_crit, kelly_leverage
from vol_decay.utils.simple_leveraged_products import (
    SimplifiedFactor,
    SimplifiedKnockout,
)
from vol_decay.utils.utils import apply_capital_gains_tax

# default grids for the median return heatmaps
HEATMAP_LEVERAGES = tuple(float(lev) for lev in range(1, 21))
HEATMAP_HOLDING_PERIODS = tuple(int(hp) for hp in np.linspace(5, 200, 14))


@dataclass(frozen=True)
class TradeStatistics:
    """Aggregated results of the completed trades in one product."""

    win_ratio: float  # share of profitable trades in percent
    reward: float  # average win relative to the average loss

    @classmethod
    def from_returns(cls, returns: np.ndarray) -> "TradeStatistics":
        wins, losses = returns[returns > 0], returns[returns <= 0]
        avg_win = wins.mean() if wins.size else 0.0
        avg_loss = losses.mean() if losses.size else 0.0
        return cls(
            win_ratio=wins.size / max(returns.size, 1) * 100,
            reward=avg_win / max(abs(avg_loss), 0.001),
        )


@dataclass(frozen=True)
class DerivativesData:
    """Backtest of one trade per Kelly leverage signal, all returns in percent."""

    name: str
    price: pd.Series
    earnings: pd.Series | None  # earnings dates as index, None e.g. for indices
    kelly_lev: pd.Series
    dates_iloc: np.ndarray  # (n_trades,) positions of the buy dates in price
    returns_1x: np.ndarray  # (n_trades,), or a single 0 without any signals
    returns_lev: np.ndarray
    returns_ko: np.ndarray
    n_completed: int  # trades held for the full holding period
    stats_factor: TradeStatistics
    stats_knockout: TradeStatistics


@dataclass(frozen=True)
class MedianReturnGrid:
    """Median return in percent of the completed trades (NaN if there are none)."""

    name: str
    holding_periods: tuple[int, ...]
    leverages: tuple[float, ...]
    returns_1x: np.ndarray  # (n_holding_periods,)
    returns_lev: np.ndarray  # (n_leverages, n_holding_periods)
    returns_ko: np.ndarray  # (n_leverages, n_holding_periods)
    n_trades: np.ndarray  # (n_holding_periods,)


class InvestmentData:
    def __init__(self, ticker: str, risk_free_rate_for_ticker: float) -> None:
        # define the ticker and fetch the data
        self.ticker = ticker
        self.risk_free_rate_for_ticker = risk_free_rate_for_ticker
        self.result_dict = load_ticker_data(ticker)
        # compute more specific and re-used data
        self.price = self.result_dict["price"].tail(constants.five_years)
        self.low = self.result_dict["low"].tail(constants.five_years)
        self.pct_change = self.price.pct_change().dropna()
        self.pct_change_low = (
            (self.low - self.price.shift(1)) / self.price.shift(1)
        ).dropna()[self.pct_change.index]
        # get earnings if available (None e.g. for indices); only the dates are used
        earnings = self.result_dict["earnings"]
        self.earnings = (
            pd.Series(index=earnings.index, dtype="float64")
            if earnings is not None and len(earnings.index) > 0
            else None
        )

    def get_forecast(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        return get_prophet_forecast(self.price)

    def get_kelly_leverage(self, time_window: int) -> pd.Series:
        return kelly_leverage(
            self.pct_change, self.risk_free_rate_for_ticker, time_window=time_window
        ).tail(constants.five_years)

    def get_par(self) -> tuple[float, float]:
        # calculate the Percentage at Risk (PaR) in unlikely events (worst 1% and 5%)
        par_5 = np.percentile(self.pct_change.dropna(), 5)
        par_1 = np.percentile(self.pct_change.dropna(), 1)
        par_5_low = np.percentile(self.pct_change_low.dropna(), 5)
        par_1_low = np.percentile(self.pct_change_low.dropna(), 1)
        return min(par_5, par_5_low), min(par_1, par_1_low)


def get_ticker_metrics(
    ticker: str, risk_free_rate_for_ticker: float
) -> dict[str, float]:
    """
    Compute the headline risk metrics of a ticker.

    :param ticker: str, ticker symbol
    :param risk_free_rate_for_ticker: float, yearly risk free rate in percent
    :return: dict, Kelly leverage factor, leverage for 20% annualized volatility and
             the worst 1% / 5% daily returns (PaR, in percent) of the past five years
    """
    ticker_data = InvestmentData(ticker, risk_free_rate_for_ticker)
    result_dict = ticker_data.result_dict
    # calculate the Kelly Criterion with the maximum of the two volatility estimates
    average_vol_30d = result_dict["30_d_volatility_vix"].iloc[-52:].mean()
    average_daily_return = (
        ticker_data.pct_change.iloc[-constants.five_years :].mean() * 100
    )
    max_vol = max(result_dict["ann_volatility"].iloc[-1], average_vol_30d)
    kelly = kelly_crit(
        average_daily_return * constants.trading_days + constants.kelly_safety_return,
        risk_free_rate_for_ticker,
        max_vol + constants.kelly_safety_vol,
    )
    # calculate the leverage factor for 20% volatility
    lev_20 = 20 / result_dict["ann_volatility"].iloc[-1]
    # calculate the Percentage at Risk (PaR), converted from fractions to percent
    par_5, par_1 = ticker_data.get_par()

    return {
        "kelly": float(kelly),
        "lev_20": float(lev_20),
        "par_1": float(par_1 * 100),
        "par_5": float(par_5 * 100),
    }


def simulate_trade_returns(
    ticker_data: InvestmentData,
    dates_iloc: np.ndarray,
    holding_period: int,
    leverage: float,
    factor: SimplifiedFactor,
    knockout: SimplifiedKnockout,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Simulate one trade per signal date in the underlying, a factor and a knockout
    product, each held for holding_period trading days. Trades that started within
    the last holding period are still open and only run until the last day.

    :return: tuple, (n_trades,) total returns in percent (underlying, factor, knockout)
    """
    pct_change = ticker_data.pct_change.to_numpy()
    pct_change_low = ticker_data.pct_change_low.to_numpy()
    price, low = ticker_data.price.to_numpy(), ticker_data.low.to_numpy()

    dates_iloc = np.asarray(dates_iloc, dtype=int)
    returns_1x, returns_lev, returns_ko = (np.empty(len(dates_iloc)) for _ in range(3))
    # completed trades share one window length, open trades each have their own
    completed = dates_iloc + holding_period <= len(pct_change)
    groups = [(completed, holding_period)] + [
        (dates_iloc == date, len(pct_change) - date) for date in dates_iloc[~completed]
    ]
    for rows, n_days in groups:
        if not rows.any():
            continue
        dates = dates_iloc[rows]
        # pct_change[date] is the move from price[date] to price[date + 1], so all
        # products are bought at the close of price[date]
        windows = sliding_window_view(pct_change, n_days)[dates]
        returns_1x[rows] = (np.prod(1 + windows, axis=1) - 1) * 100
        returns_lev[rows] = factor.total_returns(
            windows, sliding_window_view(pct_change_low, n_days)[dates], leverage
        )
        returns_ko[rows] = knockout.total_returns(
            sliding_window_view(price, n_days + 1)[dates],
            sliding_window_view(low, n_days + 1)[dates],
            leverage,
        )
    return returns_1x, returns_lev, returns_ko


@st.cache_data(ttl=1800, show_spinner=False)
def get_derivatives_data(
    ticker: str,
    risk_free_rate_for_ticker: float,
    leverage: float,
    expenses: float,
    rel_transact_costs: float,
    time_window: int,
    holding_period: int,
    leverage_signal: float,
    include_tax: bool,
) -> DerivativesData:
    """
    Backtest buying a factor and a knockout whenever the Kelly leverage exceeds
    leverage_signal, holding each of them for holding_period trading days.
    """
    ticker_data = InvestmentData(ticker, risk_free_rate_for_ticker)
    kelly_lev = ticker_data.get_kelly_leverage(time_window)
    dates_iloc = np.where(kelly_lev > leverage_signal)[0]
    # trades whose holding period has not ended yet are still shown in the plots,
    # but excluded from the aggregated statistics (win ratio, reward)
    completed = dates_iloc + holding_period <= len(ticker_data.pct_change)

    if dates_iloc.size == 0:
        # set to 0 if no signals
        returns_1x, returns_lev, returns_ko = (np.zeros(1) for _ in range(3))
        closed_lev = closed_ko = np.zeros(0)
    else:
        returns_1x, returns_lev, returns_ko = simulate_trade_returns(
            ticker_data,
            dates_iloc,
            holding_period,
            leverage,
            SimplifiedFactor(expenses, rel_transact_costs, holding_period),
            SimplifiedKnockout(expenses, rel_transact_costs, holding_period),
        )
        if include_tax:
            # tax on profits only
            returns_lev = apply_capital_gains_tax(returns_lev)
            returns_ko = apply_capital_gains_tax(returns_ko)
        if np.isnan(returns_lev).any() or np.isnan(returns_ko).any():
            raise ValueError("returns contains NaN values")
        closed_lev, closed_ko = returns_lev[completed], returns_ko[completed]

    return DerivativesData(
        name=ticker_data.result_dict["name"],
        price=ticker_data.price,
        earnings=ticker_data.earnings,
        kelly_lev=kelly_lev,
        dates_iloc=dates_iloc,
        returns_1x=returns_1x,
        returns_lev=returns_lev,
        returns_ko=returns_ko,
        n_completed=int(completed.sum()),
        stats_factor=TradeStatistics.from_returns(closed_lev),
        stats_knockout=TradeStatistics.from_returns(closed_ko),
    )


@st.cache_data(ttl=1800, show_spinner=False)
def compute_median_return_grid(
    ticker: str,
    risk_free_rate_for_ticker: float,
    expenses: float,
    rel_transact_costs: float,
    time_window: int,
    leverage_signal: float,
    include_tax: bool,
    holding_periods: tuple[int, ...] = HEATMAP_HOLDING_PERIODS,
    leverages: tuple[float, ...] = HEATMAP_LEVERAGES,
) -> MedianReturnGrid:
    """
    Median trade return of the underlying, factors and knockouts for every
    combination of holding period and leverage. Uses the same trade simulation as
    get_derivatives_data, but only completed trades.
    """
    ticker_data = InvestmentData(ticker, risk_free_rate_for_ticker)
    kelly_lev = ticker_data.get_kelly_leverage(time_window)
    signal_dates = np.where(kelly_lev > leverage_signal)[0]
    n_days = len(ticker_data.pct_change)

    returns_1x = np.full(len(holding_periods), np.nan)
    returns_lev = np.full((len(leverages), len(holding_periods)), np.nan)
    returns_ko = np.full((len(leverages), len(holding_periods)), np.nan)
    n_trades = np.zeros(len(holding_periods), dtype=int)
    for j, holding_period in enumerate(holding_periods):
        # only trades whose holding period has already ended
        dates = signal_dates[signal_dates + holding_period <= n_days]
        n_trades[j] = len(dates)
        if n_trades[j] == 0:
            continue
        factor = SimplifiedFactor(expenses, rel_transact_costs, holding_period)
        knockout = SimplifiedKnockout(expenses, rel_transact_costs, holding_period)
        for i, leverage in enumerate(leverages):
            r_1x, r_lev, r_ko = simulate_trade_returns(
                ticker_data, dates, holding_period, float(leverage), factor, knockout
            )
            if include_tax:
                r_lev = apply_capital_gains_tax(r_lev)
                r_ko = apply_capital_gains_tax(r_ko)
            returns_lev[i, j] = np.median(r_lev)
            returns_ko[i, j] = np.median(r_ko)
        # the underlying does not depend on the leverage
        returns_1x[j] = np.median(r_1x)

    return MedianReturnGrid(
        name=ticker_data.result_dict["name"],
        holding_periods=holding_periods,
        leverages=leverages,
        returns_1x=returns_1x,
        returns_lev=returns_lev,
        returns_ko=returns_ko,
        n_trades=n_trades,
    )
