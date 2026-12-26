"""
Define the functions to update the plots for the investments page.

"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from numpy.lib.stride_tricks import sliding_window_view
from plotly.subplots import make_subplots

from vol_decay import constants
from vol_decay.utils.data_and_forecast import get_prophet_forecast, load_ticker_data
from vol_decay.utils.kelly_calculations import kelly_crit, kelly_leverage
from vol_decay.utils.simple_leveraged_products import (
    SimplifiedFactor,
    SimplifiedKnockout,
)
from vol_decay.utils.utils import (
    apply_capital_gains_tax,
    plot_earnings_dates,
    xaxis_slider,
)

# define colours, loosely related to the streamlit default colours
# https://discuss.streamlit.io/t/access-streamlit-default-color-palette/35737
ST_BLUE = "#83c9ff"
ST_DARK_BLUE = "#0068c9"
ST_DARKER_BLUE = "#0054a3"
ST_RED = "#ff2b2b"
ST_GREEN = "#21c354"

# default grids for the median return heatmaps
HEATMAP_LEVERAGES = tuple(float(lev) for lev in range(1, 21))
HEATMAP_HOLDING_PERIODS = tuple(int(hp) for hp in np.linspace(5, 200, 14))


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


def forecast_band_plot(
    fig: go.Figure, forecast: pd.DataFrame, color: str, name: str
) -> go.Figure:
    # add lower bound of forecast
    fig.add_trace(
        go.Scatter(
            x=forecast["ds"],
            y=forecast["yhat_lower"],
            mode="lines",
            name="CI Lower Bound",
            line=dict(color=color),
            opacity=0.5,
            visible="legendonly",
            showlegend=False,
            legendgroup=name,
        )
    )
    # add upper bound of forecast
    fig.add_trace(
        go.Scatter(
            x=forecast["ds"],
            y=forecast["yhat_upper"],
            mode="lines",
            name="CI Upper Bound",
            line=dict(color=color),
            fill="tonexty",
            opacity=0.5,
            visible="legendonly",
            showlegend=False,
            legendgroup=name,
        )
    )
    # add forecast
    fig.add_trace(
        go.Scatter(
            x=forecast["ds"],
            y=forecast["yhat"],
            mode="lines",
            name=name,
            visible="legendonly",
            line=dict(color=color),
            legendgroup=name,
        )
    )

    return fig


# define the ticker price data plot
def update_ticker_plot(ticker: str, risk_free_rate_for_ticker: float) -> go.Figure:
    # create the plotly figure
    fig = go.Figure()
    # get data
    ticker_data = InvestmentData(ticker, risk_free_rate_for_ticker)
    # get prophet forecast
    forecast_current, forecast_old = ticker_data.get_forecast()

    # add price line
    fig.add_trace(
        go.Scatter(
            x=ticker_data.price.index,
            y=ticker_data.price,
            mode="lines",
            name="Closing Price",
            line=dict(color=ST_BLUE),
        )
    )
    # add forecast with uncertainty bands
    fig = forecast_band_plot(fig, forecast_current, ST_DARKER_BLUE, "Current Forecast")
    fig = forecast_band_plot(fig, forecast_old, ST_DARK_BLUE, "Previous Forecast")
    # add 50-day moving average
    fig.add_trace(
        go.Scatter(
            x=ticker_data.result_dict["ma50"].index,
            y=ticker_data.result_dict["ma50"],
            name="50 Day MA",
            line=dict(color=ST_DARK_BLUE, dash="dash"),
        )
    )
    # add 200-day moving average
    fig.add_trace(
        go.Scatter(
            x=ticker_data.result_dict["ma200"].index,
            y=ticker_data.result_dict["ma200"],
            name="200 Day MA",
            line=dict(color=ST_DARKER_BLUE, dash="dot"),
        )
    )
    # add annualized volatility
    fig.add_trace(
        go.Scatter(
            x=ticker_data.result_dict["ann_volatility"].index,
            y=ticker_data.result_dict["ann_volatility"],
            mode="lines",
            name="Annualized Volatility",
            yaxis="y2",
            line=dict(color=ST_RED),
        )
    )
    # add 30-d volatility (VIX for S&P)
    fig.add_trace(
        go.Scatter(
            x=ticker_data.result_dict["30_d_volatility_vix"].index,
            y=ticker_data.result_dict["30_d_volatility_vix"],
            mode="lines",
            name="30 Day Volatility Estimate",
            yaxis="y2",
            visible="legendonly",
            line=dict(color=ST_RED, dash="dot"),
        )
    )
    # add daily percentage change
    fig.add_trace(
        go.Scatter(
            x=ticker_data.price.index,
            y=ticker_data.pct_change * 100,
            mode="lines",
            name="Daily Returns",
            yaxis="y3",
            visible="legendonly",
            line=dict(color=ST_GREEN),
        )
    )
    if ticker_data.earnings is not None:
        # add earnings dates
        fig = plot_earnings_dates(ticker_data.earnings, ticker_data.price, fig)

    # update layout
    fig.update_layout(
        title="<span style='font-size: 24px;'>Current Price and"
        + f" Volatility of {ticker_data.result_dict['name']}</span>",
        hovermode="x unified",
        yaxis=dict(
            title="Closing Prices",
            title_font=dict(color=ST_BLUE),
            hoverformat=".2f",
            fixedrange=False,
        ),
        yaxis2=dict(
            title="Annualized Volatility [%]",
            side="right",
            overlaying="y",
            title_font=dict(color=ST_RED),
            hoverformat=".2f",
            fixedrange=False,
        ),
        yaxis3=dict(
            title="Daily Returns [%]",
            side="right",
            overlaying="y",
            position=0.96,
            title_font=dict(color=ST_GREEN),
            hoverformat=".2f",
            fixedrange=False,
        ),
        xaxis=xaxis_slider(ticker_data.price),
    )
    # update x width
    fig.update_xaxes(
        domain=[0.0, 0.89],
    )

    return fig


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
) -> dict[str, pd.Series | list | float]:
    # get data of the underlying
    ticker_data = InvestmentData(ticker, risk_free_rate_for_ticker)

    # define the data dictionary
    data_dict = {
        "name": ticker_data.result_dict["name"],
        "price": ticker_data.price,
        "earnings": ticker_data.earnings,
    }

    # how have derivatives with kelly criterion > leverage_signal performed in the
    # past? show results of fixed length holding_period day intervals
    kelly_lev = ticker_data.get_kelly_leverage(time_window)
    dates_iloc = np.where(kelly_lev > leverage_signal)[0]
    # trades whose holding period has not ended yet are still shown in the plots,
    # but excluded from the aggregated statistics (win ratio, reward)
    completed = dates_iloc + holding_period <= len(ticker_data.pct_change)
    data_dict["kelly_lev"] = kelly_lev
    data_dict["dates_iloc"] = dates_iloc
    data_dict["n_completed"] = int(completed.sum())

    if dates_iloc.size == 0:
        # set to 0 if no signals
        returns_1x, returns_lev, returns_ko = (np.zeros(1) for _ in range(3))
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

    data_dict["returns_1x"] = returns_1x
    data_dict["returns_lev"] = returns_lev
    data_dict["returns_ko"] = returns_ko

    # win ratios and average risk vs. reward, only over completed trades
    for key, returns in (("ko", returns_ko), ("f", returns_lev)):
        closed = returns[completed] if dates_iloc.size else np.zeros(0)
        wins, losses = closed[closed > 0], closed[closed <= 0]
        avg_win = wins.mean() if wins.size else 0.0
        avg_loss = losses.mean() if losses.size else 0.0
        data_dict[f"win_ratio_{key}"] = wins.size / max(closed.size, 1) * 100
        data_dict[f"reward_{key}"] = avg_win / max(abs(avg_loss), 0.001)

    # highlight the better product of every trade
    opacities_lev = np.where(returns_lev <= returns_ko, 0.3, 1.0)
    opacities_ko = np.where(returns_ko < returns_lev, 0.3, 1.0)

    # add opacities to the return dictionary
    data_dict["opacities_lev"] = opacities_lev
    data_dict["opacities_ko"] = opacities_ko

    return data_dict


# define the past leverage and knock out returns plot
def update_derivatives_performance_plot(
    data_dict: dict[str, pd.Series | list | float],
    leverage: float,
    holding_period: int,
    leverage_signal: float,
) -> go.Figure:
    # create the plotly figure
    fig = go.Figure()

    # unpack the data dictionary
    name = data_dict["name"]
    price = data_dict["price"]
    earnings = data_dict["earnings"]
    kelly_lev = data_dict["kelly_lev"]
    dates_iloc = data_dict["dates_iloc"]
    returns_1x = data_dict["returns_1x"]
    returns_lev = data_dict["returns_lev"]
    returns_ko = data_dict["returns_ko"]
    opacities_lev = data_dict["opacities_lev"]
    opacities_ko = data_dict["opacities_ko"]

    # get prophet forecast
    forecast_current, forecast_old = get_prophet_forecast(price)

    # add price line
    fig.add_trace(
        go.Scatter(
            x=price.index,
            y=price,
            mode="lines",
            name="Closing Price",
            line=dict(color=ST_BLUE),
        )
    )
    # add forecast with uncertainty bands
    fig = forecast_band_plot(fig, forecast_current, ST_DARKER_BLUE, "Current Forecast")
    fig = forecast_band_plot(fig, forecast_old, ST_DARK_BLUE, "Previous Forecast")
    # add unleveraged returns
    fig.add_trace(
        go.Scatter(
            x=price.index[dates_iloc],
            y=returns_1x,
            mode="markers",
            name="Underlying",
            yaxis="y2",
            marker=dict(color=ST_GREEN, symbol="circle"),
        )
    )
    # add leveraged factor returns
    fig.add_trace(
        go.Scatter(
            x=price.index[dates_iloc],
            y=returns_lev,
            mode="markers",
            name=f"{leverage}x Factor",
            yaxis="y2",
            marker=dict(
                color=ST_DARK_BLUE, symbol="triangle-up", opacity=opacities_lev
            ),
        )
    )
    # add knockout returns
    fig.add_trace(
        go.Scatter(
            x=price.index[dates_iloc],
            y=returns_ko,
            mode="markers",
            name=f"{leverage}x Knockout",
            yaxis="y2",
            marker=dict(color=ST_DARKER_BLUE, symbol="square", opacity=opacities_ko),
        )
    )
    # add zero line
    fig.add_shape(
        type="line",
        xref="x",
        yref="y2",
        x0=price.index[0],
        y0=0,
        x1=price.index[-1],
        y1=0,
        line=dict(
            color=ST_DARKER_BLUE,
            width=2,
            dash="dash",
        ),
    )
    # add past holding_period day cut-off line
    fig.add_shape(
        type="line",
        xref="x",
        yref="y2",
        x0=price.index[-holding_period],
        y0=min(min(returns_1x), min(returns_lev), min(returns_ko)),
        x1=price.index[-holding_period],
        y1=max(max(returns_1x), max(returns_lev), max(returns_ko)),
        line=dict(
            color=ST_DARKER_BLUE,
            width=2,
            dash="dash",
        ),
    )
    # add leverage factor
    fig.add_trace(
        go.Scatter(
            x=kelly_lev.index,
            y=kelly_lev,
            mode="lines",
            name="Kelly Leverage Factor",
            yaxis="y3",
            line=dict(color=ST_RED),
            visible="legendonly",
            legendgroup="group1",
        )
    )
    # add typical leverage cutoff
    fig.add_trace(
        go.Scatter(
            x=[kelly_lev.index.min(), kelly_lev.index.max()],
            y=[leverage_signal, leverage_signal],
            mode="lines",
            yaxis="y3",
            line=dict(color=ST_RED, dash="dash"),
            visible="legendonly",
            legendgroup="group1",
            showlegend=False,
        )
    )
    if earnings is not None:
        # add earnings dates
        fig = plot_earnings_dates(earnings, price, fig)

    # update layout
    fig.update_layout(
        title=f"<span style='font-size: 24px;'>{name} Derivative Performance</span><br>"
        + "<span style='font-size: 16px;'>Given a Rolling Kelly Leverage Factor of"
        + f" {leverage_signal} as Signal - Amount of Signals in the Past"
        + f" {constants.five_years} Trading Days: {len(dates_iloc)}</span>",
        hovermode="x unified",
        yaxis=dict(
            title="Closing Prices",
            title_font=dict(color=ST_BLUE),
            hoverformat=".2f",
            fixedrange=False,
        ),
        yaxis2=dict(
            title=f"Returns @ Buy Date + {holding_period} Days [%]",
            side="right",
            overlaying="y",
            title_font=dict(color=ST_DARK_BLUE),
            hoverformat=".2f",
            fixedrange=False,
        ),
        yaxis3=dict(
            title="Proposed Leverage Factor",
            side="right",
            overlaying="y",
            position=0.96,
            title_font=dict(color=ST_RED),
            hoverformat=".2f",
            fixedrange=False,
        ),
        xaxis=xaxis_slider(price),
    )
    # update x width
    fig.update_xaxes(
        domain=[0.0, 0.89],
    )

    return fig


def update_derivates_calibration_plot(
    data_dict: dict[str, pd.Series | list | float], leverage: float, holding_period: int
) -> go.Figure:
    # create the plotly figure
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True)

    # unpack the data dictionary
    name = data_dict["name"]
    returns_1x = data_dict["returns_1x"]
    returns_lev = data_dict["returns_lev"]
    returns_ko = data_dict["returns_ko"]
    opacities_lev = data_dict["opacities_lev"]
    opacities_ko = data_dict["opacities_ko"]

    # add violin plots to the first subplot
    fig.add_trace(
        go.Violin(
            y=returns_lev,
            name=f"{leverage}x Factor",
            box_visible=True,
            line_color=ST_DARK_BLUE,
            side="negative",
            points="all",
            pointpos=0.4,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Violin(
            y=returns_ko,
            name=f"{leverage}x Knockout",
            box_visible=True,
            line_color=ST_DARKER_BLUE,
            side="negative",
            points="all",
            pointpos=0.4,
        ),
        row=1,
        col=1,
    )

    # add calibration plot to the second subplot
    fig.add_trace(
        go.Scatter(
            x=returns_1x,
            y=returns_lev,
            mode="markers",
            name=f"{leverage}x Factor",
            marker=dict(
                color=ST_DARK_BLUE, symbol="triangle-up", opacity=opacities_lev
            ),
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=returns_1x,
            y=returns_ko,
            mode="markers",
            name=f"{leverage}x Knockout",
            marker=dict(color=ST_DARKER_BLUE, symbol="square", opacity=opacities_ko),
        ),
        row=1,
        col=2,
    )
    # add derivatives zero return line
    y_lower_cutoff = min(min(returns_lev), min(returns_ko)) - 5
    y_upper_cutoff = max(max(returns_lev), max(returns_ko)) + 5
    fig.add_shape(
        type="line",
        xref="x",
        yref="y",
        x0=0,
        y0=y_lower_cutoff,
        x1=0,
        y1=y_upper_cutoff,
        line=dict(
            color=ST_GREEN,
            width=2,
            dash="dash",
        ),
        row=1,
        col=2,
    )
    # add underlying zero returns line
    fig.add_shape(
        type="line",
        xref="x",
        yref="y",
        x0=min(returns_1x),
        y0=0,
        x1=max(returns_1x),
        y1=0,
        line=dict(
            color=ST_DARKER_BLUE,
            width=2,
            dash="dash",
        ),
        row=1,
        col=2,
    )

    fig.update_xaxes(
        title="Underlying Returns [%]",
        title_font=dict(color=ST_GREEN),
        hoverformat=".2f",
        row=1,
        col=2,
    )

    fig.update_layout(
        title=f"<span style='font-size: 24px;'>{name} Derivative Performance Calibration</span><br>"
        + "<span style='font-size: 16px;'>Comparison of the Returns of the Underlying"
        + f" and {leverage}x Factors and Knockouts for {holding_period} Day Time Intervals</span>",
        hovermode="x unified",
        yaxis=dict(
            title=f"{leverage}x Factor and Knockout Returns [%]",
            title_font=dict(color=ST_DARKER_BLUE),
            hoverformat=".2f",
            range=[y_lower_cutoff, y_upper_cutoff],
        ),
    )

    return fig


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
) -> dict[str, np.ndarray | tuple | str]:
    """
    Median trade return of the underlying, factors and knockouts for every
    combination of holding period and leverage. Uses the same trade simulation as
    get_derivatives_data, but only completed trades.

    :return: dict, "returns_1x" (n_hp,), "returns_lev" and "returns_ko"
             (n_lev, n_hp) median returns in percent (NaN without completed trades),
             "n_trades" (n_hp,), the grids and the name of the asset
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
                r_lev, r_ko = apply_capital_gains_tax(r_lev), apply_capital_gains_tax(
                    r_ko
                )
            returns_lev[i, j] = np.median(r_lev)
            returns_ko[i, j] = np.median(r_ko)
        # the underlying does not depend on the leverage
        returns_1x[j] = np.median(r_1x)

    return {
        "name": ticker_data.result_dict["name"],
        "holding_periods": holding_periods,
        "leverages": leverages,
        "returns_1x": returns_1x,
        "returns_lev": returns_lev,
        "returns_ko": returns_ko,
        "n_trades": n_trades,
    }


def median_return_heatmap_plot(grid: dict[str, np.ndarray | tuple | str]) -> go.Figure:
    """
    Plot the median return grid of compute_median_return_grid: a thin line chart of
    the underlying on top of the factor and knockout heatmaps, sharing the x-axis.
    """
    holding_periods = list(grid["holding_periods"])
    leverages = list(grid["leverages"])
    n_trades = grid["n_trades"]
    # one colour scale for both heatmaps keeps them comparable; losses are capped at
    # -100%, so the scale is asymmetric with white at zero
    z_all = np.concatenate([grid["returns_lev"].ravel(), grid["returns_ko"].ravel()])
    finite = z_all[np.isfinite(z_all)]
    z_min = min(float(finite.min()), -1.0) if finite.size else -1.0
    z_max = max(float(finite.max()), 1.0) if finite.size else 1.0
    zero = -z_min / (z_max - z_min)
    colorscale = [
        [0.0, "#b2182b"],
        [zero / 2, "#ef8a62"],
        [zero, "#f7f7f7"],
        [zero + (1 - zero) / 2, "#67a9cf"],
        [1.0, "#2166ac"],
    ]

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.16, 0.42, 0.42],
        subplot_titles=("Underlying (1x)", "Factor", "Knockout"),
    )
    fig.add_trace(
        go.Scatter(
            x=holding_periods,
            y=grid["returns_1x"],
            customdata=n_trades,
            mode="lines+markers",
            line=dict(color=ST_DARK_BLUE, width=2),
            marker=dict(size=5),
            name="Underlying",
            hovertemplate="Holding Period: %{x} days<br>Median Return: %{y:.2f}%<br>"
            "Completed Trades: %{customdata}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_hline(y=0, line=dict(color="grey", width=1, dash="dot"), row=1, col=1)
    fig.update_yaxes(title_text="Return [%]", row=1, col=1)

    for row, z in ((2, grid["returns_lev"]), (3, grid["returns_ko"])):
        fig.add_trace(
            go.Heatmap(
                z=z,
                x=holding_periods,
                y=leverages,
                customdata=np.broadcast_to(n_trades, z.shape),
                coloraxis="coloraxis",
                hovertemplate="Holding Period: %{x} days<br>Leverage: %{y:.0f}x<br>"
                "Median Return: %{z:.2f}%<br>Completed Trades: %{customdata}"
                "<extra></extra>",
            ),
            row=row,
            col=1,
        )
        fig.update_yaxes(title_text="Leverage", row=row, col=1)
    fig.update_xaxes(title_text="Holding Period [Trading Days]", row=3, col=1)
    fig.update_layout(
        title=f"<span style='font-size: 24px;'>{grid['name']} Median Trade Returns</span>"
        + "<br><span style='font-size: 16px;'>Median Return per Completed Trade by"
        + " Leverage and Holding Period</span>",
        coloraxis=dict(
            colorscale=colorscale,
            cmin=z_min,
            cmax=z_max,
            # only next to the heatmaps, not the line chart
            colorbar=dict(
                title="Median<br>Return [%]", len=0.8, y=0.0, yanchor="bottom"
            ),
        ),
        showlegend=False,
        height=950,
        margin=dict(t=130),
    )

    return fig
