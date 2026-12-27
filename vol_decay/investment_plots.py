"""
Define the figures for the investments page, based on the calculations in
vol_decay.investments.

"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from vol_decay import constants
from vol_decay.investments import DerivativesData, InvestmentData, MedianReturnGrid
from vol_decay.utils.data_and_forecast import get_prophet_forecast
from vol_decay.utils.utils import plot_earnings_dates, plot_title, xaxis_slider

# define colours, loosely related to the streamlit default colours
# https://discuss.streamlit.io/t/access-streamlit-default-color-palette/35737
ST_BLUE = "#83c9ff"
ST_DARK_BLUE = "#0068c9"
ST_DARKER_BLUE = "#0054a3"
ST_RED = "#ff2b2b"
ST_GREEN = "#21c354"


def make_room_for_third_axis(fig: go.Figure) -> go.Figure:
    """
    Place the third y-axis to the right of the second one (incl. its title) and the
    legend below the range slider, so that they do not overlap at any figure width.
    """
    return fig.update_layout(
        yaxis3=dict(anchor="free", position=1.0, autoshift=True, shift=8),
        margin=dict(r=140, b=10),
        legend=dict(orientation="h", yref="container", y=0.0, yanchor="bottom", x=0.0),
        height=550,
    )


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
        title=plot_title(
            f"Current Price and Volatility of {ticker_data.result_dict['name']}"
        ),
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
            title_font=dict(color=ST_GREEN),
            hoverformat=".2f",
            fixedrange=False,
        ),
        xaxis=xaxis_slider(ticker_data.price),
    )
    return make_room_for_third_axis(fig)


def trade_opacities(data: DerivativesData) -> tuple[np.ndarray, np.ndarray]:
    """Highlight the better product (factor, knockout) of every trade."""
    return (
        np.where(data.returns_lev <= data.returns_ko, 0.3, 1.0),
        np.where(data.returns_ko < data.returns_lev, 0.3, 1.0),
    )


# define the past leverage and knock out returns plot
def update_derivatives_performance_plot(
    data: DerivativesData,
    leverage: float,
    holding_period: int,
    leverage_signal: float,
) -> go.Figure:
    # create the plotly figure
    fig = go.Figure()

    # unpack the backtest results
    name = data.name
    price = data.price
    earnings = data.earnings
    kelly_lev = data.kelly_lev
    dates_iloc = data.dates_iloc
    returns_1x = data.returns_1x
    returns_lev = data.returns_lev
    returns_ko = data.returns_ko
    opacities_lev, opacities_ko = trade_opacities(data)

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
        title=plot_title(
            f"{name} Derivative Performance",
            f"Given a Rolling Kelly Leverage Factor of {leverage_signal} as Signal -"
            f" Amount of Signals in the Past {constants.five_years} Trading Days:"
            f" {len(dates_iloc)}",
        ),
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
            title_font=dict(color=ST_RED),
            hoverformat=".2f",
            fixedrange=False,
        ),
        xaxis=xaxis_slider(price),
    )
    return make_room_for_third_axis(fig)


def update_derivates_calibration_plot(
    data: DerivativesData, leverage: float, holding_period: int
) -> go.Figure:
    # create the plotly figure
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True)

    # unpack the backtest results
    name = data.name
    returns_1x = data.returns_1x
    returns_lev = data.returns_lev
    returns_ko = data.returns_ko
    opacities_lev, opacities_ko = trade_opacities(data)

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
        title=plot_title(
            f"{name} Derivative Performance Calibration",
            f"Comparison of the Returns of the Underlying and {leverage}x Factors and"
            f" Knockouts for {holding_period} Day Time Intervals",
        ),
        hovermode="x unified",
        yaxis=dict(
            title=f"{leverage}x Factor and Knockout Returns [%]",
            title_font=dict(color=ST_DARKER_BLUE),
            hoverformat=".2f",
            range=[y_lower_cutoff, y_upper_cutoff],
        ),
    )

    return fig


def median_return_heatmap_plot(grid: MedianReturnGrid) -> go.Figure:
    """
    Plot the median return grid of compute_median_return_grid: a thin line chart of
    the underlying on top of the factor and knockout heatmaps, sharing the x-axis.
    """
    holding_periods = list(grid.holding_periods)
    leverages = list(grid.leverages)
    n_trades = grid.n_trades
    # one colour scale for both heatmaps keeps them comparable; losses are capped at
    # -100%, so the scale is asymmetric with white at zero
    z_all = np.concatenate([grid.returns_lev.ravel(), grid.returns_ko.ravel()])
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
            y=grid.returns_1x,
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

    for row, z in ((2, grid.returns_lev), (3, grid.returns_ko)):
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
        title=plot_title(
            f"{grid.name} Median Trade Returns",
            "Median Return per Completed Trade by Leverage and Holding Period",
        ),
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
