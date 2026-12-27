"""
This module contains the code for the volatility decay Streamlit App.

Based on a [reddit](https://www.reddit.com/r/HFEA/comments/tue7n6/the_volatility_decay_equation_with_verification/)
post, make an interactive visualization to show the effect of the volatility decay.

The results show the (somewhat) quadratic (/ logarithmic) volatility drag along the volatility axis, together with
(somewhat) quadratic (/ logarithmic) scaling profit region decrease with increased leverage factor. Further sources
describing the quadratic behaviour:
- [Blogpost](https://www.afrugaldoctor.com/home/leveraged-etfs-and-volatility-decay-part-2)
- [(Detailed) Journal Article, also mentioned in the Blogpost](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1664823)

Run locally with `uv run streamlit run volatility_decay_app.py` (see readme.md).

"""

import logging

import pandas as pd
import streamlit as st

from vol_decay import constants
from vol_decay.investment_plots import (
    median_return_heatmap_plot,
    update_derivates_calibration_plot,
    update_derivatives_performance_plot,
    update_ticker_plot,
)
from vol_decay.investments import (
    compute_median_return_grid,
    get_derivatives_data,
    get_ticker_metrics,
)
from vol_decay.kelly_theory import update_kelly_plot, update_plot, update_result
from vol_decay.stock_screener import (
    compute_adr,
    kelly_selection,
    positive_return_selection,
    volatility_selection,
)
from vol_decay.utils.data_and_forecast import load_universe, provider_display_name

logger = logging.getLogger(__name__)

# screener settings
N_DAYS_60 = 60
N_DAYS_30 = 30
MIN_DAILY_VOLUME = 100_000


def show_data_error(context: str, err: Exception) -> None:
    """
    Show a short, friendly error message instead of a full traceback.
    The full traceback is still written to the server log.

    :param context: str, what the app was trying to do
    :param err: Exception, the caught exception
    """
    logger.exception(context)
    if isinstance(err, ValueError):
        # our own (and pandas') validation errors carry a readable message
        st.error(f"{context}: {err}", icon="⚠️")
    else:
        st.error(
            f"{context}. The data provider ({provider_display_name()}) may be"
            " unreachable or rate-limiting requests - please try again in a few"
            " minutes.",
            icon="⚠️",
        )


def render_header() -> None:
    st.markdown(
        """
        <style>
        .header {
            background: linear-gradient(to right, #67001f, #053061);
            padding: 2em;
            color: white !important;
            max-width: 100%;
            text-align: center;
        }
        .header h1, .header h3 {
            color: white !important;
        }
        </style>

        <div class="header">
            <h1>Volatility Decay & Kelly Criterion</h1>
            <h3>Volatility decay, the phenomenon of underperforming the market
            despite having a larger position, is a central concept in the realm
            of financial markets and risk management. Navigating this environment
            requires strategic and rational decision-making when it comes to
            position sizing, and the Kelly Criterion, developed by John L. Kelly Jr,
            is proving to be a valuable tool. This formula allows investors to optimize
            the size of their positions while balancing long-term growth expectations with
            risk mitigation. By incorporating probabilities of success and risk/return
            ratios, the Kelly Criterion provides a smart strategy for investors looking
            to make informed decisions in the stock market.</h3>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> float:
    """Render the global settings and return the risk free rate."""
    with st.sidebar:
        st.header("Settings")
        risk_free_rate = st.slider(
            "Risk Free Yearly Return [%] (Costs)",
            min_value=0.0,
            max_value=8.0,
            value=3.0,
            step=0.25,
            help="Used by the Kelly plot, the ticker analysis and the screener.",
        )
        st.caption(
            f"Market data from {provider_display_name()}, cached for up to one hour."
            " For educational purposes only - not investment advice."
        )
    return risk_free_rate


def render_kelly_tab(risk_free_rate: float) -> None:
    # Header for the Kelly Criterion
    st.write(
        "## [Kelly Criterion](https://rhsfinancial.com/2017/06/20/line-aggressive-crazy-leverage/) Calculator (Annualized)"
    )
    # Text input for yearly expected return
    input_er = st.number_input("Expected Yearly Return [%]", value=constants.ann_return)
    # Text input for yearly risk free rate
    input_risk_free = st.number_input(
        "Risk Free Yearly Return [%] (Costs)", value=constants.ann_risk_free
    )
    # Text input for yearly return volatility
    input_volatility = st.number_input(
        "Annualized Volatility of the Underlying [%]", value=constants.ann_vol
    )
    # Display the result
    try:
        st.write(update_result(input_er, input_risk_free, input_volatility))
    except ValueError as err:
        st.error(f"Cannot compute the Kelly criterion: {err}", icon="⚠️")

    # Header for the plot
    st.write("## Gain of the LETF over the Unleveraged ETF")
    st.markdown("""
        The difference in profit of the hypothetical leveraged ETF is
        compared to the unleveraged ETF below. It becomes clear that
        the profit does not increase linearly with leverage and the
        margin of error becomes smaller and smaller, especially with
        higher leverage.
        """)
    # Dropdown for the plot style
    data_source = st.selectbox("Plot Style", ["Heatmap", "Contour"], index=1)
    # Slider for leverage
    leverage = st.slider(
        "Exposure to the Market (Leverage) [%]",
        min_value=0.0,
        max_value=1000.0,
        value=constants.lev_r * 100,
        step=10.0,
    )
    # Slider for TER
    ter = st.slider(
        "TER of the ETF [%]",
        min_value=0.0,
        max_value=2.0,
        value=constants.exp_r,
        step=0.05,
    )
    # Slider for the borrowing (reference) rate of the leveraged ETF
    borrow_rate = st.slider(
        "Borrowing Rate (e.g. €STR / SOFR) [%]",
        min_value=0.0,
        max_value=4.0,
        value=constants.borrow_rate,
        step=0.1,
        help="Reference rate the leveraged ETF pays to borrow its leverage"
        " (formerly LIBOR, which was discontinued in 2023).",
    )
    st.plotly_chart(update_plot(data_source, leverage, ter, borrow_rate))

    # Header for the Kelly Criterion plot
    st.write("## Ideal Market Exposure (Leverage) According to the Kelly Criterion")
    st.markdown(
        """
        In contrast to the previous figure, the ideal leverage factor, which
        is determined by the Kelly criterion, shows an even stronger dependence
        on volatility and thus an even smaller margin of error. This is due
        to the fact that the Kelly criterion maximizes the expected geometric
        growth rate, thus avoiding the
        ['Just One More Paradox'](https://www.youtube.com/watch?v=_FuuYSM7yOo&),
        which describes the phenomenon of a median loss even though the expected
        value of every bet and thus the overall expected value (mean) is positive.
        """,
        unsafe_allow_html=True,
    )
    # Dropdown for the plot style
    data_source_kelly = st.selectbox(
        "Plot Style", ["Heatmap", "Contour"], index=1, key="kelly"
    )
    st.caption(f"Risk free rate (set in the sidebar): {risk_free_rate:.2f}%")
    st.plotly_chart(update_kelly_plot(data_source_kelly, risk_free_rate))


def render_ticker_metrics(metrics: dict[str, float]) -> None:
    """Show the headline risk metrics of a ticker as metric tiles."""
    col1, col2, col3, col4 = st.columns(4)
    col1.metric(
        "Kelly Leverage Factor",
        f"{metrics['kelly']:.2f}x",
        help="Kelly optimal leverage from the past five years' average return and"
        " the larger of the current yearly and average 30-day volatility, with"
        " yearly safety margins of -2% return and +3% volatility.",
        border=True,
    )
    col2.metric(
        "Leverage @ 20% Volatility",
        f"{metrics['lev_20']:.2f}x",
        help="Leverage that scales the current annualized volatility to 20%.",
        border=True,
    )
    col3.metric(
        "1% Daily PaR",
        f"{metrics['par_1']:.2f}%",
        help="Percentage at Risk: on the worst 1% of trading days in the past five"
        " years, the daily loss (close-to-close or intraday low) was at least this.",
        border=True,
    )
    col4.metric(
        "5% Daily PaR",
        f"{metrics['par_5']:.2f}%",
        help="Percentage at Risk: on the worst 5% of trading days in the past five"
        " years, the daily loss (close-to-close or intraday low) was at least this.",
        border=True,
    )


def render_investments_tab(risk_free_rate: float) -> None:
    # Header for the ticker price data plot
    st.write("## What Does All This Imply for My Investments?")
    st.markdown(
        """
        Depending on whether you want to pursue a maximally aggressive Kelly strategy
        or whether you are aiming for an annualized volatility of 20%, for example,
        you can find suggestions below in view of current stock market prices as well
        as forecasts for the percentage-at-risk (PaR) at empirical 1% and 5% levels
        based on the data of the past 5 years (if available) in order to put the Kelly
        suggestions into perspective.\n
        Keep in mind that an overestimation of returns and and an underestimation of
        volatility can lead to an inflated allocation fraction and thus a significant
        loss of capital <a href="#footnote-1">[1]</a>. The Kelly Criterion is a
        powerful tool, but it is not a guarantee for success. It is important to use
        it in conjunction with other risk management strategies and to be aware of the
        limitations of the model and its assumptions.\n

        Further Reading:
        <p id="footnote-1">[1] E. Thorp, <a href=
        "https://www.eecs.harvard.edu/cs286r/courses/fall12/papers/Thorpe_KellyCriterion2007.pdf">
        THE KELLY CRITERION IN BLACKJACK SPORTS BETTING, AND THE STOCK MARKET</a>,
        Chapter 9, Handbook of Asset and Liability Management.</p>

        For the practical part, here are some common ticker symbols:<br>
        - ^GSPC: S&P 500 Index<br>
        - ^NDX: Nasdaq 100 Index<br>
        - AAPL: Apple Inc.<br>
        - MSFT: Microsoft Corporation<br>
        - NVDA: NVIDIA Corporation<br>
        - ^GDAXI: DAX40 Index<br>
        - ^STOXX50E: EURO STOXX 50 Index<br>
        - ^STOXX: STOXX Europe 600 Index<br>
        - ^N225: Nikkei 225 Index<br>
        - SPY: SPDR S&P 500 ETF<br>
        - SJIM: Inverse Cramer ETF\n

        For a list of all available ticker symbols, please visit
        https://finance.yahoo.com/lookup or https://finance.yahoo.com/most-active/
        """,
        unsafe_allow_html=True,
    )
    # Ticker string input
    ticker_symbol = st.text_input("Ticker Symbol", value="^GSPC").strip().upper()
    if not ticker_symbol:
        st.info("Enter a ticker symbol to load its price data.")
        return

    try:
        metrics = get_ticker_metrics(ticker_symbol, risk_free_rate)
        ticker_fig = update_ticker_plot(ticker_symbol, risk_free_rate)
    except Exception as err:
        show_data_error(f"Could not load data for '{ticker_symbol}'", err)
        return
    render_ticker_metrics(metrics)
    st.plotly_chart(ticker_fig)

    with st.expander("Derivative Settings", expanded=True):
        col_left, col_right = st.columns(2)
        # Checkbox for tax
        include_tax = col_left.checkbox(
            "Include Taxes on Capital Gains (incl. 'Solidaritätszuschlag')", value=True
        )
        # Slider for the expenses of the derivatives
        derivative_expenses = col_left.slider(
            "Yearly Expense Ratio of the Derivatives [%]",
            min_value=1.0,
            max_value=25.0,
            value=3.0,
            step=1.0,
        )
        # Slider for the transaction costs of the derivatives
        rel_transact_costs = col_left.slider(
            "Transaction Costs for Buying and Selling (Separately) [%]",
            min_value=0.0,
            max_value=5.0,
            value=3.0,
            step=0.5,
        )
        # Slider for the leverage of the derivatives
        derivative_leverage = col_left.slider(
            "Leverage of the Derivatives",
            min_value=1.0,
            max_value=10.0,
            value=3.0,
            step=0.25,
        )
        # Slider for the Kelly leverage time window
        look_back_window = col_right.slider(
            "Kelly Leverage Look-Back Window [Trading Days]",
            min_value=10,
            max_value=100,
            value=60,
            step=10,
            format="%d",
        )
        # Slider for the holding period of the derivatives
        holding_period = col_right.slider(
            "Holding Period of the Derivatives [Trading Days]",
            min_value=5,
            max_value=150,
            value=15,
            step=5,
            format="%d",
        )
        # Slider for the Kelly leverage signal
        leverage_signal = col_right.slider(
            "Kelly Leverage Signal",
            min_value=-5.0,
            max_value=10.0,
            value=5.0,
            step=0.5,
        )

    try:
        # Calculate the performance of the derivatives
        derivatives = get_derivatives_data(
            ticker_symbol,
            risk_free_rate,
            derivative_leverage,
            derivative_expenses,
            rel_transact_costs,
            look_back_window,
            holding_period,
            leverage_signal,
            include_tax,
        )
        derivates_fig = update_derivatives_performance_plot(
            derivatives,
            derivative_leverage,
            holding_period,
            leverage_signal,
        )
        calibration_fig = update_derivates_calibration_plot(
            derivatives, derivative_leverage, holding_period
        )
    except Exception as err:
        show_data_error(
            f"Could not compute the derivative performance for '{ticker_symbol}'", err
        )
        return

    # Display aggregated statistics of the derivatives
    st.write(
        f"Win ratio over the past {constants.five_years} trading days (KO / Factor):"
        + f" {derivatives.stats_knockout.win_ratio:.1f}%/ {derivatives.stats_factor.win_ratio:.1f}%."
        + " Average risk (loss) vs. average reward (win) per trade over the past"
        + f" {constants.five_years} trading days (KO/ Factor):"
        + f" 1:{derivatives.stats_knockout.reward:.2f}/ 1:{derivatives.stats_factor.reward:.2f}"
        + r" (take the inverse of this ratio as an estimate for $b$ in the Kelly formula)."
        + f" Statistics are based on {derivatives.n_completed} completed trades;"
        + " trades within the last holding period are still open and excluded."
    )
    st.plotly_chart(derivates_fig)
    st.plotly_chart(calibration_fig)

    # Median returns for all combinations of leverage and holding period
    st.write("### Which Leverage and Holding Period Worked Best?")
    st.markdown(
        "Median return per completed trade for every combination of leverage and"
        " holding period, using the signal, costs and tax settings above (the"
        " leverage and holding period sliders are replaced by the axes). Red cells"
        " lost money in the typical trade; hover over a cell for the number of trades."
    )
    try:
        with st.spinner("Computing median returns..."):
            grid = compute_median_return_grid(
                ticker_symbol,
                risk_free_rate,
                derivative_expenses,
                rel_transact_costs,
                look_back_window,
                leverage_signal,
                include_tax,
            )
    except Exception as err:
        show_data_error(
            f"Could not compute the median returns for '{ticker_symbol}'", err
        )
        return
    if not grid.n_trades.any():
        st.info("No completed trades for the current Kelly leverage signal.")
        return
    st.plotly_chart(median_return_heatmap_plot(grid))
    st.info(
        "**How to read this backtest:** Signals on consecutive days start heavily"
        " overlapping trades, so there are far fewer independent observations than"
        " trades, especially for long holding periods. The best cells are picked in"
        " hindsight from the past five years of a single asset and are no forecast.",
        icon="ℹ️",
    )


def render_screener_tab(risk_free_rate: float) -> None:
    # Header for the Stock Screener
    st.write("## Stock Universe Screener (Work in Progress)")
    st.markdown(
        "Screens a universe of roughly 1,000 stocks. The first download can take up"
        " to 5 minutes, afterwards the data is cached for about one day."
    )

    # only download the universe on demand, not on every page load
    if st.button("Load Stock Universe", type="primary"):
        st.session_state["screener_loaded"] = True
    if not st.session_state.get("screener_loaded", False):
        st.info("Press the button above to download the stock universe.")
        return

    # TODO: Display the failed download log
    try:
        with st.spinner("Fetching data (might take up to 5 minutes)..."):
            data = load_universe()
    except Exception as err:
        show_data_error("Could not download the stock universe", err)
        return
    if data.empty:
        st.error("The stock universe download returned no usable data.", icon="⚠️")
        return

    try:
        render_screener_results(data, risk_free_rate)
    except ValueError as err:
        show_data_error("Could not compute the screener indicators", err)


def render_screener_results(data: pd.DataFrame, risk_free_rate: float) -> None:
    st.success("Data fetched successfully!")
    # Filter data based on the "Volume" column
    filter_by_volume = st.checkbox(
        "Keep only Stocks with High Trading Volume", value=True
    )
    if filter_by_volume:
        sufficient_volume = (data["Volume"] > MIN_DAILY_VOLUME).all(axis=0)
        filtered_cols = sufficient_volume.index[sufficient_volume]
    else:
        filtered_cols = data["Volume"].columns

    # Display the past 60 days of the (adjusted) close data
    adj_close_data = data["Close"].iloc[-(N_DAYS_60 + 1) :][filtered_cols]
    n_assets = adj_close_data.shape[1]
    st.write(f"### Past {N_DAYS_60} Days of Adjusted Close Data for {n_assets} Assets")
    st.dataframe(data=adj_close_data.tail(10))

    # Header for the stock universe indicators
    st.write("## Indicators for the Stock Universe")
    st.markdown("""
        ### Kelly Criterion \n
        Filter for stocks with a low volatility compared to their past 60 day
        (30 day) returns and display the average daily range (ADR) of the
        corresponding stocks.
        """)
    st.caption(f"Risk free rate (set in the sidebar): {risk_free_rate:.2f}%")

    # Calculate the Kelly leverage factor for the stock universe for the past n_days
    lev_60, lev_gt_10_60, largest_20_60 = kelly_selection(
        adj_close_data, risk_free_rate, N_DAYS_60
    )
    # Repeat for a different time window
    lev_30, lev_gt_10_30, largest_20_30 = kelly_selection(
        adj_close_data, risk_free_rate, N_DAYS_30
    )

    # Calculate the average daily range for the stock universe
    high_data = data["High"].iloc[-N_DAYS_60:][filtered_cols]
    low_data = data["Low"].iloc[-N_DAYS_60:][filtered_cols]
    # Calculate the average daily range for the past n_days
    dr_60, adr_60 = compute_adr(high_data, low_data, N_DAYS_60)
    dr_30, adr_30 = compute_adr(
        high_data.iloc[-N_DAYS_30:], low_data.iloc[-N_DAYS_30:], N_DAYS_30
    )

    # Create columns for the indicators
    col1, col2, col3, col4 = st.columns(4)

    # Use the columns for display
    col1.write(
        f"Kelly leverage factor > 10 in the past {N_DAYS_60} days:"
        f" {len(lev_gt_10_60)} Stocks. Top 20:"
    )
    col1.dataframe(data=largest_20_60)
    col2.write(
        f"Kelly leverage factor > 10 in the past {N_DAYS_30} days:"
        f" {len(lev_gt_10_30)} Stocks. Top 20:"
    )
    col2.dataframe(data=largest_20_30)
    col3.write(f"Average daily range [%] in the past {N_DAYS_60} days:")
    col3.dataframe(data=adr_60[largest_20_60.index])
    col4.write(f"Average daily range [%] in the past {N_DAYS_30} days:")
    col4.dataframe(data=adr_30[largest_20_30.index])

    st.markdown("""
        ### Average Daily Range \n
        Filter for stocks with a high average daily range (ADR) in the past
        60 days (30 days) and a positive trend.
        """)

    # Filter for a positive trend in the past n_days
    ret_60, ret_10_60 = positive_return_selection(adj_close_data, N_DAYS_60)
    top_adr_60 = adr_60[ret_10_60].nlargest(20).round(2)
    top_adr_60.name = "ADR [%]"
    ret_30, ret_10_30 = positive_return_selection(adj_close_data, N_DAYS_30)
    top_adr_30 = adr_30[ret_10_30].nlargest(20).round(2)
    top_adr_30.name = "ADR [%]"

    # Create columns for the indicators
    col1, col2, col3, col4 = st.columns(4)

    # Use the columns for display
    col1.write(f"Top 20 ADR stocks in the past {N_DAYS_60} days:")
    col1.dataframe(data=top_adr_60)
    col2.write(f"Top 20 ADR stocks in the past {N_DAYS_30} days:")
    col2.dataframe(data=top_adr_30)
    col3.write(f"Return [%] past {N_DAYS_60} days:")
    col3.dataframe(data=ret_60[top_adr_60.index])
    col4.write(f"Return [%] in the past {N_DAYS_30} days:")
    col4.dataframe(data=ret_30[top_adr_30.index])

    st.markdown("""
        ### Custom Filters \n
        Filter stocks for custom Kelly leverage, average daily range (ADR),
        and volatility in the past 60 days (30 days).
        """)
    # Slider for the Kelly filter
    kelly_filter = st.slider(
        "Min. Kelly Leverage Factor",
        min_value=2.5,
        max_value=30.0,
        value=5.0,
        step=2.5,
    )
    # Slider for the ADR filter
    adr_filter = st.slider(
        "Min. Average Daily Range (ADR) [%]",
        min_value=0.0,
        max_value=10.0,
        value=1.5,
        step=0.5,
    )
    # Slider for the volatility filter
    volatility_filter = st.slider(
        "Max. Annualized Volatility [%]",
        min_value=5.0,
        max_value=100.0,
        value=15.0,
        step=5.0,
    )

    # Volatility over both windows
    vol_60 = volatility_selection(adj_close_data, N_DAYS_60)
    vol_30 = volatility_selection(adj_close_data, N_DAYS_30)

    def filtered_table(
        leverage: pd.Series, adr: pd.Series, volatility: pd.Series
    ) -> pd.DataFrame:
        # combine the leverage, ADR and volatility filters
        combined = (
            (leverage > kelly_filter)
            & (adr > adr_filter)
            & (volatility < volatility_filter)
        )
        table = (
            adj_close_data.iloc[-1].round(2).astype("float64").to_frame("Adj. Close")
        )[combined]
        table["Kelly Leverage"] = leverage.round(2)[combined]
        table["ADR [%]"] = adr[combined]
        table["Volatility [%]"] = volatility[combined]
        # Sort the dataframes by the Kelly leverage
        return table.sort_values(by="Kelly Leverage", ascending=False)

    filtered_data_60 = filtered_table(lev_60, adr_60, vol_60)
    filtered_data_30 = filtered_table(lev_30, adr_30, vol_30)

    # Create columns for the indicators
    col1, col2 = st.columns(2)

    # Use the columns for display
    col1.write(f"Filtered stocks ({N_DAYS_60} day window): {len(filtered_data_60)}")
    col1.dataframe(data=filtered_data_60)
    col2.write(f"Filtered stocks ({N_DAYS_30} day window): {len(filtered_data_30)}")
    col2.dataframe(data=filtered_data_30)


# Streamlit executes this file top to bottom on every interaction
st.set_page_config(page_title="Volatility Decay & Kelly Criterion", layout="wide")
render_header()
risk_free_rate = render_sidebar()

tab1, tab2, tab3 = st.tabs(
    ["Kelly Theory", "Investments", "Stock Universe Screener (WIP)"]
)
with tab1:
    render_kelly_tab(risk_free_rate)
with tab2:
    render_investments_tab(risk_free_rate)
with tab3:
    render_screener_tab(risk_free_rate)
