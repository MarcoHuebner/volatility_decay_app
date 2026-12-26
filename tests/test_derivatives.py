import numpy as np
import pytest

from vol_decay import constants
from vol_decay.investment_plots import median_return_heatmap_plot
from vol_decay.investments import (
    InvestmentData,
    TradeStatistics,
    compute_median_return_grid,
    get_derivatives_data,
    simulate_trade_returns,
)
from vol_decay.utils.simple_leveraged_products import (
    SimplifiedFactor,
    SimplifiedKnockout,
)

TICKER = "FAKE"
# signal on every day, no costs - isolates the alignment / bookkeeping logic
ALWAYS = dict(
    risk_free_rate_for_ticker=3.0,
    leverage=2.0,
    expenses=0.0,
    rel_transact_costs=0.0,
    time_window=60,
    leverage_signal=-1e9,
)


def test_knockout_and_factor_are_bought_at_the_same_close(fake_yfinance):
    # over a single day without costs, a 2x knockout bought at the close of day d
    # and a 2x factor bought at the same close have the same return
    data = get_derivatives_data(TICKER, holding_period=1, include_tax=False, **ALWAYS)
    for ko, lev in zip(data.returns_ko, data.returns_lev, strict=True):
        assert ko == pytest.approx(lev, abs=1e-9)


def test_open_trades_are_excluded_from_statistics(fake_yfinance):
    holding_period = 10
    data = get_derivatives_data(
        TICKER, holding_period=holding_period, include_tax=False, **ALWAYS
    )
    n_returns = len(InvestmentData(TICKER, 3.0).pct_change)
    # all signals are shown ...
    assert len(data.returns_lev) == n_returns
    # ... but only trades with a full holding period count for the statistics
    assert data.n_completed == n_returns - holding_period + 1


def test_capital_gains_tax_is_applied_exactly_once(fake_yfinance):
    kwargs = dict(holding_period=15, **ALWAYS)
    untaxed = get_derivatives_data(TICKER, include_tax=False, **kwargs)
    taxed = get_derivatives_data(TICKER, include_tax=True, **kwargs)
    remaining = 1 - (constants.capital_gains_tax + constants.solidarity_surcharge)
    for key in ("returns_lev", "returns_ko"):
        before_tax, after_tax = getattr(untaxed, key), getattr(taxed, key)
        assert (before_tax > 0).any()
        for before, after in zip(before_tax, after_tax, strict=True):
            expected = before if before < 0 else before * remaining
            assert after == pytest.approx(expected)


@pytest.mark.parametrize("holding_period", [1, 7, 40])
@pytest.mark.parametrize("leverage", [1.0, 3.0, 15.0])
def test_simulated_trades_match_reference_loop(fake_yfinance, holding_period, leverage):
    data = InvestmentData(TICKER, 3.0)
    price, low = data.price.to_numpy(), data.low.to_numpy()
    n_days = len(data.pct_change)
    # every day is a signal, including open trades at the end
    dates = np.arange(n_days)
    returns_1x, returns_lev, returns_ko = simulate_trade_returns(
        data,
        dates,
        holding_period,
        leverage,
        SimplifiedFactor(0.0, 0.0, holding_period),
        SimplifiedKnockout(0.0, 0.0, holding_period),
    )
    for date in dates:
        end = min(date + holding_period, n_days)
        moves = price[date + 1 : end + 1] / price[date:end] - 1
        low_moves = low[date + 1 : end + 1] / price[date:end] - 1
        assert returns_1x[date] == pytest.approx((np.prod(1 + moves) - 1) * 100)
        # factor: leveraged daily moves, total loss on an intra-day knockout
        expected_f = (
            -100.0
            if (low_moves * leverage <= -0.95).any()
            else (np.prod(1 + moves * leverage) - 1) * 100
        )
        assert returns_lev[date] == pytest.approx(expected_f, abs=1e-9)
        # knockout: price distance to the barrier, total loss once it is touched
        barrier = price[date] * (1 - 1 / leverage)
        window = slice(date + 1, end + 1)
        touched = (np.minimum(price[window], low[window]) <= barrier).any()
        expected_ko = (
            -100.0
            if touched
            else ((price[end] - barrier) / (price[date] - barrier) - 1) * 100
        )
        assert returns_ko[date] == pytest.approx(expected_ko, abs=1e-9)
    if leverage == 15.0 and holding_period > 1:
        # make sure the knockout branch is exercised as well (factor knockouts need
        # larger daily drops than the fake data has, see the product unit tests)
        assert (returns_ko == -100).any()


def test_median_return_grid_matches_derivatives_data(fake_yfinance):
    holding_period, leverage = 10, 4.0
    grid = compute_median_return_grid(
        TICKER,
        3.0,
        expenses=3.0,
        rel_transact_costs=1.0,
        time_window=60,
        leverage_signal=1.0,
        include_tax=True,
        holding_periods=(5, holding_period),
        leverages=(1.0, 2.0, leverage),
    )
    data = get_derivatives_data(
        TICKER,
        risk_free_rate_for_ticker=3.0,
        leverage=leverage,
        expenses=3.0,
        rel_transact_costs=1.0,
        time_window=60,
        holding_period=holding_period,
        leverage_signal=1.0,
        include_tax=True,
    )
    n_days = len(InvestmentData(TICKER, 3.0).pct_change)
    completed = data.dates_iloc + holding_period <= n_days
    assert grid.returns_lev.shape == grid.returns_ko.shape == (3, 2)
    assert grid.n_trades[1] == data.n_completed == completed.sum()
    assert grid.returns_lev[2, 1] == pytest.approx(
        np.median(data.returns_lev[completed])
    )
    assert grid.returns_ko[2, 1] == pytest.approx(np.median(data.returns_ko[completed]))
    assert grid.returns_1x[1] == pytest.approx(np.median(data.returns_1x[completed]))
    assert median_return_heatmap_plot(grid) is not None


def test_trade_statistics():
    stats = TradeStatistics.from_returns(np.array([30.0, 10.0, 0.0, -10.0]))
    assert stats.win_ratio == pytest.approx(50.0)
    # average win of 20 vs. average loss of 5 (a zero return is not a win)
    assert stats.reward == pytest.approx(4.0)
    # no (completed) trades must not divide by zero
    assert TradeStatistics.from_returns(np.zeros(0)) == TradeStatistics(0.0, 0.0)
