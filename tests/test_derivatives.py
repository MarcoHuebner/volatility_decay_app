import numpy as np
import pytest
from numpy.lib.stride_tricks import sliding_window_view

from vol_decay import constants
from vol_decay.investments import (
    InvestmentData,
    compute_median_return_grid,
    get_derivatives_data,
    median_return_heatmap_plot,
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
    for ko, lev in zip(data["returns_ko"], data["returns_lev"], strict=True):
        assert ko == pytest.approx(lev, abs=1e-9)


def test_open_trades_are_excluded_from_statistics(fake_yfinance):
    holding_period = 10
    data = get_derivatives_data(
        TICKER, holding_period=holding_period, include_tax=False, **ALWAYS
    )
    n_returns = len(InvestmentData(TICKER, 3.0).pct_change)
    # all signals are shown ...
    assert len(data["returns_lev"]) == n_returns
    # ... but only trades with a full holding period count for the statistics
    assert data["n_completed"] == n_returns - holding_period + 1


def test_capital_gains_tax_is_applied_exactly_once(fake_yfinance):
    kwargs = dict(holding_period=15, **ALWAYS)
    untaxed = get_derivatives_data(TICKER, include_tax=False, **kwargs)
    taxed = get_derivatives_data(TICKER, include_tax=True, **kwargs)
    remaining = 1 - (constants.capital_gains_tax + constants.solidarity_surcharge)
    for key in ("returns_lev", "returns_ko"):
        assert any(r > 0 for r in untaxed[key])
        for before, after in zip(untaxed[key], taxed[key], strict=True):
            expected = before if before < 0 else before * remaining
            assert after == pytest.approx(expected)


@pytest.mark.parametrize("holding_period", [1, 7, 40])
@pytest.mark.parametrize("leverage", [1.0, 3.0, 15.0])
def test_batch_returns_match_per_trade_simulation(
    fake_yfinance, holding_period, leverage
):
    # the vectorized heatmap models must reproduce the per-trade product models
    data = InvestmentData(TICKER, 3.0)
    dates = np.arange(len(data.pct_change) - holding_period + 1)
    factor = SimplifiedFactor(3.0, 1.0, holding_period)
    knockout = SimplifiedKnockout(3.0, 1.0, holding_period)
    _, expected_lev, expected_ko = simulate_trade_returns(
        data, dates, holding_period, leverage, factor, knockout
    )
    pct, pct_low = data.pct_change.to_numpy(), data.pct_change_low.to_numpy()
    price, low = data.price.to_numpy(), data.low.to_numpy()
    batch_lev = factor.batch_total_returns(
        sliding_window_view(pct, holding_period)[dates],
        sliding_window_view(pct_low, holding_period)[dates],
        leverage,
    )
    batch_ko = knockout.batch_total_returns(
        sliding_window_view(price, holding_period + 1)[dates],
        sliding_window_view(low, holding_period + 1)[dates],
        leverage,
    )
    np.testing.assert_allclose(batch_lev, expected_lev, atol=1e-9)
    np.testing.assert_allclose(batch_ko, expected_ko, atol=1e-9)
    if leverage == 15.0 and holding_period > 1:
        # make sure the knockout branches are exercised as well
        assert (batch_ko == -100).any()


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
    completed = data["dates_iloc"] + holding_period <= n_days
    assert grid["returns_lev"].shape == grid["returns_ko"].shape == (3, 2)
    assert grid["n_trades"][1] == data["n_completed"] == completed.sum()
    assert grid["returns_lev"][2, 1] == pytest.approx(
        np.median(np.asarray(data["returns_lev"])[completed])
    )
    assert grid["returns_ko"][2, 1] == pytest.approx(
        np.median(np.asarray(data["returns_ko"])[completed])
    )
    assert grid["returns_1x"][1] == pytest.approx(
        np.median(np.asarray(data["returns_1x"])[completed])
    )
    assert median_return_heatmap_plot(grid) is not None
