import pytest

from vol_decay import constants
from vol_decay.investments import InvestmentData, get_derivatives_data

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
