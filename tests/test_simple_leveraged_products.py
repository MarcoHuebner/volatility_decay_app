import numpy as np
import pytest

from vol_decay import constants
from vol_decay.utils.simple_leveraged_products import (
    SimplifiedFactor,
    SimplifiedKnockout,
)


def test_initialization():
    for _class in [SimplifiedFactor, SimplifiedKnockout]:
        product = _class(expense_ratio=0.01, rel_transact_costs=0.02, hold_period=30)
        assert product.expense_ratio == 0.01
        assert product.rel_transact_costs == 0.02
        assert product.hold_period == 30
        assert product.percent == 100.0


def test_factor_costs_and_expenses():
    # two trades over two days: 2x leverage, 1% costs per side, 10% yearly expenses
    factor = SimplifiedFactor(10.0, 1.0, hold_period=2)
    daily_expense = (1 - 0.1) ** (1 / constants.trading_days) - 1
    returns = np.array([[0.01, 0.02], [-0.01, 0.0]])
    result = factor.total_returns(returns, returns, leverage=2.0)
    for row, total in zip(returns, result, strict=True):
        daily = row * 2 + daily_expense
        daily[0] -= 0.01
        daily[-1] -= 0.01
        assert total == pytest.approx((np.prod(1 + daily) - 1) * 100)


def test_open_trades_only_pay_buying_costs():
    factor = SimplifiedFactor(0.0, 1.0, hold_period=5)
    returns = np.zeros((1, 3))
    assert factor.total_returns(returns, returns, 1.0)[0] == pytest.approx(-1.0)
    returns = np.zeros((1, 5))
    assert factor.total_returns(returns, returns, 1.0)[0] == pytest.approx(
        ((1 - 0.01) ** 2 - 1) * 100
    )


def test_factor_intraday_knockout_is_a_total_loss():
    factor = SimplifiedFactor(0.0, 0.0, hold_period=3)
    returns = np.array([[0.01, 0.0, 0.01]])
    # -10% intra-day at 10x leverage hits the 95% knockout threshold
    low_returns = np.array([[0.0, -0.1, 0.0]])
    assert factor.total_returns(returns, low_returns, 10.0)[0] == -100.0
    assert factor.total_returns(returns, returns, 10.0)[0] > 0


def test_knockout_without_barrier_touch_follows_the_barrier_distance():
    knockout = SimplifiedKnockout(0.0, 0.0, hold_period=2)
    price = np.array([[100.0, 105.0, 110.0]])
    # 2x knockout: barrier at 50, so +10% in the underlying is +20% in the knockout
    assert knockout.total_returns(price, price, 2.0)[0] == pytest.approx(20.0)


def test_knockout_on_the_last_day_is_a_total_loss():
    # 2x knockout bought at 100 has its barrier at 50; only the intra-day low of
    # the last day touches it, the close recovers to 60
    price = np.array([[100.0, 95.0, 90.0, 60.0]])
    low = np.array([[100.0, 94.0, 89.0, 50.0]])
    knockout = SimplifiedKnockout(0.0, 0.0, hold_period=3)
    assert knockout.total_returns(price, low, 2.0)[0] == -100.0
