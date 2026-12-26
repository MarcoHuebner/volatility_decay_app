import numpy as np
import pandas as pd
import pytest

from vol_decay.utils.simple_leveraged_products import (
    SimplifiedFactor,
    SimplifiedKnockout,
)


def test_initialization_and_update_properties():
    for _class in [SimplifiedFactor, SimplifiedKnockout]:
        product = _class(expense_ratio=0.01, rel_transact_costs=0.02, hold_period=30)

        assert product.expense_ratio == 0.01
        assert product.rel_transact_costs == 0.02
        assert product.hold_period == 30
        assert product.percent == 100.0

        product.update_properties(expense_ratio=0.02, percent=90.0)
        assert product.expense_ratio == 0.02
        assert product.percent == 90.0


# test edge-case types
def test_invalid_returns_input_type():
    for _class in [SimplifiedFactor, SimplifiedKnockout]:
        product = _class(expense_ratio=0.01, rel_transact_costs=0.02, hold_period=30)

        with pytest.raises(
            TypeError, match="returns must be either a pandas Series or a numpy ndarray"
        ):
            product._apply_transaction_costs(returns="invalid_type")
        with pytest.raises(
            TypeError, match="returns must be either a pandas Series or a numpy ndarray"
        ):
            product._apply_transaction_costs(returns=pd.DataFrame())


def test_knockout_on_the_last_day_is_a_total_loss():
    # 2x knockout bought at 100 has its barrier at 50; only the intra-day low of
    # the last day touches it, the close recovers to 60
    index = pd.date_range("2025-01-01", periods=4, freq="B")
    price = pd.Series([100.0, 95.0, 90.0, 60.0], index=index)
    low = pd.Series([100.0, 94.0, 89.0, 50.0], index=index)
    knockout = SimplifiedKnockout(0.0, 0.0, 3)
    returns = knockout.get_daily_returns(price, low, initial_leverage=2.0)
    assert ((1 + returns).prod() - 1) * 100 == pytest.approx(-100.0)
    batch = knockout.batch_total_returns(
        price.to_numpy()[np.newaxis], low.to_numpy()[np.newaxis], 2.0
    )
    assert batch[0] == pytest.approx(-100.0)
