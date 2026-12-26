"""
Define simplified leveraged products.

Both products are vectorized: total_returns() simulates many trades at once, one
trade per row of the input arrays. Trades shorter than the holding period (still
open) are only charged the buying transaction costs.

"""

import numpy as np

from vol_decay.utils.utils import gmean


class SimpleLeveragedProducts:
    def __init__(
        self,
        expense_ratio: float,
        rel_transact_costs: float,
        hold_period: int,
        percent: float = 100.0,
    ):
        """
        :param expense_ratio: float, yearly expense ratio (in percent)
        :param rel_transact_costs: float, costs for buying and selling (in percent)
        :param hold_period: int, number of days the product is held
        :param percent: float, scale of the percentages above and of the results
        """
        self.expense_ratio = expense_ratio
        self.rel_transact_costs = rel_transact_costs
        self.hold_period = hold_period
        self.percent = percent

    @property
    def daily_expense(self) -> float:
        return gmean(-self.expense_ratio / self.percent)

    def _apply_transaction_costs(
        self, returns: np.ndarray, charged: np.ndarray | bool = True
    ) -> np.ndarray:
        """
        Subtract the buying costs from the first and, for trades that were held for
        the full holding period, the selling costs from the last daily return.

        :param returns: np.ndarray, (n_trades, n_days) daily returns (changed in place)
        :param charged: np.ndarray | bool, (n_trades,) which trades pay the costs
        :return: np.ndarray, the daily returns after costs
        """
        costs = np.where(charged, self.rel_transact_costs / self.percent, 0.0)
        returns[:, 0] -= costs
        if returns.shape[1] >= self.hold_period:
            returns[:, -1] -= costs
        return returns

    def _total_return(self, daily_returns: np.ndarray) -> np.ndarray:
        return (np.prod(1 + daily_returns, axis=1) - 1) * self.percent


class SimplifiedFactor(SimpleLeveragedProducts):
    def total_returns(
        self, daily_returns: np.ndarray, daily_low_returns: np.ndarray, leverage: float
    ) -> np.ndarray:
        """
        Total returns of factor trades using a simplified model.

        :param daily_returns: np.ndarray, (n_trades, n_days) daily returns of the
                              underlying (close to close)
        :param daily_low_returns: np.ndarray, (n_trades, n_days) daily low returns of
                                  the underlying (previous close to low)
        :param leverage: float, leverage of the factor
        :return: np.ndarray, (n_trades,) total returns in percent
        """
        daily_returns = np.atleast_2d(daily_returns)
        returns = daily_returns * leverage + self.daily_expense
        # intra-day knockout, with a 5% safety margin for the issuer: a total loss
        knocked_out = (np.atleast_2d(daily_low_returns) * leverage <= -0.95).any(axis=1)
        returns = self._apply_transaction_costs(returns)
        return np.where(knocked_out, -self.percent, self._total_return(returns))


class SimplifiedKnockout(SimpleLeveragedProducts):
    def total_returns(
        self, price: np.ndarray, low_price: np.ndarray, leverage: float
    ) -> np.ndarray:
        """
        Total returns of knockout trades using a simplified model. The knockout is
        bought at the closing price of the first day (column 0), its expense ratio is
        estimated daily.

        :param price: np.ndarray, (n_trades, n_days + 1) closing prices
        :param low_price: np.ndarray, (n_trades, n_days + 1) low prices
        :param leverage: float, initial leverage of the knockout
        :return: np.ndarray, (n_trades,) total returns in percent
        """
        price, low_price = np.atleast_2d(price), np.atleast_2d(low_price)
        barrier = price[:, :1] * (1 - (1 / leverage))
        # knockout by close or intra-day low (except on the day of purchase)
        knocked_out = ((price[:, 1:] <= barrier) | (low_price[:, 1:] <= barrier)).any(
            axis=1
        )
        # returns[:, i] is the move from price[:, i] to price[:, i + 1]; a close at
        # the barrier divides by zero, but such trades are knocked out (-100%) anyway
        with np.errstate(divide="ignore", invalid="ignore"):
            returns = (
                np.diff(price - barrier, axis=1) / (price[:, :-1] - barrier)
                + self.daily_expense
            )
            returns = self._apply_transaction_costs(returns, charged=~knocked_out)
            total = self._total_return(returns)
        return np.where(knocked_out, -self.percent, total)
