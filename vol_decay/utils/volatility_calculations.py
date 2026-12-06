"""
Different methods to calculate the (annualized) volatility of a stock.

"""

import numpy as np
import pandas as pd

from vol_decay import constants
from vol_decay.utils.utils import validate_inputs


def empirical_annualized_volatility(
    data: pd.Series | pd.DataFrame, window: int = constants.trading_days
) -> float | pd.DataFrame:
    """
    Calculate the annualized volatility for every day in the stock data.

    :param data: pd.Series, price data
    :param window: int, window size for the rolling standard deviation
    :return: float, annualized volatility in percent
    """
    validate_inputs(data)
    # calculate the volatility
    volatility = data.pct_change().rolling(window=window).std().dropna()

    # convert to annualized volatility in percent
    return volatility * np.sqrt(constants.trading_days) * 100
