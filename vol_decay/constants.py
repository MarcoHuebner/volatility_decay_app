"""
Define all the constants here.

"""

import numpy as np

# define the trading days in a year
trading_days = 252
five_years = 5 * trading_days
# minimum price history for a ticker: one year of volatility + one day of returns
min_history = trading_days + 2

# yearly safety margins for the Kelly criterion of a ticker (in percent), scaled to
# the look-back window for the rolling Kelly leverage
kelly_safety_return = -2.0
kelly_safety_vol = 3.0

# German capital gains tax incl. solidarity surcharge (5.5% of the tax)
capital_gains_tax = 0.25
solidarity_surcharge = capital_gains_tax * 0.055

# define display functions
ann_return = 0.037 * trading_days
ann_risk_free = 0.005 * trading_days
ann_vol = 1.2 * np.sqrt(trading_days)
# define parameters (except for leverage all in percent)
lev_r = 2.0
exp_r = 0.6
borrow_rate = 0.5
