"""
End-to-end smoke tests of the Streamlit app with Streamlit's AppTest, fully offline.

"""

from streamlit.testing.v1 import AppTest

from tests.conftest import FakeTicker

APP = "../volatility_decay_app.py"  # relative to this test file


def run_app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=120)
    return at.run()


def test_app_renders_without_exceptions(fake_yfinance):
    # the default ticker has earnings dates (used to crash, see plot_earnings_dates)
    at = run_app()
    assert not at.exception
    assert not at.error
    # Kelly tab: 2 plots, Investments tab: ticker, derivatives, calibration and
    # median return heatmap plot
    assert len(at.get("plotly_chart")) == 6
    # headline risk metrics are shown as tiles above the ticker chart
    assert [m.label for m in at.metric] == [
        "Kelly Leverage Factor",
        "Leverage @ 20% Volatility",
        "1% Daily PaR",
        "5% Daily PaR",
    ]
    assert at.metric[2].value.endswith("%") and at.metric[2].value.startswith("-")
    # the shared risk free rate lives in the sidebar
    assert at.sidebar.slider[0].label.startswith("Risk Free Yearly Return")
    # the heatmaps come with a note on the limits of the backtest
    assert any("How to read this backtest" in info.value for info in at.info)
    # the screener only downloads data on demand
    assert any("Press the button" in info.value for info in at.info)


def test_short_history_shows_friendly_error(fake_yfinance):
    fake_yfinance["NEWIPO"] = FakeTicker(n_days=100)
    at = run_app()
    at.text_input[0].set_value("newipo").run()  # input is normalized to upper case
    assert not at.exception
    assert any("trading days of price history" in err.value for err in at.error)


def test_ticker_with_less_than_five_years_works(fake_yfinance):
    fake_yfinance["YOUNG"] = FakeTicker(n_days=425)
    at = run_app()
    at.text_input[0].set_value("YOUNG").run()
    assert not at.exception
    assert not at.error
    assert len(at.get("plotly_chart")) == 6


def test_unknown_ticker_shows_friendly_error(fake_yfinance):
    fake_yfinance["NOPE"] = FakeTicker(n_days=0)
    at = run_app()
    at.text_input[0].set_value("NOPE").run()
    assert not at.exception
    assert any("not found" in err.value for err in at.error)


def test_provider_failure_shows_generic_error(fake_yfinance):
    fake_yfinance["DOWN"] = FakeTicker(history_error=ConnectionError("offline"))
    at = run_app()
    at.text_input[0].set_value("DOWN").run()
    assert not at.exception
    assert any("Yahoo Finance" in err.value for err in at.error)


def test_screener_loads_on_button_press(fake_yfinance):
    at = run_app()
    at.button[0].click().run()
    assert not at.exception
    assert not at.error
    assert any("Data fetched successfully" in s.value for s in at.success)
    assert len(at.dataframe) > 0


def test_smallest_derivative_leverage_works(fake_yfinance):
    # a leverage of 0 used to divide by zero in the knockout barrier
    at = run_app()
    slider = next(s for s in at.slider if s.label == "Leverage of the Derivatives")
    slider.set_value(slider.min).run()
    assert not at.exception
    assert not at.error
    assert len(at.get("plotly_chart")) == 6
