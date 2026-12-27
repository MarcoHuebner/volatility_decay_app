# Volatility Decay Visualizations with Streamlit (and Dash)

[![Streamlit App Build](https://github.com/MarcoHuebner/volatility_decay_app/actions/workflows/run-tests.yaml/badge.svg)](https://github.com/MarcoHuebner/volatility_decay_app/actions/workflows/run-tests.yaml)

This project contains visualizations of the volatility decay phenomenon as well as calculations regarding the Kelly criterion to deal with volatility decay. It is based on the [volatility decay equation](https://www.reddit.com/r/HFEA/comments/tue7n6/the_volatility_decay_equation_with_verification/) as well as a [paper](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1664823) and corresponding [blogpost](https://www.afrugaldoctor.com/home/leveraged-etfs-and-volatility-decay-part-2) dealing with leveraged (ETF) investing and in the light of the [Kelly criterion](https://rhsfinancial.com/2017/06/20/line-aggressive-crazy-leverage/). The project is built with and hosted on [Streamlit](https://volatilitydecayapp.streamlit.app/) and was initially built with Dash.

[![Volatility Decay Plot](assets/volatility_decay_plot.png)](https://volatilitydecayapp.streamlit.app/)

## Installation

The project is managed with [uv](https://docs.astral.sh/uv/). All dependencies are declared in `pyproject.toml` and pinned in `uv.lock`, which is used locally, in the CI and by Streamlit Community Cloud. Start the app with

```bash
uv run streamlit run volatility_decay_app.py
```

which creates a virtual environment in `.venv` on first use. To install into another active environment (e.g. conda) instead, use `uv export --no-hashes | uv pip install -r -`.

Run the checks of the CI locally with

```bash
uv run ruff check .           # linter, add --fix to fix findings
uv run ruff format --check .  # formatter, omit --check to reformat
uv run pytest                 # offline test suite
```

To update the pinned versions, run `uv lock --upgrade`. Streamlit settings (security defaults, error display, telemetry) live in `.streamlit/config.toml`.

Market data comes from Yahoo Finance via `yfinance`, which is the default and needs no configuration.

### Optional: Finnhub data provider

The repository also contains an optional [Finnhub](https://finnhub.io) provider (`vol_decay/utils/finnhub_provider.py`), which is neither installed nor imported by default. To use it, install the extra via `uv sync --extra finnhub` and set `VOL_DECAY_DATA_PROVIDER=finnhub` and `FINNHUB_API_KEY=...` as environment variables, in a local `.env` file (never committed) or in the Streamlit secrets. Note that Finnhub's free plan does not include the historical daily candles the app needs, so this provider requires a paid plan; the app shows a corresponding message otherwise.

### Legacy Dash app

The initial Dash version is kept for reference in `legacy/volatility_decay_dash_app.py`. It is standalone and not maintained or tested; its requirements are given in the initial docstring.

### Updating the asset list

The stock universe of the screener is defined in `assets/symbols_list.txt` as a space-separated list of Yahoo Finance ticker symbols. Edit this file to add or remove assets; symbols without data are skipped.

## License

This project is licensed under the [MIT License](LICENSE).
