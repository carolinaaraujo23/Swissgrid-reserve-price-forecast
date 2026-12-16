# Swissgrid reserve price forecast

Forecasting the marginal price of Swissgrid's mFRR reserve auctions (Swissgrid name: TRL, tertiary control power)
before their gate closure, and using the forecast to choose the price a bidder offers. CS-433 ML4Science project
(EPFL), in collaboration with Carina Power.

The marginal price of an auction is the price of the most expensive accepted bid (CHF/MW). We forecast it for the
daily (4-hour blocks) and weekly auctions, upwards and downwards, as quantiles (LightGBM, compared with a Ridge and
with the last known price), and a bidder offers one of these quantiles. On the weekly auctions, a
reinforcement-learning bidder that learns directly what to bid is compared with this forecast-based bid.

This README explains how to **install the project and reproduce every result**. The method (protocol, models,
inputs, bidding) is in [METHOD.md](METHOD.md); each folder has its own README.

## 1. Install

Requires [uv](https://docs.astral.sh/uv/); it installs the Python version pinned in `.python-version`.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh                  # macOS / Linux, once
# powershell -c "irm https://astral.sh/uv/install.ps1 | iex"     # Windows

git clone https://github.com/carolinaaraujo23/Swissgrid-reserve-price-forecast.git
cd Swissgrid-reserve-price-forecast
uv sync                     # creates .venv with the exact versions of uv.lock
```

Without uv: `pip install -r requirements.txt` (same versions), then replace `uv run python` by `python` below.
Run every command from the repository root.

## 2. Get the data

The data is **not** stored in git.

1. **Auction offers** (Carina Power): download the parquet files with the link in the project description and
   unpack them so that the layout is `data/raw/offers/auction_type=mFRR/year=2019/data.parquet`, …
2. **External data** (public):

```bash
uv run python -m data.download_day_ahead     # Swiss day-ahead prices -> data/raw/external/day_ahead_ch.parquet
uv run python -m data.download_reservoirs    # Swiss reservoir levels -> data/raw/external/reservoirs_ch.csv
```

Details in [data/README.md](data/README.md).

## 3. Reproduce the results

In this order:

| step | command | time | writes |
|---|---|---|---|
| 1. predictions of the final models (validation and test, every quantile) | `uv run python -m src.models.predict` | a few minutes | `results/quantiles_<period>_<model>.parquet` |
| 2. tests | `uv run pytest` | seconds | — |
| 3. deliverable files of the test period | `uv run python -m src.models.baseline`<br>`uv run python -m src.models.ridge`<br>`uv run python -m src.models.lgbm` | a few minutes | `results/predictions_<model>.parquet`, `results/metrics_<model>.parquet` |
| 4. notebooks, in the order of [notebooks/README.md](notebooks/README.md) | `uv run jupyter lab` | see below | figures in `figures/` |

- The notebooks that compare, bid or use reinforcement learning (`model_comparison`, `quantile_bidding`,
  `carina_comparison`, `factor`, `lgbm_demand_whatif`, `rl_bidding`) read the predictions of step 1 and run in
  minutes.
- The selection notebooks (`ridge`, `lgbm`, `lgbm_external`, `lgbm_tuning`) rerun their walk-forwards and take
  longer.
- LightGBM samples auctions and inputs at random, with its default (fixed) seeds: on the same machine, every run
  gives exactly the same numbers. On another machine or with other library versions they can move slightly (below
  about 0.5% of the loss). The reinforcement-learning results use fixed random seeds.

## 4. Rules every result follows

From the project description:

- **Scope:** mFRR daily and weekly auctions, both directions; anticipated auctions dropped.
- **Target:** the marginal price, the highest accepted bid (CHF/MW), modelled in log10; auctions without
  purchase have no price and are not scored.
- **No leakage:** a forecast for an auction only uses data published before its gate closure. An auction result
  counts as known 2 hours after its own gate closure; external data from their publication time.
- **Periods:** every choice is made on the validation period 2022–2024; the results are reported on the test
  period 2025 → end of the data, used once. Models are retrained every month on the data already published
  (walk-forward).
- **Baseline first:** the last known price of the same series is reported next to every model.

The tests check these rules (for example: perturbing future results must not change past forecasts).

## 5. Repository layout

| folder | content |
|---|---|
| [`data/`](data/README.md) | raw and processed data (git-ignored), download scripts of the external data |
| [`src/`](src/README.md) | all the code: data, features, models (forecast and bidding), evaluation; `utils.py` for the notebooks |
| [`notebooks/`](notebooks/README.md) | analysis notebooks, in reading order; they import their code from `src/` |
| `tests/` | unit tests (`uv run pytest`); tests that need the raw data are skipped without it |
| [`results/`](results/README.md) | predictions (git-ignored) and the prediction contract |
| [`figures/`](figures/README.md) | figures of the report, saved by the notebooks |

## External libraries and data

Libraries (exact versions in `uv.lock` and `requirements.txt`):
[pandas](https://pandas.pydata.org) and [PyArrow](https://arrow.apache.org/docs/python/) (data),
[NumPy](https://numpy.org), [scikit-learn](https://scikit-learn.org) (Ridge, standardisation),
[LightGBM](https://lightgbm.readthedocs.io) (quantile gradient boosting),
[joblib](https://joblib.readthedocs.io) (parallel walk-forwards), [Matplotlib](https://matplotlib.org) (figures),
[Jupyter](https://jupyter.org) (notebooks), [pytest](https://pytest.org) (tests).

Data: the auction offers (Carina Power); Swiss day-ahead prices from [Energy-Charts](https://api.energy-charts.info)
(Fraunhofer ISE, CC BY 4.0); Swiss reservoir levels from the Swiss Federal Office of Energy (BFE, dataset ogd17).
