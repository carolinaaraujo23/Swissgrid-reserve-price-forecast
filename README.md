# Swissgrid reserve price forecast

Forecasting the marginal price of Swissgrid's mFRR reserve auctions (Swissgrid name: TRL, tertiary control power)
before their gate closure, and using the forecast to choose the price a bidder offers. CS-433 ML4Science project
(EPFL), in collaboration with Carina Power.

The marginal price of an auction is the price of the most expensive accepted bid (CHF/MW). We forecast it for the
daily (4-hour blocks) and weekly auctions, upwards and downwards. The forecast is a set of quantiles of the price
(LightGBM trained with the pinball loss), compared with a Ridge and with the last known price; a bidder then offers
one of these quantiles.

**Start with [`notebooks/models_overview.ipynb`](notebooks/models_overview.ipynb)**: the method, the models and the
order in which to read the notebooks.

## Setup

Requires [uv](https://docs.astral.sh/uv/). The Python version is pinned in `.python-version` and uv installs it.

```bash
# install uv (once)
curl -LsSf https://astral.sh/uv/install.sh | sh                  # macOS / Linux
# powershell -c "irm https://astral.sh/uv/install.ps1 | iex"     # Windows

git clone https://github.com/carolinaaraujo23/Swissgrid-reserve-price-forecast.git
cd Swissgrid-reserve-price-forecast
uv sync                     # creates .venv with the exact versions of uv.lock
```

Without uv: `pip install -r requirements.txt` (same versions, exported from `uv.lock`), then run the commands below
with `python` instead of `uv run python`.

Run everything from the repository root, through uv: `uv run jupyter lab`, `uv run pytest`,
`uv run python -m src.<module>`.

## Data

The data is not stored in git.

Reserve auctions (Carina Power). Download the parquet files with the link of the project description (ask Carina
Power for a new link if it has expired) and unpack them so that the layout is:

```
data/raw/offers/auction_type=mFRR/year=2019/data.parquet
...
data/raw/offers/auction_type=aFRR/year=2026/data.parquet
```

External data (public, used by the final LightGBM and by `lgbm_external.ipynb`):

```bash
uv run python -m data.download_day_ahead     # Swiss day-ahead prices -> data/raw/external/day_ahead_ch.parquet
uv run python -m data.download_reservoirs    # Swiss reservoir levels -> data/raw/external/reservoirs_ch.csv
```

Each row of the raw data is one bid. `src/data/data.py` aggregates them into one row per auction, with the target
and the time from which the result is known:

```python
from src.data.data import build_auctions, prepare_auctions

auctions = build_auctions(product="mFRR")                     # reads data/raw/offers, drops anticipated auctions
auctions = prepare_auctions(auctions, ("daily", "weekly"))    # keeps these frequencies, drops the KORR correction auction
```

Columns of the auction table (team convention, used in every module and notebook):

| column | meaning |
|---|---|
| `auction_id` | as in the raw data |
| `date`, `direction`, `freq`, `block` | delivery date, up/down, `daily`/`weekly`, 4-hour block (`''` for weekly) |
| `gc` | gate closure time (UTC) |
| `n_bids`, `n_accepted`, `offered`, `awarded` | bids submitted / accepted, volume offered / bought (MW) |
| `supply_ratio` | `offered / awarded` (`NaN` when nothing was bought) |
| `holiday_share`, `day_of_week`, `day_type` | calendar columns of the raw data |
| `marginal` | marginal price: highest accepted bid (CHF/MW); `NaN` when nothing was bought |
| `y` | `log10(marginal)`, the modelling target |
| `avail` | `gc` + 2 hours: the time from which the result of this auction may be used as an input |
| `series` | `freq\|direction\|block` (block `week` for weekly auctions): the same product repeated over time |

Auctions without purchase (no-buy) are kept with `y = NaN`: they get a prediction but are not scored.
`TRL_19_KW42_KORR_up` is a second (correction) auction of the same week; `prepare_auctions` drops it.

## Reproduce the results

From the repository root, once the data is in place:

| step | command | time |
|---|---|---|
| 1. predictions of the final models (validation and test, every quantile), read by the evaluation notebooks | `uv run python -m src.models.predict` | several minutes |
| 2. deliverable files of the test period (`results/predictions_<model>.parquet`, `results/metrics_<model>.parquet`) | `uv run python -m src.models.baseline`, `uv run python -m src.models.ridge`, `uv run python -m src.models.lgbm` | a few minutes |
| 3. notebooks, in this order | see below | |
| 4. tests | `uv run pytest` | under a minute |

Notebooks (`notebooks/`), in the order of the analysis:

| notebook | content |
|---|---|
| `models_overview.ipynb` | method, models, inputs and choices: read first |
| `data_exploration.ipynb` | what in the data matters for the forecast |
| `ridge.ipynb` | Ridge: starting point, inputs and penalty, chosen on the validation period |
| `lgbm.ipynb` | LightGBM: starting point and inputs |
| `lgbm_external.ipynb` | LightGBM: external data (day-ahead prices, reservoir levels), with an audit of publication times |
| `lgbm_tuning.ipynb` | LightGBM: hyperparameters, recent-sample weighting, training window |
| `model_comparison.ipynb` | test period: forecast errors, significance, worst errors, inputs used |
| `quantile_bidding.ipynb` | test period: which quantile to bid and the revenue of a bidder |
| `lgbm_demand_whatif.ipynb` | aside: what if the volume demanded by Swissgrid were known before the gate closure |
| `carina_comparison.ipynb` | aside: our bids against the factor rule used by Carina Power |

The selection notebooks (`ridge`, `lgbm`, `lgbm_external`, `lgbm_tuning`) rerun their walk-forwards and take a
while; `model_comparison`, `quantile_bidding` and `carina_comparison` only read the predictions of step 1.

## Code organisation

```
data/
  raw/                 original data, read-only (git-ignored)
  processed/           derived tables (git-ignored)
  download_*.py        download of the external data
src/
  data/data.py         auction table and target (team convention)
  features/            lags.py: leakage-safe lag; build_features.py: inputs from past auctions;
                       external.py: day-ahead prices and reservoir levels, from their publication time
  evaluation/          evaluation.py: walk-forward splits, metrics, evaluator, prediction validator;
                       analysis.py: per-auction errors, paired differences, block bootstrap
  models/              baseline.py, ridge.py, lgbm.py: the three models (final settings as constants);
                       predict.py: predictions of the final models; parallel.py: walk-forward on several cores;
                       bidding.py: revenue of a bid, two-step strategy; calibration.py: share of prices below
                       each quantile; factor.py: factor rule of Carina Power; tuning.py: helpers of lgbm_tuning
notebooks/             analysis notebooks (see above); they import their code from src/
tests/                 unit tests (pytest)
results/               predictions and metric tables (parquet files git-ignored); PREDICTION_CONTRACT.md
figures/               figures of the notebooks
reports/               final report
```

`data/export.ipynb` and `results/export.ipynb` are small utilities that export tables to CSV / Excel; they are
not part of the pipeline.

## Evaluation

Every model is scored with the same code (`src/evaluation/evaluation.py`), on log10 prices:

- `WalkForwardSplitter`: one month at a time; the training data only contains results known before the month
  starts (`avail < month start`).
- `Evaluator`: MAE, RMSE, pinball loss (q10, q50, q90) and p10–p90 coverage, by `freq × direction`, on the auctions
  with a price.
- `PredictionValidator`: checks a prediction file against `results/PREDICTION_CONTRACT.md` (columns, no NaN,
  positive prices, p10 ≤ prediction ≤ p90, one prediction per test auction).

Validation period 2022–2024 for every choice; test period 2025 → end of the data, used once.

## Tests

```bash
uv run pytest                              # everything
uv run pytest tests/test_leakage.py        # one file
```

| file | what it checks |
|---|---|
| `test_data.py` | auction table against the statement counts, duplicates, UTC, no-buy handling, series keys |
| `test_leakage.py` | leakage-safe lag: same sitting, exact 2-hour boundary, same series only, future perturbation |
| `test_features.py`, `test_external.py` | inputs from past auctions and external data: values, publication times, future perturbation |
| `test_evaluation.py`, `test_analysis.py` | metrics, walk-forward boundaries, evaluator, validator, per-auction errors, block bootstrap |
| `test_baseline.py`, `test_lgbm.py` | baseline and LightGBM: forecasts, quantile order, future perturbation |
| `test_parallel.py`, `test_predict.py` | parallel walk-forward equals the sequential one; prediction files |
| `test_bidding.py`, `test_calibration.py`, `test_factor.py`, `test_tuning.py` | revenue of a bid, two-step strategy, calibration, factor rule, tuning helpers |

Tests that need the raw data are skipped when `data/raw/offers` is missing.

## Project rules

From the project description, for every model:

- Scope: daily and weekly auctions, both directions; anticipated auctions dropped.
- Target: `marginal_price` = highest `power_price` among the accepted bids of an auction; auctions without an
  accepted bid have no target and are not scored. Work in log10 of the price.
- No leakage: a prediction for auction A only uses data published before A's gate closure. An auction result
  counts as known 2 hours after its own gate closure, so auctions closing in the same sitting never see each other.
- Walk-forward evaluation: test period 2025-01-01 to the end of the data; before each test month, retrain only on
  data already known.
- Baseline first: the previous known auction of the same series, reported next to every model.
- Metrics by frequency and direction: MAE and RMSE of `log10(pred) − log10(actual)`; for quantile forecasts,
  p10–p90 coverage (target 80%) and pinball loss.

## Deliverable

One row per test auction, in `results/predictions_<model>.parquet` (step 2 above):

| column | meaning |
|---|---|
| `auction_id` | as in the data |
| `marginal_price_pred` | point forecast (CHF/MW) |
| `marginal_price_p10`, `marginal_price_p90` | 10% and 90% quantiles |
| `model` | short model name |

## External libraries and data

Libraries (exact versions in `uv.lock` and `requirements.txt`):
[pandas](https://pandas.pydata.org) and [PyArrow](https://arrow.apache.org/docs/python/) (data),
[NumPy](https://numpy.org), [scikit-learn](https://scikit-learn.org) (Ridge, standardisation),
[LightGBM](https://lightgbm.readthedocs.io) (quantile gradient boosting),
[joblib](https://joblib.readthedocs.io) (parallel walk-forwards), [Matplotlib](https://matplotlib.org) (figures),
[Jupyter](https://jupyter.org) (notebooks), [pytest](https://pytest.org) (tests).

Data:
- reserve auction bids: Swissgrid, provided by Carina Power;
- Swiss day-ahead prices: [Energy-Charts](https://www.energy-charts.info) (Fraunhofer ISE), CC BY 4.0;
- Swiss reservoir levels: Swiss Federal Office of Energy (BFE), dataset ogd17 on
  [opendata.swiss](https://opendata.swiss).
