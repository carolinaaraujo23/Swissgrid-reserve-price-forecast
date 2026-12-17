# Swissgrid reserve price forecast

Forecasting the marginal price of Swissgrid's mFRR reserve auctions (Swissgrid name: TRL, tertiary control power)
before their gate closure, and using the forecast to choose the price a bidder offers. CS-433 ML4Science project
(EPFL), in collaboration with Carina Power.

The marginal price of an auction is the price of the most expensive accepted bid (CHF/MW). We forecast it for the
daily (4-hour blocks) and weekly auctions, upwards and downwards, as quantiles (LightGBM, compared with a Ridge and
with the last known price), and a bidder offers one of these quantiles. On the weekly auctions, a
reinforcement-learning bidder that learns directly what to bid is compared with this forecast-based bid.

This README explains how to **install the project and reproduce every result**. The method (protocol, models,
inputs, bidding) is in [METHOD.md](METHOD.md); the predictions and their contract are described in
[results/README.md](results/README.md).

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

What is created locally in `data/` (nothing of it is in git, only the scripts):

| path | what | how to get it |
|---|---|---|
| `raw/offers/` | Swissgrid reserve offers from Carina Power (`auction_type=…/year=…/data.parquet`) | download with the link of the project description, then unpack here |
| `raw/external/day_ahead_ch.parquet` | Swiss day-ahead prices (Energy-Charts, hourly) | `uv run python -m data.download_day_ahead` |
| `raw/external/reservoirs_ch.csv` | Swiss reservoir levels (BFE, weekly) | `uv run python -m data.download_reservoirs` |
| `processed/` | tables built from the raw data, e.g. `auctions_mFRR.parquet` | `uv run python -m src.data.data` |

`data/export.ipynb` exports the day-ahead prices to CSV / Excel in `processed/`, to look at them outside Python.

## 3. Reproduce the results

In this order:

| step | command | time | writes |
|---|---|---|---|
| 1. predictions of the final models (validation and test, every quantile) | `uv run python -m src.models.predict` | a few minutes | `results/quantiles_<period>_<model>.parquet` |
| 2. tests | `uv run pytest` | seconds | — |
| 3. deliverable files of the test period | `uv run python -m src.models.baseline`<br>`uv run python -m src.models.ridge`<br>`uv run python -m src.models.lgbm` | a few minutes | `results/predictions_<model>.parquet`, `results/metrics_<model>.parquet` |
| 4. notebooks, in the order of section 5 | `uv run jupyter lab` | see below | figures in `figures/` |

- The notebooks that evaluate, bid or use reinforcement learning (`forecast_evaluation`, `quantile_bidding`,
  `factor`, `lgbm_demand_whatif`, `rl_bidding`) read the predictions of step 1 and run in minutes.
- The selection notebooks (`ridge`, `lgbm`, `lgbm_external`, `lgbm_tuning`) rerun their walk-forwards and take
  longer.
- LightGBM samples auctions and inputs at random, with its fixed default seeds and one thread per model: rerunning
  gives exactly the same numbers on the same machine. The library versions are pinned (`uv.lock`), but LightGBM is
  compiled code, so on another operating system or processor the numbers can differ slightly (below about 0.5% of
  the loss), without changing any conclusion. The reinforcement-learning results use fixed random seeds.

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
| `data/` | raw and processed data (git-ignored, section 2), download scripts of the external data |
| `src/` | all the code: data, features, models (forecast and bidding), evaluation; the notebooks only import from here |
| `notebooks/` | analysis notebooks, in the reading order below |
| `tests/` | unit tests (`uv run pytest`); tests that need the raw data are skipped without it |
| [`results/`](results/README.md) | predictions and bids (git-ignored) and the prediction contract |
| `figures/` | figures of the report, saved by the notebooks (rerun a notebook to recreate its figures) |

### Notebooks

Start Jupyter from the repository root (`uv run jupyter lab`). Suggested reading order:

| # | notebook | question |
|---|---|---|
| 1 | `data_exploration.ipynb` | what in the data shapes how we model and bid |
| 2 | `ridge.ipynb` | Ridge model: inputs and penalty chosen on validation 2022–2024 |
| 3 | `lgbm.ipynb` | LightGBM quantile model: inputs chosen on validation |
| 4 | `lgbm_external.ipynb` | do day-ahead prices or reservoir levels help LightGBM? |
| 5 | `lgbm_tuning.ipynb` | LightGBM hyperparameters |
| 6 | `forecast_evaluation.ipynb` | choice of the final model (validation), then the test period: how good, significant, which inputs it uses |
| 7 | `quantile_bidding.ipynb` | which forecast quantile to bid to earn the most |
| 8 | `factor.ipynb` | our quantile bids against factor rules (a share of the last known or predicted price) |
| 9 | `carina_comparison.ipynb` | first version of the factor comparison, replaced by `factor.ipynb` |
| 10 | `lgbm_demand_whatif.ipynb` | how much better if the demanded volume were known in advance |
| 11 | `rl_bidding.ipynb` | can a reinforcement-learning bidder beat simple rules on the weekly auctions? |

### Code (`src/`)

```
data (auction table) → features (inputs known before the gate closure) → models (forecast, then bid) → evaluation
```

Rule everywhere: an auction may only use results already published at its gate closure (`avail = gc + 2 h`).

| file | what | main functions |
|---|---|---|
| `data/data.py` | auction table: one row per auction, built from the raw offers | `build_auctions`, `prepare_auctions` |
| `features/lags.py` | last price of the same series already published | `LeakageSafeLag` |
| `features/build_features.py` | inputs from past auctions: lags, rolling statistics, calendar, other direction, weekly price, volumes bought | `build_features`, `add_model_features` |
| `features/external.py` | Swiss day-ahead prices and reservoir levels, from their publication time | `add_day_ahead_features`, `add_reservoir_features` |
| `models/baseline.py` | last known price of the same series | `PreviousKnownAuctionBaseline` |
| `models/ridge.py` | Ridge model, final inputs and penalty | `walk_forward_ridge_selected` |
| `models/lgbm.py` | LightGBM quantile models, final inputs and parameters | `walk_forward_lgbm_selected` |
| `models/parallel.py` | walk-forward on several cores, one job per month | `walk_forward_parallel` |
| `models/predict.py` | runs both final models and saves their predictions in `results/` | `load_predictions` |
| `models/tuning.py` | helpers of the LightGBM tuning and selection tables | `make_factory`, `pinball_table` |
| `models/calibration.py` | share of prices below each predicted quantile | `observed_frequency` |
| `models/bidding.py` | revenue of a bid (accepted at or below the marginal price), one- and two-step strategies | `paid`, `revenue_share`, `two_step` |
| `models/factor.py` | factor rule: last price × a factor chosen on past months | `factor_bids`, `best_factor` |
| `models/bidders.py` | weekly table for the RL bidders, their score and two hindsight ceilings | `weekly_auctions`, `share` |
| `models/rl_bidder.py` | RL bidder (contextual bandit) for the weekly auctions | `rl_bid` |
| `evaluation/evaluation.py` | metrics, monthly walk-forward splits, evaluator, prediction validator | `Evaluator`, `WalkForwardSplitter`, `to_contract` |
| `evaluation/analysis.py` | errors auction by auction, paired differences, block bootstrap | `compare_models`, `per_auction_errors` |
| `utils.py` | small helpers of the notebooks (tables, plots, RL loops), grouped by notebook | |

## External libraries and data

Libraries (exact versions in `uv.lock` and `requirements.txt`):
[pandas](https://pandas.pydata.org) and [PyArrow](https://arrow.apache.org/docs/python/) (data),
[NumPy](https://numpy.org), [scikit-learn](https://scikit-learn.org) (Ridge, standardisation),
[LightGBM](https://lightgbm.readthedocs.io) (quantile gradient boosting),
[joblib](https://joblib.readthedocs.io) (parallel walk-forwards), [Matplotlib](https://matplotlib.org) (figures),
[Jupyter](https://jupyter.org) (notebooks), [pytest](https://pytest.org) (tests).

Data: the auction offers (Carina Power); Swiss day-ahead prices from [Energy-Charts](https://api.energy-charts.info)
(Fraunhofer ISE, CC BY 4.0); Swiss reservoir levels from the Swiss Federal Office of Energy (BFE, dataset ogd17).
