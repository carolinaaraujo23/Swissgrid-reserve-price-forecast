# src

All the code of the project; the notebooks only import from here. The flow is:

```
data (auction table) → features (inputs known before the gate closure) → models (forecast, then bid) → evaluation
```

**Rule everywhere:** an auction may only use results already published at its gate closure
(`avail = gc + 2 h`), so a forecast never sees the future.

## data/

| File | What | Main functions |
|---|---|---|
| `data.py` | auction table: one row per auction, built from the raw offers | `build_auctions`, `prepare_auctions` |

## features/

| File | What | Main functions |
|---|---|---|
| `lags.py` | last price of the same series already published | `LeakageSafeLag` |
| `build_features.py` | inputs from past auctions: lags, rolling statistics, calendar, other direction, weekly price, volumes bought | `build_features`, `add_model_features` |
| `external.py` | Swiss day-ahead prices and reservoir levels, from their publication time | `add_day_ahead_features`, `add_reservoir_features` |

## models/

Forecasting the marginal price:

| File | What | Main functions |
|---|---|---|
| `baseline.py` | last known price of the same series | `PreviousKnownAuctionBaseline` |
| `ridge.py` | Ridge model, final inputs and penalty | `walk_forward_ridge_selected` |
| `lgbm.py` | LightGBM quantile models, final inputs and parameters | `walk_forward_lgbm_selected` |
| `parallel.py` | walk-forward on several cores, one job per month | `walk_forward_parallel` |
| `predict.py` | runs both final models and saves their predictions in `results/` | `load_predictions` (`uv run python -m src.models.predict`) |
| `tuning.py` | helpers of the LightGBM tuning and selection tables | `make_factory`, `pinball_table` |
| `calibration.py` | share of prices below each predicted quantile | `observed_frequency` |

Bidding with the forecasts:

| File | What | Main functions |
|---|---|---|
| `bidding.py` | revenue of a bid (accepted at or below the marginal price), one- and two-step strategies | `paid`, `revenue_share`, `two_step` |
| `factor.py` | Carina Power's factor rule: last price × a factor chosen on past months | `factor_bids`, `best_factor` |
| `bidders.py` | weekly table for the RL bidders, their score and two hindsight ceilings | `weekly_auctions`, `share` |
| `rl_bidder.py` | RL bidder (contextual bandit) for the weekly auctions | `rl_bid` |

## evaluation/

| File | What | Main functions |
|---|---|---|
| `evaluation.py` | metrics, monthly walk-forward splits, evaluator, prediction validator (contract in `results/README.md`) | `Evaluator`, `WalkForwardSplitter`, `to_contract` |
| `analysis.py` | errors auction by auction, paired differences, block bootstrap | `compare_models`, `per_auction_errors` |

## utils.py

Small helpers of the notebooks (tables, plots, RL loops), grouped by the notebook that uses them.
