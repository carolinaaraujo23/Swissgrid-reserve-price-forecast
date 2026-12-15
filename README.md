# Swissgrid reserve price forecast

Forecasting the marginal price of Swissgrid's mFRR reserve auctions (Swissgrid name: TRL, tertiary control power)
before their gate closure, and using the forecast to choose the price a bidder offers. CS-433 ML4Science project
(EPFL), in collaboration with Carina Power.

The marginal price of an auction is the price of the most expensive accepted bid (CHF/MW). We forecast it for the
daily (4-hour blocks) and weekly auctions, upwards and downwards. The forecast is a set of quantiles of the price
(LightGBM trained with the pinball loss), compared with a Ridge and with the last known price; a bidder then offers
one of these quantiles. On the weekly auctions, a reinforcement-learning bidder (contextual bandit) that learns
directly what to bid is compared with this forecast-based bid.

The daily and the weekly auctions are modelled separately: every choice is made for each frequency on its own, as
the data exploration shows two different markets.

Pipeline:
1. explore the data to see what matters for the forecast;
2. choose the inputs and settings of two models, LightGBM and a Ridge, on a validation period;
3. compare their forecasts with the last known price on a test period;
4. choose which quantile to bid and measure the revenue;
5. on the weekly auctions, compare with a bidder that learns what to bid (reinforcement learning).

Each folder has its own README: [`data/`](data/README.md), [`src/`](src/README.md),
[`notebooks/`](notebooks/README.md) (reading order), [`results/`](results/README.md) (prediction files and
contract), [`figures/`](figures/README.md).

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

The data is **not** stored in git. Download the parquet files with the link in the project description and unpack
them so that the layout is:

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

## Project rules

From the project description, for every model:

- Scope: daily and weekly auctions, both directions; anticipated auctions dropped.
- Target: `marginal_price` = highest `power_price` among the accepted bids of an auction; auctions without an
  accepted bid have no target and are not scored. Work in log10 of the price.
- No leakage: a prediction for auction A only uses data published before A's gate closure. An auction result
  counts as known 2 hours after its own gate closure, so auctions closing in the same sitting never see each other;
  external data count from their publication time (audit in `lgbm_external.ipynb`).
- Walk-forward evaluation: test period 2025-01-01 to the end of the data; before each test month, retrain only on
  data already known.
- Baseline first: the previous known auction of the same series, reported next to every model.
- Metrics by frequency and direction: MAE and RMSE of `log10(pred) − log10(actual)`; for quantile forecasts,
  p10–p90 coverage (target 80%) and pinball loss.

Periods: validation 2022–2024 for every choice; test 2025 → end of the data, used once, to report the results.
In 2024 Swissgrid bought most of the reserve in the weekly auctions and almost no daily auction has a price, so the
daily validation rests mostly on 2022–2023; the weekly validation covers the three years.

## Protocol

Training:
- Monthly walk-forward (`WalkForwardSplitter`): before each month, every model is retrained on all the auctions
  already published (`avail` before the month starts), from the start of the data; the month is predicted, then
  the window moves one month forward. Validation and test use the same procedure.
- One model per frequency and direction (daily upwards, daily downwards, weekly upwards, weekly downwards).

One rule for every modelling choice: a change is kept if it lowers the mean pinball loss (q10, q50, q90; averaged
over the auctions, the three quantiles and the two directions of the frequency) on the validation period. The
pinball loss judges the quantiles themselves, which is what the bids use; the coverage is only a diagnostic. The
revenue is used for one choice only: the bid quantile.

Procedure, the same for both models and done separately for each frequency:
1. Starting point: a few simple variants (inputs, target, grouping) are compared; one is chosen.
2. Adding inputs: the candidate groups of inputs are added one at a time; a group that lowers the loss is kept and
   becomes part of the reference.
3. Removing inputs: every group of the model is removed in turn; the group whose removal lowers the loss the most
   is removed, and the step is repeated until no removal helps.
4. External data: the Swiss day-ahead prices and reservoir levels are added to the selected inputs (the Ridge
   tests only the day-ahead prices, the source kept for LightGBM).
5. Hyperparameters: `alpha` for the Ridge (grid 0.1 … 10,000); for LightGBM one parameter at a time around the
   defaults, then recent-sample weighting and training window. Only the best single change is kept: combining the
   best value of each parameter would mostly fit the noise of the validation period.
6. Bid quantile: chosen on the revenue (see Bidding).

Noise: LightGBM samples auctions and inputs at random (`subsample`, `colsample_bytree`), so differences below about
0.5% of the loss are within its run-to-run noise. Several kept changes are that small (the day-ahead inputs,
`subsample = 0.6`, the 24-month weighting): they are kept to apply the same rule to every choice, and their effect
on the forecasts is negligible.

## Metrics

Forecast, per frequency and direction, on the auctions with a price, on log10 prices:
- MAE of the prediction (p50 for LightGBM, the prediction itself for the Ridge);
- RMSE: like the MAE, but large errors weigh more;
- pinball loss of q10, q50 and q90: for q10, a prediction above the actual price costs 9 times more than one
  below, so the best p10 is a price exceeded about 90% of the time; q50 weighs both sides equally (half the MAE);
  q90 is the mirror of q10. The mean pinball loss averages the three quantiles;
- coverage: share of actual prices between p10 and p90 (target 80%).

Revenue (`src/models/bidding.py`), for the bidder of the Bidding section:
- a bid is paid its own price if it is at or below the marginal price, nothing otherwise (no-buy auctions pay
  nothing);
- share of the perfect revenue: revenue divided by the revenue of bidding exactly the marginal price;
- share of the weeks where the weekly bid is won.

## Models

Baseline (`src/models/baseline.py`): the last known price of the same series (`lag1`). It is the reference every
model must beat.

Ridge, `ridge_selected` (`src/models/ridge.py`): linear regression with an L2 penalty. Every input is rescaled to
mean 0 and standard deviation 1 on the training data, so that the penalty treats all inputs equally. Training
auctions with missing inputs are dropped; auctions to predict are kept (every auction needs a prediction): their
missing lags are copied from the previous lag and, if none is known, filled with the training median. It predicts
the change from the last known price, `y − lag1`. It gives one value; its p10 … p90 are that value plus the
quantiles of its training errors, a fixed margin that cannot adapt to calm and volatile periods.

| | daily | weekly |
|---|---|---|
| starting point | `ridge_allfeats_delta` (lags + block and day-type one-hots) | `ridge_lags3_delta` (lags) |
| inputs | `lag2`, `lag3`, block and day-type one-hots, `lag_std`, `other_lag1`, `other_gap`, day-of-week and month one-hots | `lag1`–`lag3`, `lag_std`, month one-hots |
| day-ahead prices | tested, not kept | tested, not kept |
| `alpha` | 3000 | 100 |

LightGBM, `lgbm_selected` (`src/models/lgbm.py`, the final model): gradient-boosted trees trained with the pinball
loss, one model per quantile level; the quantiles are sorted so that they never cross. It predicts the change from
the last known price, `y − lag1`: trees can only predict values seen in training, so a model of the price level
could not follow prices to new levels, while the change stays in a similar range every year. The number of trees
(100 / 300 / 600) is chosen every month on the last 3 months of the training data; always 100 in the weekly
auctions (too few auctions to choose it).

| | daily | weekly |
|---|---|---|
| starting point | `lgbm_onehots_delta` (lags + block and day-type one-hots) | `lgbm_lags_delta` (lags) |
| inputs | 29: lags, block and day-type one-hots, lag features, weekly price, rolling statistics, day of week, month, awarded quantities, day-ahead prices | 11: lags, lag features, `weekly_lag1`, month, day-ahead prices |
| change from the defaults | `subsample = 0.6` | weight of an auction halved every 24 months |

Defaults: `learning_rate = 0.05`, `num_leaves = 15`, `min_child_samples = 50`, `subsample = 0.8`
(`subsample_freq = 1`), `colsample_bytree = 0.8`.

Other variants kept in the code: the starting points of the Ridge (`ridge_lags3`, `ridge_lags3_delta`,
`ridge_allfeats_delta`, `ridge_lags3_delta_per_series`), runnable with `uv run python -m src.models.ridge <name>`.

## Inputs

Prices are log10 prices. ✓: input of the final model; "tested": tested in the selection and not kept; empty: not
relevant (constant in that frequency) or not tested. Inputs constant in a frequency (e.g. `day_of_week` and
`weekly_gap` in the weekly auctions) are left out of that frequency's model.

| input | description | LightGBM daily | LightGBM weekly | Ridge daily | Ridge weekly |
|---|---|---|---|---|---|
| `lag1`, `lag2`, `lag3` | last three known prices of the same series (no-buy auctions skipped) | ✓ | ✓ | `lag2`, `lag3` | ✓ |
| `mom1`, `mom2` | `lag1 − lag2`, `lag2 − lag3`: recent movement of the price | ✓ | ✓ | | |
| `lag_mean`, `lag_std` | mean and standard deviation of `lag1`–`lag3` | ✓ | ✓ | `lag_std` | `lag_std` |
| `block_*` | one-hot of the 4-hour block | ✓ | | ✓ | |
| `daytype_*` | one-hot of the day type: workday, Saturday, Sunday or holiday | ✓ | | ✓ | |
| `day_of_week`, `month` | day of the week (0–6) and month (1–12); one-hots `dow_*`, `month_*` for the Ridge | ✓ | `month` | ✓ | `month_*` |
| `holiday_share` | share of holidays in the delivery period | tested | | | |
| `other_lag1`, `other_gap` | last known price of the opposite direction (same block); `other_lag1 − lag1` | tested | tested | ✓ | tested |
| `ratio_lag1` | log10(offered / awarded) of the last known auction | tested | tested | tested | tested |
| `weekly_lag1`, `weekly_gap` | last known weekly price of the same direction; `weekly_lag1 − lag1` | ✓ | `weekly_lag1` | tested | tested |
| `roll_mean7/30`, `roll_std7/30` | mean and standard deviation of the last 7 / 30 known prices of the series | ✓ | tested | tested | tested |
| `gap_mean7`, `gap_mean30`, `gap_roll_mean7_30` | `lag1` minus the rolling means, `roll_mean7 − roll_mean30` | tested | tested | tested | tested |
| `awarded_last`, `weekly_awarded_last` | MW bought in the last known auction of the series and in the last known weekly auction | ✓ | | tested | tested |
| `da_ch_last`, `da_ch_mean7`, `da_ch_block` | Swiss day-ahead price: last published delivery day, mean of the last 7, same 4-hour block | ✓ | `da_ch_last`, `da_ch_mean7` | tested | tested |
| `res_fill`, `res_change4`, `res_anomaly` | Swiss reservoir filling level, its 4-week change, its gap to the mean of the same week | tested | tested | | |

## Bidding

- Pay-as-bid: a bid is accepted if it is at or below the marginal price, and is then paid its own price. Bidding the
  quantile `q_τ` is rejected with probability `τ`, so the expected revenue is about `q_τ (1 − τ)`: the best bid
  trades a higher price against more rejections (`quantile_bidding.ipynb` § 1–2).
- The bidder has 2 MW per direction: 1 MW in every daily auction, and 1 MW first in the weekly auction, sold in the
  daily auctions of the week if the weekly bid is rejected (two-step strategy, `src/models/bidding.py`).
- The bid quantile is chosen on the validation period, separately for the daily and the weekly auctions, by
  maximising the revenue of each kind of auction: p15 in daily and p5 in weekly for LightGBM. The revenue of the
  bidder is then computed with the two-step strategy.

**Reinforcement learning (weekly auctions only, `rl_bidding.ipynb`).** Our 1 MW bid does not move the price, so
this week's bid does not change next week's situation: the problem is a contextual bandit. The agent bids a factor
times the last known price; its context is how that price had just moved (fell / stable / rose), and it keeps the
average reward of each (context, factor). Two versions: *real RL* learns only from its own accepted or rejected
bids; the *full-information learner* uses the published price to learn about every factor at once. Its settings
are chosen per direction on validation; it is compared, 1 MW and a rejected bid earning nothing, with LightGBM's
weekly p5 bid, Carina Power's factor rule (`src/models/factor.py`) and the last known price. Code:
`src/models/rl_bidder.py`, `src/models/bidders.py`.

## Tried and not kept

| what | where | why not kept |
|---|---|---|
| reservoir levels | `lgbm_external.ipynb` | no stable relation with the price; worse in daily |
| day-ahead prices for the Ridge | `ridge.ipynb` | worse in daily, no gain in weekly: their relation with the price is not linear |
| supply ratio, gaps to rolling means, holiday share | `lgbm.ipynb`, `ridge.ipynb` | no gain, or removed in the second pass |
| shorter training windows, stronger recent weighting | `lgbm_tuning.ipynb` | worse, except a 24-month half-life in weekly |
| rolling recalibration of the quantiles | `quantile_bidding.ipynb`, Future work | better calibration, no more revenue |
| linear quantile regression, two-stage model for price jumps | `quantile_bidding.ipynb`, Future work | tried on an earlier model, no gain over LightGBM |
| volume demanded by Swissgrid | `lgbm_demand_whatif.ipynb` | what-if only: known after the gate closure |
| choosing the weekly quantile with the fallback to daily | `quantile_bidding.ipynb`, Future work | same choice on validation; a higher quantile would have paid more on test |
| more RL contexts (5 instead of 3) | `rl_bidding.ipynb` § 5 | worse on validation: each context gets too few weeks to learn from |
| LightGBM's forecast as the RL context | `rl_bidding.ipynb` § 8 | helps upwards only (76.7 % against 76.0 % on test) |

## Reproduce the results

From the repository root, once the data is in place:

| step | command | time |
|---|---|---|
| 1. predictions of the final models (validation and test, every quantile), read by the evaluation notebooks | `uv run python -m src.models.predict` | several minutes |
| 2. deliverable files of the test period (`results/predictions_<model>.parquet`, `results/metrics_<model>.parquet`) | `uv run python -m src.models.baseline`, `uv run python -m src.models.ridge`, `uv run python -m src.models.lgbm` | a few minutes |
| 3. notebooks, in the order of [`notebooks/README.md`](notebooks/README.md) | `uv run jupyter lab` | |
| 4. tests | `uv run pytest` | under a minute |

The selection notebooks (`ridge`, `lgbm`, `lgbm_external`, `lgbm_tuning`) rerun their walk-forwards and take a
while; `model_comparison`, `quantile_bidding`, `carina_comparison`, `lgbm_demand_whatif` and `rl_bidding` read the
predictions of step 1.

## Code organisation

```
data/        raw and processed data (git-ignored), download scripts of the external data
src/         all the code: data, features, models (forecast and bidding), evaluation; utils.py for the notebooks
notebooks/   analysis notebooks; they import their code from src/
tests/       unit tests (pytest)
results/     predictions (parquet files git-ignored) and the prediction contract
figures/     figures of the report, saved by the notebooks
```

Details in each folder's README. `data/export.ipynb` and `results/export.ipynb` are small utilities that export
tables to CSV / Excel; they are not part of the pipeline.

## Tests

```bash
uv run pytest                              # everything
uv run pytest tests/test_leakage.py        # one file
```

One test per rule that matters:

| file | what it checks |
|---|---|
| `test_data.py` | auction count, no anticipated auctions, daily and weekly gate closures, `avail = gc + 2 h`, target |
| `test_leakage.py`, `test_features.py`, `test_external.py` | no input uses a result not yet published (same sitting, exact 2-hour boundary, future perturbation) |
| `test_evaluation.py`, `test_analysis.py` | pinball loss, coverage, walk-forward boundaries, prediction validator, paired differences, bootstrap |
| `test_baseline.py`, `test_lgbm.py`, `test_parallel.py`, `test_predict.py`, `test_calibration.py`, `test_tuning.py` | forecasts, quantile order, parallel = sequential walk-forward, prediction files, calibration, tuning helpers |
| `test_bidding.py`, `test_factor.py` | revenue of a bid (accepted at or below the price), two-step strategy, factor rule |
| `test_bidders.py`, `test_rl_bidder.py` | RL bidder: learns the best factor, waits for published results, never uses the future |

Tests that need the raw data are skipped when `data/raw/offers` is missing.

## Deliverable

One row per test auction, in `results/predictions_<model>.parquet` (step 2 above), in the format of the prediction
contract ([`results/README.md`](results/README.md)): `auction_id`, `marginal_price_pred`, `marginal_price_p10`,
`marginal_price_p90`, `model`.

## External libraries and data

Libraries (exact versions in `uv.lock` and `requirements.txt`):
[pandas](https://pandas.pydata.org) and [PyArrow](https://arrow.apache.org/docs/python/) (data),
[NumPy](https://numpy.org), [scikit-learn](https://scikit-learn.org) (Ridge, standardisation),
[LightGBM](https://lightgbm.readthedocs.io) (quantile gradient boosting),
[joblib](https://joblib.readthedocs.io) (parallel walk-forwards), [Matplotlib](https://matplotlib.org) (figures),
[Jupyter](https://jupyter.org) (notebooks), [pytest](https://pytest.org) (tests).

Data: Swiss day-ahead prices from [Energy-Charts](https://api.energy-charts.info) (Fraunhofer ISE, CC BY 4.0) and
Swiss reservoir levels from the Swiss Federal Office of Energy (BFE, dataset ogd17).
