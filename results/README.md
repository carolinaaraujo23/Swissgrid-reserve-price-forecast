# results

Predictions of the models and bids. The parquet files of the final run are **in git**, so that the notebooks
that read them can run without retraining; the commands below recreate them.

## Contents

| File | What | How to get it |
|---|---|---|
| `quantiles_<period>_<model>.parquet` | predictions of the final models, `period` = `valid` (2022–2024) or `test` (2025 → end of the data), `model` = `lgbm` or `ridge` | `uv run python -m src.models.predict` (several minutes) |
| `predictions_<model>.parquet`, `metrics_<model>.parquet` | test predictions in the contract format below, and their metrics per freq × direction | `uv run python -m src.models.<model>` |
| `bids_factor.parquet` | one row per auction × way of bidding (factor rules and quantile bids), validation from Feb. 2022 and test: bid and marginal price (CHF/MW), revenue of 1 MW (`paid`, CHF) | run `notebooks/factor.ipynb` |
| `revenue_factor.parquet` | revenue, perfect revenue (CHF) and their ratio `share`, per period × way of bidding × freq × direction | run `notebooks/factor.ipynb` |

Each `quantiles_*` file has one row per auction (daily and weekly, upwards and downwards), with `y` (the actual
log10 marginal price), the predicted quantiles `p5_<model>` … `p50_<model>` and `p90_<model>`, `pred_<model>` and
`pred_baseline` (the last known price), all in log10. They are read with `load_predictions(period, model)`
(`src/models/predict.py`) by the notebooks that compare or bid.

## Prediction contract

Every model's predictions can be checked and scored in one common format, one file per model
(`predictions_<model_name>.parquet` or `.csv`), with one row per auction of the test period (2025-01-01 → end of
the data), daily and weekly, upwards and downwards. Auctions without a marginal price are predicted anyway but
not scored. `to_contract` (`src/evaluation/evaluation.py`) turns a walk-forward output into this format.

| Column | Type | Required | Meaning |
|---|---|---|---|
| `auction_id` | str | yes | as in the offers, e.g. `TRL_26_11_03_08_12_up` |
| `marginal_price_pred` | float, CHF/MW | yes | predicted marginal price |
| `model` | str | yes | short model name, e.g. `baseline`, `lgbm_q50` |
| `marginal_price_p10` | float, CHF/MW | recommended | 10 % quantile |
| `marginal_price_p90` | float, CHF/MW | recommended | 90 % quantile |

Rules, checked by `PredictionValidator` (`src/evaluation/evaluation.py`):

- `marginal_price_pred` has no NaN and is > 0
- p10 ≤ prediction ≤ p90
- each `auction_id` appears once
- every daily and weekly auction of the test period is present
