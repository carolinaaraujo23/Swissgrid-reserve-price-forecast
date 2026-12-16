# notebooks

Start Jupyter from the repository root (`uv run jupyter lab`); every notebook imports its code from `src/`.
The method, models and inputs are described in [METHOD.md](../METHOD.md). Suggested reading order:

| # | Notebook | Question |
|---|---|---|
| 1 | `data_exploration.ipynb` | what in the data shapes how we model and bid |
| 2 | `ridge.ipynb` | Ridge model: inputs and penalty chosen on validation 2022–2024 |
| 3 | `lgbm.ipynb` | LightGBM quantile model: inputs chosen on validation |
| 4 | `lgbm_external.ipynb` | do day-ahead prices or reservoir levels help LightGBM? |
| 5 | `lgbm_tuning.ipynb` | LightGBM hyperparameters |
| 6 | `model_comparison.ipynb` | final models on the test period: how good, significant, where they fail |
| 7 | `quantile_bidding.ipynb` | which forecast quantile to bid to earn the most |
| 8 | `carina_comparison.ipynb` | our bids against Carina Power's factor rule |
| 9 | `factor.ipynb` | the factor rule applied to our predicted prices instead of the last known price, against our quantile bids |
| 10 | `lgbm_demand_whatif.ipynb` | how much better if the demanded volume were known in advance |
| 11 | `rl_bidding.ipynb` | can a reinforcement-learning bidder beat simple rules on the weekly auctions? |

Notebooks 6–11 read the saved predictions of the final models: run `uv run python -m src.models.predict` once
before (several minutes; it writes `results/quantiles_<period>_<model>.parquet`).
