# notebooks

Start Jupyter from the repository root (`uv run jupyter lab`); every notebook imports its code from `src/`.
Suggested reading order:

| # | Notebook | Question |
|---|---|---|
| 1 | `models_overview.ipynb` | what the project does and where each step is (start here) |
| 2 | `data_exploration.ipynb` | what in the data shapes how we model and bid |
| 3 | `ridge.ipynb` | Ridge model: inputs and penalty chosen on validation 2022–2024 |
| 4 | `lgbm.ipynb` | LightGBM quantile model: inputs chosen on validation |
| 5 | `lgbm_external.ipynb` | do day-ahead prices or reservoir levels help LightGBM? |
| 6 | `lgbm_tuning.ipynb` | LightGBM hyperparameters |
| 7 | `model_comparison.ipynb` | final models on the test period: how good, significant, where they fail |
| 8 | `quantile_bidding.ipynb` | which forecast quantile to bid to earn the most |
| 9 | `carina_comparison.ipynb` | our bids against Carina Power's factor rule |
| 10 | `lgbm_demand_whatif.ipynb` | how much better if the demanded volume were known in advance |
| 11 | `rl_bidding.ipynb` | can a reinforcement-learning bidder beat simple rules on the weekly auctions? |

Notebooks 7–11 read the saved predictions of the final models: run `uv run python -m src.models.predict` once
before (several minutes; it writes `results/quantiles_<period>_<model>.parquet`).
