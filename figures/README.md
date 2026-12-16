# figures

Figures used in the report. Each one is saved by a notebook in `notebooks/`; rerun the notebook to recreate it.

| Figure | Made by | Shows |
|---|---|---|
| `eda_price_through_time.png` | `data_exploration.ipynb` | marginal price through time, daily and weekly |
| `eda_distribution.png` | `data_exploration.ipynb` | distribution of the marginal price, in CHF/MW and in log10 |
| `eda_autocorrelation.png` | `data_exploration.ipynb` | correlation of the price with past auctions |
| `eda_block_day_of_week.png` | `data_exploration.ipynb` | daily price by 4-hour block and day of the week |
| `eda_daily_vs_weekly.png` | `data_exploration.ipynb` | daily vs weekly price, per hour of delivery |
| `eda_no_buy.png` | `data_exploration.ipynb` | daily auctions without purchase, per month |
| `rl_weekly_ratio.png` | `rl_bidding.ipynb` | this week's price ÷ last known price |
| `rl_weekly_test.png` | `rl_bidding.ipynb` | weekly bidders on the test period, share of the perfect revenue |

Other notebooks (e.g. `quantile_bidding.ipynb`) also save figures here when they run; only the ones above are kept in git.
