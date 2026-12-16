# data

The data is **not stored in git** (only the scripts are). Everything below is created locally.

| Path | What | How to get it |
|---|---|---|
| `raw/offers/` | Swissgrid reserve offers from Carina Power, as parquet files (`auction_type=…/year=…/data.parquet`) | download with the link of the project description, then unpack here |
| `raw/external/day_ahead_ch.parquet` | Swiss day-ahead prices (Energy-Charts, hourly) | `uv run python -m data.download_day_ahead` |
| `raw/external/reservoirs_ch.csv` | Swiss reservoir levels (BFE, weekly) | `uv run python -m data.download_reservoirs` |
| `processed/` | tables built from the raw data, e.g. `auctions_mFRR.parquet` | `uv run python -m src.data.data` |

`export.ipynb` exports the day-ahead prices to CSV / Excel in `processed/`, to look at them outside Python.
