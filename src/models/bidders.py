"""Weekly mFRR bidding with 1 MW (notebooks/rl_bidding.ipynb): weekly table, score and two hindsight ceilings.

One bid per weekly auction, upwards and downwards separately. A bid is accepted when it is at or below the
marginal price and is then paid its own price, otherwise it earns nothing (bidding.paid). A bidder only uses
prices already published at the gate closure (avail <= gc). Bids are a factor x the last known price.

The bidders themselves: last known price, the factor rule (factor.py) and the RL agents (rl_bidder.py).
The two "hindsight" bids below are not real bidders but ceilings: they choose their factor after seeing the year.
"""
import numpy as np
import pandas as pd

from src.features.lags import LeakageSafeLag
from src.models.bidding import paid
from src.models.factor import best_factor
from src.models.rl_bidder import EDGES_3


def weekly_auctions(auctions):
    """Weekly auctions (from prepare_auctions), with three added columns:
    year        year of the gate closure (as the project's periods)
    last_price  last marginal price published before the gate closure (NaN for the first week)
    move        how that last price itself had just moved (log); it decides the RL agent's box"""
    weekly = auctions[auctions["freq"] == "weekly"]
    weekly = LeakageSafeLag(target_col="marginal").compute(weekly).rename(columns={"y_lag1": "last_price"})
    weekly = weekly.sort_values(["gc", "direction"]).reset_index(drop=True)
    weekly["year"] = weekly["gc"].dt.year
    weekly["move"] = np.log(weekly["last_price"] / weekly.groupby("direction")["last_price"].shift(1))
    return weekly


def share(rows, bid):
    """Share of the perfect revenue (bidding exactly the marginal price) over all `rows`, in %, per direction
    (as bidding.revenue_share). bid: one price per row of `rows` (same index)."""
    t = rows[["direction", "marginal"]].assign(revenue=paid(bid.loc[rows.index], rows["marginal"]))
    t = t.groupby("direction")[["revenue", "marginal"]].sum()
    return 100 * t["revenue"] / t["marginal"]


def best_fixed_factor_bid(rows):
    """Hindsight, not a real bidder: for each year and direction, the one factor that earned the most that year,
    chosen AFTER seeing its prices. Ceiling of the factor rule (one factor at a time)."""
    bids = [best_factor(g["last_price"], g["marginal"]) * g["last_price"]
            for _, g in rows.groupby(["year", "direction"])]
    return pd.concat(bids).loc[rows.index]


def best_box_factor_bid(rows, edges=EDGES_3):
    """Hindsight, not a real bidder: for each year, direction and box (how the last price had just moved), the
    factor that earned the most that year, chosen AFTER seeing its prices. Ceiling of the RL agents: what the
    full-info learner would bid if it had seen the whole year in advance."""
    box = np.digitize(rows["move"].fillna(0), edges)          # no move known yet: counted as stable
    bids = [best_factor(g["last_price"], g["marginal"]) * g["last_price"]
            for _, g in rows.groupby([rows["year"], rows["direction"], box])]
    return pd.concat(bids).loc[rows.index]
