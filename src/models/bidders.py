"""Weekly mFRR bidding with 1 MW (notebooks/rl_bidding.ipynb): weekly table, score and the "cheater".

One bid per weekly auction, upwards and downwards separately. A bid is accepted when it is at or below the
marginal price and is then paid its own price, otherwise it earns nothing (bidding.paid). A bidder only uses
prices already published at the gate closure (avail <= gc). Bids are a factor x the last known price.

The bidders themselves: last known price, the factor rule (factor.py) and the RL agents (rl_bidder.py).
"""
import pandas as pd

from src.features.lags import LeakageSafeLag
from src.models.bidding import paid
from src.models.factor import best_factor


def weekly_auctions(auctions):
    """Weekly auctions (from prepare_auctions) with their year (of the gate closure, as the project's periods)
    and last_price: the last marginal price published before the gate closure (NaN for the first week)."""
    weekly = auctions[auctions["freq"] == "weekly"]
    weekly = LeakageSafeLag(target_col="marginal").compute(weekly).rename(columns={"y_lag1": "last_price"})
    weekly = weekly.sort_values(["gc", "direction"]).reset_index(drop=True)
    weekly["year"] = weekly["gc"].dt.year
    return weekly


def share(rows, bid):
    """Share of the perfect revenue (bidding exactly the marginal price), in %, per year and direction.
    bid: one price per row of `rows` (same index)."""
    t = rows[["year", "direction", "marginal"]].assign(revenue=paid(bid.loc[rows.index], rows["marginal"]))
    t = t.groupby(["year", "direction"])[["revenue", "marginal"]].sum()
    return 100 * t["revenue"] / t["marginal"]


def cheater_bid(rows):
    """Not a real bidder: for each year and direction, the one factor that earned the most that year, chosen
    AFTER seeing its prices. No bidder keeping one factor for a whole year can earn more."""
    bids = [best_factor(g["last_price"], g["marginal"]) * g["last_price"]
            for _, g in rows.groupby(["year", "direction"])]
    return pd.concat(bids).loc[rows.index]
