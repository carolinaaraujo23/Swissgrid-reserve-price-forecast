"""Bidders for the weekly mFRR auctions. Each one returns a bid per auction.

A bidder only uses marginal prices already published at the auction's gate
closure (avail <= gc), and treats upwards and downwards separately.

Years: 2019-2024 learn, 2025 compare, 2026 final test (scored once, at the end).
"""

import numpy as np
import pandas as pd

from src.evaluation.revenue import score, summarise
from src.features.lags import LeakageSafeLag

LAST_LEARN_YEAR = 2024 # train
CHOOSE_YEAR = 2025 # validation
FINAL_YEAR = 2026 # final test

# 0.30, 0.31, 0.32, ... 1.10
# factors to try: bid = factor x last known price (above 1.00 = above the last price)
FACTORS = np.round(np.arange(0.30, 1.5001, 0.01), 2)


def add_last_price(weekly: pd.DataFrame) -> pd.DataFrame:
    """Add last_price: the latest marginal price known at gate closure (NaN for the first week).

    Pass all weekly auctions, the lag needs the history.
    """
    # lag the price itself, not log10: 10**log10(x) can land just below x, and a
    # bid equal to the marginal price would then wrongly win
    lag = LeakageSafeLag(target_col="marginal").compute(weekly)
    return lag.rename(columns={"y_lag1": "last_price"})


def mean_yearly_pct(rows: pd.DataFrame, bid: pd.Series) -> float:
    """Average over the years of the % of best. Every year counts the same."""
    return summarise(score(rows, bid))["pct_of_best"].mean()


# --- last price -------------------------------------------------------------------

def last_price_bid(rows: pd.DataFrame) -> pd.Series:
    """Bid the last known price."""
    return rows["last_price"]


# --- discount ---------------------------------------------------------------------

def fit_discount(weekly: pd.DataFrame, factors=FACTORS,
                 last_learn_year: int = LAST_LEARN_YEAR) -> dict[str, float]:
    """Best factor per direction on the learning years ({direction: factor})."""
    learn = weekly[(weekly["year"] <= last_learn_year) & weekly["last_price"].notna()]
    best = {}
    for direction, g in learn.groupby("direction"):
        quality = [mean_yearly_pct(g, f * g["last_price"]) for f in factors]
        best[direction] = float(factors[np.argmax(quality)])
    return best


def discount_bid(rows: pd.DataFrame, factors: dict[str, float]) -> pd.Series:
    """Bid factor x last known price."""
    return rows["last_price"] * rows["direction"].map(factors)


# --- expected revenue ------------------------------------------------------------------

def expected_revenue_bid(weekly: pd.DataFrame, rows: pd.DataFrame, similarity: float = 0.1,
                         min_history: int = 26, factors=FACTORS) -> pd.Series:
    """Bid the price with the highest (price x chance of winning).

    Chance of winning with factor f = share of past weeks (same direction, already
    published) where marginal / last_price > f. Weeks that came after a similar
    price move (last price vs the one before) count more. `similarity` was chosen
    on 2021-2024.
    """
    factors = np.asarray(factors)
    history = weekly.sort_values("gc").copy()
    history["move"] = np.log(history["last_price"] / history.groupby("direction")["last_price"].shift(1))
    history["ratio"] = history["marginal"] / history["last_price"]
    move = history.set_index("auction_id")["move"]

    bids = []
    for row in rows.itertuples():
        # 1. past weeks we may use: same direction, result already published
        past = history[(history["direction"] == row.direction) & (history["avail"] <= row.gc) & history["ratio"].notna()]
        if len(past) < min_history:
            raise ValueError(f"{row.auction_id}: only {len(past)} known past weeks")

        # 2. how much each past week counts: similar last move -> close to 1, very different -> close to 0
        distance = (past["move"] - move[row.auction_id]) / similarity
        weight = np.exp(-0.5 * distance**2).fillna(0.0).to_numpy() + 1e-3   # every week counts a little

        # 3. chance of winning for every factor: weighted share of past weeks where factor < ratio
        wins = past["ratio"].to_numpy()[:, None] > factors                  # table: past weeks x factors
        chance = (wins * weight[:, None]).sum(axis=0) / weight.sum()

        # 4. best factor = highest factor x chance; bid = best factor x last price
        best = factors[np.argmax(factors * chance)]
        bids.append(best * row.last_price)
    return pd.Series(bids, index=rows.index, dtype=float)
