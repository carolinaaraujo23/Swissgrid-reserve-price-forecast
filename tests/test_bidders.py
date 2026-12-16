"""Tests of src/models/bidders.py: weekly table, score, hindsight ceilings, and no bidder using future prices."""
import numpy as np
import pandas as pd

from src.data.data import prepare_auctions
from src.models.bidders import (
    share,
    weekly_auctions,
)
from src.models.rl_bidder import EDGES_5, rl_bid


def make_weekly(prices, start="2024-01-02"):
    """One weekly auction per price (upwards), gate closure every Tuesday, result known 2 h later."""
    gc = pd.date_range(start, periods=len(prices), freq="7D", tz="UTC") + pd.Timedelta(hours=12)
    auctions = pd.DataFrame({"auction_id": [f"a{i}" for i in range(len(prices))], "freq": "weekly",
                             "direction": "upwards", "series": "weekly|upwards|week", "gc": gc,
                             "avail": gc + pd.Timedelta(hours=2), "marginal": np.asarray(prices, dtype=float)})
    return weekly_auctions(auctions)


def test_last_price_waits_until_published():
    auctions = make_weekly([100, 90, 120])
    assert auctions["last_price"].tolist()[1:] == [100.0, 90.0]


def test_bid_at_the_marginal_price_wins():
    weekly = make_weekly([100, 100, 80])
    assert share(weekly, weekly["marginal"]).iloc[0] == 100           # bid = price: paid in full
    assert share(weekly, weekly["marginal"] + 0.01).iloc[0] == 0      # just above: nothing


# --- no bidder may use a price that was not published yet (real data) -----------------------------------

def rl_bids(auctions, cutoff):
    """RL bids of the 2025 weeks closing by `cutoff`, learning on 2019-2024."""
    weekly = weekly_auctions(prepare_auctions(auctions, "weekly"))
    weekly = weekly[weekly["last_price"].notna()]
    due = weekly[(weekly["year"] == 2025) & (weekly["gc"] <= cutoff)].index
    return pd.DataFrame({
        "last_price": weekly.loc[due, "last_price"],
        "rl": rl_bid(weekly, 2024, "outcome", passes=5).loc[due],
        "full_info": rl_bid(weekly, 2024, "published", passes=5).loc[due],
        "full_info_5": rl_bid(weekly, 2024, "published", EDGES_5, passes=5).loc[due]})


def scramble_unpublished(auctions, cutoff):
    """Random prices for every auction whose result was not yet published at `cutoff`."""
    out = auctions.copy()
    hidden = out["avail"] > cutoff
    out.loc[hidden, "marginal"] = np.random.default_rng(0).uniform(1, 1e5, hidden.sum())
    return out


def test_no_bidder_uses_the_future(mfrr_auctions):
    """Scramble every price not yet published at the 26th weekly deadline of 2025: no bid up to it may change."""
    cutoff = mfrr_auctions.loc[(mfrr_auctions["freq"] == "weekly") & (mfrr_auctions["gc"].dt.year == 2025),
                               "gc"].drop_duplicates().sort_values().iloc[25]
    before = rl_bids(mfrr_auctions, cutoff)
    assert len(before) == 2 * 26
    pd.testing.assert_frame_equal(before, rl_bids(scramble_unpublished(mfrr_auctions, cutoff), cutoff))
