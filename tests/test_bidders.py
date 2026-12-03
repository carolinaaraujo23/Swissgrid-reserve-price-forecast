"""Tests of the weekly bidders (src/models/bidders.py, src/models/rl_bidder.py).

The key rule: a bid may only use prices published before its deadline.
"""

import numpy as np
import pandas as pd
import pytest

from src.evaluation.revenue import score, select_weekly
from src.models.bidders import (
    CHOOSE_YEAR,
    add_last_price,
    discount_bid,
    expected_revenue_bid,
    fit_discount,
    last_price_bid,
)
from src.models.rl_bidder import rl_bid, update_scores


def make_weekly(prices, direction="upwards", start="2024-01-01") -> pd.DataFrame:
    """One weekly auction per price, in order, closing on the Tuesday of the week before."""
    dates = pd.date_range(start, periods=len(prices), freq="7D")
    gc = (dates - pd.Timedelta(days=6) + pd.Timedelta(hours=12)).tz_localize("UTC")
    weekly = pd.DataFrame({
        "auction_id": [f"{direction}_{i}" for i in range(len(prices))], "date": dates,
        "direction": direction, "series": f"weekly|{direction}|week", "gc": gc,
        "avail": gc + pd.Timedelta(hours=2), "marginal": [float(p) for p in prices]})
    weekly["year"] = weekly["date"].dt.isocalendar().year.astype(int)
    return weekly


# --- last known price --------------------------------------------------------------

def test_last_price_waits_until_published():
    weekly = make_weekly([100, 90, 120])
    assert add_last_price(weekly)["last_price"].tolist()[1:] == [100.0, 90.0]
    weekly.loc[1, "avail"] = weekly.loc[2, "gc"] + pd.Timedelta(seconds=1)   # one second too late
    assert add_last_price(weekly)["last_price"].iloc[2] == 100.0


@pytest.mark.parametrize("price", [3.0, 264.4, 913.07])
def test_unchanged_price_loses(price):
    """Bid = marginal exactly: no rounding may turn it into a win."""
    rows = add_last_price(make_weekly([price, price])).iloc[[1]]
    assert not score(rows, last_price_bid(rows))["won"].any()


# --- discount and expected revenue ------------------------------------------------------

def test_discount_finds_the_best_factor_per_direction():
    # always falls 10 % (up) or 30 % (down): the best factor is just below
    weekly = add_last_price(pd.concat([make_weekly(1e9 * 0.9 ** np.arange(20), start="2022-01-03"),
                                       make_weekly(1e9 * 0.7 ** np.arange(20), "downwards", "2022-01-03")],
                                      ignore_index=True))
    factors = fit_discount(weekly, factors=np.array([0.5, 0.69, 0.71, 0.89, 0.91]))
    assert factors == {"upwards": 0.89, "downwards": 0.69}


def test_expected_revenue_picks_price_times_chance_of_winning():
    # past weeks: the price fell to 0.9 x four times out of five, to 0.5 x once
    prices = 1e9 * np.cumprod([1.0] + [0.9, 0.9, 0.9, 0.9, 0.5] * 6 + [0.9])
    weekly = add_last_price(make_weekly(prices))
    bid = expected_revenue_bid(weekly, weekly.iloc[[-1]], similarity=1e6, min_history=3,
                               factors=[0.49, 0.89, 1.0])
    # 0.89 wins 80 % -> 0.71 on average; 0.49 always wins -> 0.49; 1.0 never wins
    assert bid.iloc[0] / weekly["last_price"].iloc[-1] == pytest.approx(0.89)


# --- RL -------------------------------------------------------------------------------

@pytest.mark.parametrize("feedback", ["outcome", "published"])
def test_rlupdate_scoress_the_best_factor(feedback):
    # price always falls 10 %: 0.85 always wins, 0.95 never, 0.5 wins but earns little
    weekly = add_last_price(make_weekly(1e9 * 0.9 ** np.arange(60)))
    bids = rl_bid(weekly, feedback, factors=[0.5, 0.85, 0.95])
    assert (bids / weekly.loc[bids.index, "last_price"]).round(6).eq(0.85).all()


def test_rl_reward_equal_to_the_marginal_is_zero():
    q, count = np.zeros((1, 3)), np.zeros((1, 3))
    update_scores(q, count, np.array([0.8, 0.9, 1.0]), "published", 0, 0, ratio=0.9)   # marginal = 0.9 x last
    assert q[0].tolist() == [0.8, 0.0, 0.0]


def test_rl_waits_until_a_result_is_published():
    """With every result late by one week, the agent reacts to a jump one week later."""
    prices = np.r_[1e6 * 0.9 ** np.arange(53), 1e6 * 0.9 ** 52 * 3.0 ** np.arange(1, 8)]
    ontime = add_last_price(make_weekly(prices))
    late = ontime.assign(avail=ontime["gc"].shift(-1, fill_value=ontime["gc"].max() + pd.Timedelta(weeks=1))
                         + pd.Timedelta(seconds=1))

    def first_high(weekly):   # first auction where it bids above the last price
        bids = rl_bid(weekly, "published", factors=[0.85, 2.5])
        return int(np.argmax(bids.to_numpy() > weekly.loc[bids.index, "last_price"].to_numpy()))

    assert first_high(late) == first_high(ontime) + 1


# --- no future information, on the real data ------------------------------------------------

def all_bids(weekly: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Every bidder's bids for 2025 auctions closing by `cutoff`, learning included."""
    table = add_last_price(weekly)
    due = table[(table["year"] == CHOOSE_YEAR) & (table["gc"] <= cutoff)]
    factors = fit_discount(table, factors=np.array([0.6, 0.7, 0.8, 0.9, 1.0]))
    return pd.DataFrame({
        "last_price": last_price_bid(due), "discount": discount_bid(due, factors),
        "expected": expected_revenue_bid(table, due),
        "rl": rl_bid(table, "outcome", passes=5)[due.index],
        "rl_published": rl_bid(table, "published", passes=5)[due.index]})


def scramble_unpublished(weekly: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    out = weekly.copy()
    hidden = out["avail"] > cutoff
    out.loc[hidden, "marginal"] = np.random.default_rng(0).uniform(1, 1e5, hidden.sum())
    return out


@pytest.mark.parametrize("week", [0, 25, 51])
def test_no_bidder_uses_the_future(mfrr_auctions, week):
    """Scramble every price not yet published at a 2025 deadline: no bid up to it may change."""
    weekly = select_weekly(mfrr_auctions)
    cutoff = weekly.loc[weekly["year"] == CHOOSE_YEAR, "gc"].drop_duplicates().iloc[week]
    before = all_bids(weekly, cutoff)
    assert len(before) == 2 * (week + 1)
    pd.testing.assert_frame_equal(before, all_bids(scramble_unpublished(weekly, cutoff), cutoff))


def test_the_check_catches_a_cheating_bidder(mfrr_auctions):
    """Results treated as known at gate closure: the bidder sees its own auction's price."""
    weekly = select_weekly(mfrr_auctions)
    cutoff = weekly.loc[weekly["year"] == CHOOSE_YEAR, "gc"].iloc[0]
    cheat = lambda w: w.assign(avail=w["gc"])
    assert not all_bids(cheat(weekly), cutoff).equals(
        all_bids(cheat(scramble_unpublished(weekly, cutoff)), cutoff))
