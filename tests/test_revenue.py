"""Tests of the weekly revenue scorer (src/evaluation/revenue.py)."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation.revenue import score, select_weekly, summarise


def three_weeks() -> pd.DataFrame:
    return pd.DataFrame({"auction_id": ["a", "b", "c"], "year": 2025, "direction": "upwards",
                         "marginal": [100.0, 100.0, 80.0]})


def test_hand_made_example():
    scored = score(three_weeks(), pd.Series([90.0, 100.0, 70.0]))
    assert scored["won"].tolist() == [True, False, True]        # equal to the marginal loses
    assert scored["revenue"].tolist() == [90.0, 0.0, 70.0]      # paid its own bid
    row = summarise(scored).iloc[0]
    assert (row["wins"], row["revenue"], row["best_possible"]) == (2, 160.0, 280.0)
    assert row["pct_of_best"] == pytest.approx(100 * 160 / 280)


def test_bid_above_the_marginal_loses():
    scored = score(three_weeks(), pd.Series([100.01, 150.0, 80.5]))
    assert not scored["won"].any()
    assert scored["revenue"].sum() == 0.0


def test_duplicate_bid_raises():
    two_bids_for_b = pd.Series([90.0, 95.0, 99.0, 70.0], index=[0, 1, 1, 2])
    with pytest.raises(ValueError, match="one bid per auction"):
        score(three_weeks(), two_bids_for_b)


def test_missing_bid_raises():
    with pytest.raises(ValueError, match="needs a bid"):
        score(three_weeks(), pd.Series([90.0, np.nan, 70.0]))


def test_weekly_auctions_and_new_year(mfrr_auctions):
    weekly = select_weekly(mfrr_auctions)
    assert weekly["direction"].value_counts().to_dict() == {"upwards": 410, "downwards": 410}
    # the year is the one in Swissgrid's auction_id, e.g. 30 Dec 2024 -> TRL_25_KW01 -> 2025
    id_year = 2000 + weekly["auction_id"].str.extract(r"^TRL[+-]?_(\d\d)_")[0].astype(int)
    assert (weekly["year"] == id_year).all()


def test_bidding_90_percent_of_the_true_price_earns_90_percent(mfrr_auctions):
    weekly = select_weekly(mfrr_auctions)
    table = summarise(score(weekly, 0.9 * weekly["marginal"]))
    np.testing.assert_allclose(table["pct_of_best"], 90.0)
