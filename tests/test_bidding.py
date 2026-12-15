"""Revenue of a quantile bid: pay-as-bid rule, curve per group, bootstrap interval."""

import numpy as np
import pandas as pd

from src.models.bidding import (
    paid,
    revenue_share,
    two_step,
)


def _preds():
    # prices 100, 100, 100 and a no-buy; bids 80 (accepted), 120 (rejected), 100 (accepted, equal)
    return pd.DataFrame({
        "freq": ["daily", "daily", "weekly", "weekly"],
        "gc": pd.to_datetime(["2023-01-05", "2023-02-05", "2023-01-10", "2023-02-10"], utc=True),
        "y": [2.0, 2.0, 2.0, np.nan],
        "p10_m": np.log10([80.0, 120.0, 100.0, 50.0]),
    })


def test_revenue_share():
    p = _preds()
    assert np.isclose(revenue_share(p, "p10_m"), (80 + 100) / 300)      # no-buy: no revenue, no perfect


def test_paid():
    assert list(paid([80, 120, 50], [100, 100, np.nan])) == [80, 0, 0]


def _week(weekly_price, weekly_bid, daily_price=10.0, daily_bid=8.0, n_daily=42, weekly_first=True):
    """One delivery week (Monday 2024-01-08), one direction: a weekly auction and n_daily daily auctions."""
    gc_weekly = pd.Timestamp("2024-01-02 10:00", tz="UTC")
    gc_daily = gc_weekly + pd.Timedelta(days=1 if weekly_first else -1)
    rows = [{"auction_id": "w", "freq": "weekly", "direction": "upwards", "gc": gc_weekly,
             "date": pd.Timestamp("2024-01-08"), "y": np.log10(weekly_price), "p_w": np.log10(weekly_bid),
             "p_d": np.nan}]
    for i in range(n_daily):
        rows.append({"auction_id": f"d{i}", "freq": "daily", "direction": "upwards", "gc": gc_daily,
                     "date": pd.Timestamp("2024-01-08") + pd.Timedelta(days=i // 6),
                     "y": np.log10(daily_price), "p_w": np.nan, "p_d": np.log10(daily_bid)})
    df = pd.DataFrame(rows)
    return df.drop(columns="date"), df[["auction_id", "date"]]


def test_two_step_weekly_won():
    preds, auctions = _week(weekly_price=500.0, weekly_bid=400.0)
    w = two_step(preds, auctions, "p_w", "p_d").iloc[0]
    assert w["weekly_won"] and np.isclose(w["second"], 400.0)             # paid the weekly bid
    assert np.isclose(w["daily"], 42 * 8.0)                               # 1 MW in every daily auction
    assert np.isclose(w["total"], 42 * 8.0 + 400.0)
    assert np.isclose(w["perfect_second"], 500.0)                         # weekly pays more than 42 x 10
    assert np.isclose(w["perfect_total"], 42 * 10.0 + 500.0)


def test_two_step_weekly_rejected_falls_back_to_daily():
    preds, auctions = _week(weekly_price=300.0, weekly_bid=400.0)          # bid above the price: rejected
    w = two_step(preds, auctions, "p_w", "p_d").iloc[0]
    assert not w["weekly_won"] and np.isclose(w["weekly"], 0.0)
    assert np.isclose(w["second"], 42 * 8.0)                              # second MW sold in daily
    assert np.isclose(w["perfect_second"], 420.0)                         # 42 x 10 > 300
