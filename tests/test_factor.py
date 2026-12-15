"""Factor baseline: revenue rule, choice of the factor, no use of results not yet known."""

import numpy as np
import pandas as pd

from src.models.bidding import paid
from src.models.factor import add_factor_bid, best_factor, factor_bids, factor_weeks


def test_best_factor_is_the_known_ratio():
    last = np.full(50, 100.0)
    assert best_factor(last, 0.8 * last) == 0.8          # price always 0.8 x last price: bid exactly that


def _make(n_days=200):
    gc = pd.date_range("2022-01-01 12:00", periods=n_days, freq="D", tz="UTC")
    return pd.DataFrame({
        "auction_id": [f"a{i}" for i in range(n_days)], "freq": "daily", "direction": "upwards",
        "gc": gc, "avail": gc + pd.Timedelta(hours=2),
        "lag1": 2.0, "y": np.log10(0.9 * 100.0),            # price always 0.9 x last price
    })


def test_factor_bids():
    bids = factor_bids(_make(), start="2022-03-01", end="2022-05-31")
    assert bids["gc"].min() >= pd.Timestamp("2022-03-01", tz="UTC")
    assert (bids["factor"] == 0.9).all()
    assert np.allclose(paid(bids["bid"], bids["price"]), bids["price"])      # bid = price: always accepted


def test_month_does_not_use_its_own_or_future_results():
    feats = _make()
    ref = factor_bids(feats, start="2022-04-01", end="2022-04-30")
    perturbed = feats.copy()
    perturbed.loc[perturbed["gc"] >= pd.Timestamp("2022-04-01", tz="UTC"), "y"] = np.log10(50.0)
    out = factor_bids(perturbed, start="2022-04-01", end="2022-04-30")
    assert (out["factor"] == ref["factor"]).all()


def test_add_factor_bid():
    feats = _make()
    preds = feats[["auction_id", "freq", "direction", "gc", "y"]]
    out = add_factor_bid(preds, feats, start="2022-03-01", end="2022-05-31", window_months=3)
    in_period = out["gc"].between(pd.Timestamp("2022-03-01", tz="UTC"), pd.Timestamp("2022-06-01", tz="UTC"),
                                  inclusive="left")
    assert np.allclose(out.loc[in_period, "factor_bid"], np.log10(0.9 * 100.0))   # factor 0.9 x last price 100
    assert out.loc[~in_period, "factor_bid"].isna().all()                          # outside the period: no bid


def test_factor_weeks_bids_the_factor_in_both_auctions():
    # one complete week (Monday 2024-01-08): a weekly auction, then 42 daily auctions; every price is 0.9 x the last one
    gc_w = pd.Timestamp("2024-01-02 10:00", tz="UTC")
    rows = [("w", "weekly", gc_w, pd.Timestamp("2024-01-08"))]
    rows += [(f"d{i}", "daily", gc_w + pd.Timedelta(days=1), pd.Timestamp("2024-01-08") + pd.Timedelta(days=i // 6))
             for i in range(42)]
    history = [(f"h{i}", freq, gc_w - pd.Timedelta(days=30 + i), pd.Timestamp("2023-11-01"))
               for i, freq in enumerate(["weekly"] * 5 + ["daily"] * 5)]       # past auctions, to choose the factor
    a = pd.DataFrame(rows + history, columns=["auction_id", "freq", "gc", "date"])
    a["direction"] = "upwards"
    a["avail"] = a["gc"] + pd.Timedelta(hours=2)
    a["lag1"] = 2.0                                     # last known price 100
    a["y"] = np.log10(90.0)                             # price 90
    preds = a[~a["auction_id"].str.startswith("h")][["auction_id", "freq", "direction", "gc", "y"]]

    w = factor_weeks(preds, a, a, start="2024-01-01", end="2024-01-31", window_months=3).iloc[0]
    assert w["weekly_won"]                              # factor 0.9: bid 90 = price, accepted
    assert np.isclose(w["total"], 42 * 90.0 + 90.0)     # 1 MW in every daily auction + the weekly MW
