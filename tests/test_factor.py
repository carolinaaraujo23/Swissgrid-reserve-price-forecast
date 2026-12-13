"""Factor baseline: revenue rule, choice of the factor, no use of results not yet known."""

import numpy as np
import pandas as pd

from src.models.factor import add_factor_bid, best_factor, bidding_report, factor_bids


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
    report = bidding_report(bids)
    assert np.isclose(report.loc[("daily", "upwards"), "revenue_share"], 1.0)
    assert report.loc[("daily", "upwards"), "rejected"] == 0.0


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
