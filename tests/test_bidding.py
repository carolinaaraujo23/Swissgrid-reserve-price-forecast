"""Revenue of a quantile bid: pay-as-bid rule, curve per group, bootstrap interval."""

import numpy as np
import pandas as pd

from src.models.bidding import (
    bid_columns, bootstrap_difference, bootstrap_interval, compare_strategies, paid, quantile_column, rejected_share,
    revenue_curve, revenue_share, revenue_totals, share_by_direction, strategy_weeks, two_step, weekly_curve,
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


def test_rejected_share():
    assert np.isclose(rejected_share(_preds(), "p10_m"), 1 / 3)


def test_revenue_curve_by_frequency():
    curve = revenue_curve(_preds(), "m", quantiles=(0.1,))
    assert np.isclose(curve.loc["daily", 0.1], 80 / 200)
    assert np.isclose(curve.loc["weekly", 0.1], 1.0)


def test_bootstrap_interval_contains_the_share():
    rng = np.random.default_rng(0)
    gc = pd.date_range("2022-01-01", periods=730, freq="D", tz="UTC")
    p = pd.DataFrame({"gc": gc, "y": 2.0, "p20_m": 2.0 + rng.normal(-0.1, 0.1, len(gc))})
    low, high = bootstrap_interval(p, "p20_m", n_draws=200)
    assert low <= revenue_share(p, "p20_m") <= high


def test_paid():
    assert list(paid([80, 120, 50], [100, 100, np.nan])) == [80, 0, 0]


def test_bootstrap_difference():
    rng = np.random.default_rng(0)
    n = 600
    df = pd.DataFrame({"month": np.repeat(np.arange(24), 25), "perfect": 100.0,
                       "paid_a": 60 + rng.normal(0, 5, n), "paid_b": 50 + rng.normal(0, 5, n)})
    diff, low, high = bootstrap_difference(df, n_draws=300)
    assert np.isclose(diff, (df.paid_a.sum() - df.paid_b.sum()) / df.perfect.sum())
    assert 0 < low <= diff <= high                     # A clearly better: interval above 0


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


def test_two_step_keeps_only_complete_weeks_in_order():
    preds, auctions = _week(weekly_price=500.0, weekly_bid=400.0, n_daily=41)
    assert two_step(preds, auctions, "p_w", "p_d").empty                  # a daily auction is missing
    preds, auctions = _week(weekly_price=500.0, weekly_bid=400.0, weekly_first=False)
    assert two_step(preds, auctions, "p_w", "p_d").empty                  # weekly result not known in time


def _two_quantile_week(weekly_price=500.0):
    """One week with two weekly quantiles (p10 accepted at 400, p50 rejected at 600) and daily quantile p20."""
    preds, auctions = _week(weekly_price=weekly_price, weekly_bid=400.0)
    preds["p10_m"] = preds["p_w"]
    preds["p50_m"] = np.where(preds["freq"] == "weekly", np.log10(600.0), np.nan)
    preds["p20_m"] = preds["p_d"]
    preds["pred_baseline"] = np.log10(1000.0)                                  # always rejected
    return preds, auctions


def test_quantile_column_and_bid_columns():
    assert quantile_column(0.15, "lgbm") == "p15_lgbm"
    best = {"lgbm": {"weekly": 0.05, "daily": 0.15}}
    assert bid_columns("lgbm", best) == ("p5_lgbm", "p15_lgbm")
    assert bid_columns("baseline", best) == ("pred_baseline", "pred_baseline")


def test_weekly_curve():
    preds, auctions = _two_quantile_week()
    share, won = weekly_curve(preds, auctions, "m", daily_q=0.2, quantiles=(0.1, 0.5))
    assert np.isclose(share[0.1], 400.0 / 500.0) and won[0.1] == 1.0          # weekly won at 400
    assert np.isclose(share[0.5], 42 * 8.0 / 500.0) and won[0.5] == 0.0       # rejected: daily fallback


def test_totals_and_shares():
    preds, auctions = _two_quantile_week()
    best = {"lgbm": {"weekly": 0.1, "daily": 0.2}, "ridge": {"weekly": 0.5, "daily": 0.2}}
    weeks = strategy_weeks(auctions, preds.rename(columns=lambda c: c.replace("_m", "_lgbm")),
                           preds.rename(columns=lambda c: c.replace("_m", "_ridge")), best)
    totals = revenue_totals(weeks)
    assert list(totals.columns) == ["perfect", "LightGBM", "Ridge", "last known price"]
    assert np.isclose(totals.loc["upwards", "LightGBM"], 42 * 8.0 + 400.0)
    assert np.isclose(totals.loc["upwards", "Ridge"], 2 * 42 * 8.0)            # weekly lost, 2 MW in daily
    assert np.isclose(totals.loc["upwards", "last known price"], 0.0)
    shares = share_by_direction(weeks)
    assert np.isclose(shares.loc[("LightGBM", "upwards"), "share of the perfect revenue"],
                      (42 * 8.0 + 400.0) / (42 * 10.0 + 500.0))


def test_compare_strategies_same_bids_is_zero():
    preds, auctions = _two_quantile_week()
    w = two_step(preds, auctions, "p10_m", "p20_m")
    row = compare_strategies(w, w, n_draws=50).loc["upwards"]
    assert row["difference"] == 0 and row["significant"] == "no"
