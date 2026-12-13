"""Revenue of a quantile bid: pay-as-bid rule, curve per group, bootstrap interval."""

import numpy as np
import pandas as pd

from src.models.bidding import (
    bootstrap_difference, bootstrap_interval, paid, rejected_share, revenue_curve, revenue_share,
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
