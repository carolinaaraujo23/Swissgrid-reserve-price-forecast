import numpy as np
import pandas as pd

from src.features.build_features import (
    GAP_FEATURES,
    ROLLING_FEATURES,
    add_awarded_features,
    add_lag_features,
    build_features,
)
from src.models.ridge import walk_forward_ridge


def make_auctions(rows):
    df = pd.DataFrame(rows, columns=["auction_id", "direction", "gc", "marginal"])
    df["gc"] = pd.to_datetime(df["gc"], utc=True)
    df["avail"] = df["gc"] + pd.Timedelta(hours=2)
    df["y"] = np.log10(df["marginal"])
    df["freq"] = "weekly"
    df["series"] = df["freq"] + "|" + df["direction"] + "|week"
    return df

def perturbe_future(auctions, t):
    perturbed = auctions.copy()
    future = perturbed["avail"] > t
    perturbed.loc[future, "y"] = perturbed.loc[future, "y"] + 3
    return perturbed

def make_weekly_auctions(n_weeks=20):
    rows = []
    for w in range(n_weeks):
        gc = pd.Timestamp("2024-01-02 12:00") + pd.Timedelta(weeks=w)
        rows.append((f"W{w}_up", "upwards", gc, 100.0 + w))
        rows.append((f"W{w}_down", "downwards", gc, 300.0 + w))
    return make_auctions(rows)


def test_features_do_not_change_when_future_is_perturbed():
    auctions = make_auctions([
        ("H", "upwards",   "2024-03-01 10:00", 100.0),
        ("A", "upwards",   "2024-03-08 10:00", 200.0),
        ("B",  "upwards",   "2024-03-15 10:00", 1.0),    
        ("C",  "downwards", "2024-03-15 10:00", 5.0),    
        ("D",  "upwards",   "2024-03-22 10:00", 7.0), 
    ])   
    t = pd.Timestamp("2024-03-15 10:00", tz="UTC")
    lags = ["lag1", "lag2", "lag3"]
    features = build_features(auctions).set_index("auction_id")
    perturbed_features = build_features(perturbe_future(auctions, t)).set_index("auction_id")

    pd.testing.assert_series_equal(features.loc["B", lags], perturbed_features.loc["B", lags])

    assert not features.loc["D", lags].equals(perturbed_features.loc["D", lags])

def test_predictions_do_not_change_when_future_is_perturbed():
    auctions = make_weekly_auctions()                      
    t = pd.Timestamp("2024-03-26 12:00", tz="UTC")         

    kw = dict(start_test="2024-03-01", end_test="2024-05-31")   
    preds = walk_forward_ridge(build_features(auctions), **kw).set_index("auction_id")
    perturbed_preds = walk_forward_ridge(build_features(perturbe_future(auctions, t)), **kw).set_index("auction_id")

    past = preds["gc"] <= t
    pd.testing.assert_series_equal(preds.loc[past, "pred_ridge"], perturbed_preds.loc[past, "pred_ridge"])
    # the p10 / p90 come from training errors only: they must not change either
    pd.testing.assert_series_equal(preds.loc[past, "p10_ridge"], perturbed_preds.loc[past, "p10_ridge"])
    pd.testing.assert_series_equal(preds.loc[past, "p90_ridge"], perturbed_preds.loc[past, "p90_ridge"])

    assert not preds.loc[~past, "pred_ridge"].equals(perturbed_preds.loc[~past, "pred_ridge"])


def test_lag_features_values():
    auctions = make_auctions([
        ("H1", "upwards", "2024-03-01 10:00", 100.0),    # y = 2
        ("H2", "upwards", "2024-03-08 10:00", 1000.0),   # y = 3
        ("H3", "upwards", "2024-03-15 10:00", 10000.0),  # y = 4
        ("A",  "upwards", "2024-03-22 10:00", 1.0),
    ])
    f = add_lag_features(build_features(auctions)).set_index("auction_id")
    # A sees lag1 = 4 (H3), lag2 = 3 (H2), lag3 = 2 (H1)
    assert np.isclose(f.loc["A", "mom1"], 1.0)
    assert np.isclose(f.loc["A", "mom2"], 1.0)
    assert np.isclose(f.loc["A", "lag_mean"], 3.0)
    assert np.isclose(f.loc["A", "lag_std"], 1.0)
    # H2 only sees H1 (lag1 = 2, no lag2/lag3): differences are NaN, the mean uses what exists
    assert np.isnan(f.loc["H2", "mom1"])
    assert np.isclose(f.loc["H2", "lag_mean"], 2.0)


# ----------------------------------------------------------------------- rolling

def make_series(n_weeks):
    """One weekly series W0, W1, … with y = 1, 2, 3, … (marginal = 10 ** y)."""
    return make_auctions([
        (f"W{i}", "upwards", pd.Timestamp("2024-01-02 12:00") + pd.Timedelta(weeks=i), 10.0 ** (i + 1))
        for i in range(n_weeks)
    ])


def test_rolling_window_never_includes_the_auction_itself():
    auctions = make_series(10)
    changed = auctions.copy()
    changed.loc[changed["auction_id"] == "W9", "y"] += 100   # change only W9's own price
    cols = ROLLING_FEATURES + GAP_FEATURES
    before = add_lag_features(build_features(auctions)).set_index("auction_id")
    after = add_lag_features(build_features(changed)).set_index("auction_id")
    pd.testing.assert_series_equal(before.loc["W9", cols], after.loc["W9", cols])


def with_awarded(auctions, awarded):
    out = auctions.copy()
    out["awarded"] = out["auction_id"].map(awarded)
    return out


def test_awarded_never_uses_the_auction_itself_or_same_sitting():
    auctions = with_awarded(make_auctions([
        ("H",      "upwards",   "2024-03-01 10:00", 100.0),
        ("A_up",   "upwards",   "2024-03-08 10:00", 10.0),
        ("A_down", "downwards", "2024-03-08 10:00", 10.0),
    ]), {"H": 50, "A_up": 80, "A_down": 90})
    f = add_awarded_features(build_features(auctions), auctions).set_index("auction_id")
    assert f.loc["A_up", "awarded_last"] == 50               # H, not its own 80
    assert np.isnan(f.loc["A_down", "awarded_last"])         # no earlier downwards auction
