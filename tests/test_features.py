import numpy as np
import pandas as pd

from src.features.build_features import (
    AWARDED_FEATURES, CALENDAR_ONEHOT_FEATURES, LAG_FEATURES, ROLLING_FEATURES, GAP_FEATURES,
    add_awarded_features, add_calendar_onehots, add_lag_features,
    add_model_features, add_other_direction_features, add_weekly_features, build_features,
)
from src.models.ridge import model_feature_columns, walk_forward_ridge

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

def test_available_exactly_at_gate_closure_time():
    auctions = make_auctions([
        ("H", "upwards", "2024-03-01 10:00", 100.0),   
        ("A", "upwards", "2024-03-01 12:00", 1.0),    
    ])
    features = build_features(auctions).set_index("auction_id")
    assert features.loc["A", "h_auction_id"] == "H"


def test_available_one_second_after_gate_closure_time():
    auctions = make_auctions([
        ("H", "upwards", "2024-03-01 10:00:01", 100.0),  
        ("A", "upwards", "2024-03-01 12:00:00", 1.0),
    ])
    features = build_features(auctions).set_index("auction_id")
    assert pd.isna(features.loc["A", "h_auction_id"])

def test_direction_selection():
    auctions = make_auctions([
            ("H_up", "upwards", "2024-03-01 10:00:00", 100.0), 
            ("H_down", "downwards", "2024-03-08 10:00:00", 10.0), 
            ("A", "upwards", "2024-03-15 10:00:00", 1.0),
    ])
    features = build_features(auctions).set_index("auction_id")
    assert features.loc["A", "h_auction_id"] == "H_up"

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

def test_predictions_with_extra_features_do_not_change_when_future_is_perturbed():
    """Same check with the block / day-type one-hots as inputs and the delta target."""
    auctions = make_weekly_auctions()
    t = pd.Timestamp("2024-03-26 12:00", tz="UTC")
    kw = dict(start_test="2024-03-01", end_test="2024-05-31", target="delta")

    feats = add_model_features(build_features(auctions))
    cols = model_feature_columns(feats)
    assert any(c.startswith("block_") for c in cols)
    preds = walk_forward_ridge(feats, feature_cols=cols, **kw).set_index("auction_id")
    perturbed = add_model_features(build_features(perturbe_future(auctions, t)))
    perturbed_preds = walk_forward_ridge(perturbed, feature_cols=cols, **kw).set_index("auction_id")

    past = preds["gc"] <= t
    pd.testing.assert_series_equal(preds.loc[past, "pred_ridge"], perturbed_preds.loc[past, "pred_ridge"])
    assert not preds.loc[~past, "pred_ridge"].equals(perturbed_preds.loc[~past, "pred_ridge"])


if __name__ == "__main__":
    test_available_exactly_at_gate_closure_time()
    test_available_one_second_after_gate_closure_time()
    test_direction_selection()
    test_features_do_not_change_when_future_is_perturbed()
    test_predictions_do_not_change_when_future_is_perturbed()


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


def test_lag_features_do_not_change_when_future_is_perturbed():
    auctions = make_weekly_auctions(n_weeks=12)
    t = pd.Timestamp("2024-02-13 12:00", tz="UTC")
    before = add_lag_features(build_features(auctions)).set_index("auction_id")
    after = add_lag_features(build_features(perturbe_future(auctions, t))).set_index("auction_id")
    past = before["gc"] <= t
    pd.testing.assert_frame_equal(before.loc[past, LAG_FEATURES], after.loc[past, LAG_FEATURES])
    assert not before.loc[~past, "lag1"].equals(after.loc[~past, "lag1"])


# ----------------------------------------------------------------------- rolling

def make_series(n_weeks):
    """One weekly series W0, W1, … with y = 1, 2, 3, … (marginal = 10 ** y)."""
    return make_auctions([
        (f"W{i}", "upwards", pd.Timestamp("2024-01-02 12:00") + pd.Timedelta(weeks=i), 10.0 ** (i + 1))
        for i in range(n_weeks)
    ])


def test_rolling_features_values():
    # W9 (y = 10) knows W0..W8, i.e. y = 1..9; its own y is not in its windows
    f = add_lag_features(build_features(make_series(10))).set_index("auction_id")
    assert np.isclose(f.loc["W9", "lag1"], 9.0)
    assert np.isclose(f.loc["W9", "roll_mean7"], np.mean([3, 4, 5, 6, 7, 8, 9]))   # 7 last known: 3..9
    assert np.isclose(f.loc["W9", "roll_std7"], np.std([3, 4, 5, 6, 7, 8, 9], ddof=1))
    assert np.isclose(f.loc["W9", "roll_mean30"], np.mean(range(1, 10)))         # fewer than 30: all known
    assert np.isclose(f.loc["W9", "gap_mean7"], 9 - 6)
    assert np.isclose(f.loc["W9", "gap_mean30"], 9 - 5)
    assert np.isclose(f.loc["W9", "gap_roll_mean7_30"], 6 - 5)


def test_rolling_features_at_the_start_of_a_series():
    f = build_features(make_series(3)).set_index("auction_id")
    assert np.isnan(f.loc["W0", "roll_mean7"])          # nothing known yet
    assert np.isclose(f.loc["W1", "roll_mean7"], 1.0)   # only W0 known: mean of one value
    assert np.isnan(f.loc["W1", "roll_std7"])           # std needs at least 2 values


def test_rolling_window_never_includes_the_auction_itself():
    auctions = make_series(10)
    changed = auctions.copy()
    changed.loc[changed["auction_id"] == "W9", "y"] += 100   # change only W9's own price
    cols = ROLLING_FEATURES + GAP_FEATURES
    before = add_lag_features(build_features(auctions)).set_index("auction_id")
    after = add_lag_features(build_features(changed)).set_index("auction_id")
    pd.testing.assert_series_equal(before.loc["W9", cols], after.loc["W9", cols])


def test_rolling_window_excludes_same_sitting_auction():
    # Saturday and Sunday of the same block both close on Thursday:
    # Saturday's result (Thu 16:30) is not known when Sunday closes (Thu 15:30)
    auctions = make_auctions([
        ("Fri", "upwards", "2024-03-06 14:30", 10.0),     # y = 1, closes Wednesday
        ("Sat", "upwards", "2024-03-07 14:30", 1000.0),   # y = 3, closes Thursday 14:30
        ("Sun", "upwards", "2024-03-07 15:30", 1.0),      # closes Thursday 15:30
    ])
    auctions["freq"] = "daily"
    auctions["series"] = "daily|upwards|08_12"
    f = build_features(auctions).set_index("auction_id")
    assert np.isclose(f.loc["Sun", "roll_mean7"], 1.0)    # Fri only, not mean(Fri, Sat) = 2


def test_rolling_features_do_not_change_when_future_is_perturbed():
    auctions = make_weekly_auctions(n_weeks=40)           # long enough for the 30-window
    t = pd.Timestamp("2024-06-04 12:00", tz="UTC")
    cols = ROLLING_FEATURES + GAP_FEATURES
    before = add_lag_features(build_features(auctions)).set_index("auction_id")
    after = add_lag_features(build_features(perturbe_future(auctions, t))).set_index("auction_id")
    past = before["gc"] <= t
    pd.testing.assert_frame_equal(before.loc[past, cols], after.loc[past, cols])
    # sanity check: the perturbation does reach the future windows
    assert not before.loc[~past, "roll_mean30"].equals(after.loc[~past, "roll_mean30"])


def test_month_comes_from_delivery_date():
    auctions = make_series(2)
    auctions["date"] = ["2024-01-31", "2024-02-07"]
    f = add_model_features(build_features(auctions)).set_index("auction_id")
    assert f.loc["W0", "month"] == 1
    assert f.loc["W1", "month"] == 2


def test_calendar_onehots():
    auctions = make_series(2)
    auctions["date"] = ["2024-01-31", "2024-02-07"]
    auctions["day_of_week"] = [2, 2]
    f = add_calendar_onehots(build_features(auctions)).set_index("auction_id")
    assert list(f.loc["W0", CALENDAR_ONEHOT_FEATURES[:7]]) == [0, 0, 1, 0, 0, 0, 0]   # Wednesday
    assert f.loc["W0", "month_1"] == 1 and f.loc["W1", "month_2"] == 1
    assert (f[CALENDAR_ONEHOT_FEATURES[:7]].sum(axis=1) == 1).all()               # exactly one day
    assert (f[CALENDAR_ONEHOT_FEATURES[7:]].sum(axis=1) == 1).all()               # exactly one month
    assert f["month_12"].eq(0).all()                                             # column exists, never seen


def with_ratio(auctions, ratios):
    out = auctions.copy()
    out["supply_ratio"] = ratios
    return out


def test_ratio_lag_uses_previous_auction_not_own():
    auctions = with_ratio(make_auctions([
        ("H", "upwards", "2024-03-01 10:00", 100.0),
        ("A", "upwards", "2024-03-08 10:00", 200.0),
    ]), [10.0, 1000.0])
    f = build_features(auctions, ratio_lags=1).set_index("auction_id")
    assert np.isclose(f.loc["A", "ratio_lag1"], 1.0)   # log10(10), from H
    assert np.isnan(f.loc["H", "ratio_lag1"])          # H's own ratio (1000) is not visible to H


def test_ratio_lag_same_sitting_not_visible():
    auctions = with_ratio(make_auctions([
        ("H_down", "downwards", "2024-03-01 10:00", 300.0),
        ("A_up",   "upwards",   "2024-03-08 10:00", 100.0),
        ("A_down", "downwards", "2024-03-08 10:00", 300.0),
    ]), [5.0, 50.0, 500.0])
    f = build_features(auctions, ratio_lags=1).set_index("auction_id")
    assert np.isclose(f.loc["A_down", "ratio_lag1"], np.log10(5.0))
    assert np.isnan(f.loc["A_up", "ratio_lag1"])


def test_ratio_lag_does_not_change_when_future_is_perturbed():
    auctions = make_weekly_auctions(n_weeks=12)
    auctions["supply_ratio"] = np.linspace(2, 8, len(auctions))
    t = pd.Timestamp("2024-02-13 12:00", tz="UTC")
    perturbed = auctions.copy()
    future = perturbed["avail"] > t
    perturbed.loc[future, "supply_ratio"] *= 100

    before = build_features(auctions, ratio_lags=1).set_index("auction_id")
    after = build_features(perturbed, ratio_lags=1).set_index("auction_id")
    past = before["gc"] <= t
    pd.testing.assert_series_equal(before.loc[past, "ratio_lag1"], after.loc[past, "ratio_lag1"])
    assert not before.loc[~past, "ratio_lag1"].equals(after.loc[~past, "ratio_lag1"])


def as_daily(auctions, ids, block="08_12"):
    """Turn some synthetic auctions into daily ones (block 08_12)."""
    out = auctions.copy()
    daily = out["auction_id"].isin(ids)
    out.loc[daily, "freq"] = "daily"
    out["series"] = out["freq"] + "|" + out["direction"] + "|" + out["freq"].map({"weekly": "week", "daily": block})
    return out


def test_other_direction_same_sitting_not_visible():
    auctions = make_auctions([
        ("H_down", "downwards", "2024-03-01 10:00", 100.0),   # previous week: visible
        ("A_up",   "upwards",   "2024-03-08 10:00", 10.0),
        ("A_down", "downwards", "2024-03-08 10:00", 1000.0),  # same sitting as A_up: not visible
    ])
    f = add_other_direction_features(build_features(auctions), auctions).set_index("auction_id")
    assert np.isclose(f.loc["A_up", "other_lag1"], 2.0)       # log10(100), from H_down
    assert np.isnan(f.loc["A_down", "other_lag1"])            # no earlier upwards auction


def test_weekly_feature_for_daily_auctions():
    auctions = as_daily(make_auctions([
        ("W1", "upwards",   "2024-03-01 10:00", 1000.0),    # weekly, visible
        ("W2", "upwards",   "2024-03-05 10:00", 10000.0),   # weekly, closes after D: not visible
        ("Wd", "downwards", "2024-03-01 10:00", 5.0),       # other direction: ignored
        ("D0", "upwards",   "2024-03-02 10:00", 10.0),      # daily
        ("D",  "upwards",   "2024-03-04 10:00", 20.0),      # daily
    ]), ids=["D0", "D"])
    f = add_weekly_features(build_features(auctions), auctions).set_index("auction_id")
    assert np.isclose(f.loc["D", "weekly_lag1"], 3.0)         # log10(1000), from W1
    assert np.isclose(f.loc["D", "weekly_gap"], 3.0 - 1.0)    # D's lag1 is D0 (log10(10) = 1)


def test_cross_series_features_do_not_change_when_future_is_perturbed():
    auctions = make_weekly_auctions(n_weeks=12)
    t = pd.Timestamp("2024-02-13 12:00", tz="UTC")
    cols = ["other_lag1", "other_gap", "weekly_lag1", "weekly_gap"]

    def run(a):
        f = add_weekly_features(add_other_direction_features(build_features(a), a), a)
        return f.set_index("auction_id")

    before, after = run(auctions), run(perturbe_future(auctions, t))
    past = before["gc"] <= t
    pd.testing.assert_frame_equal(before.loc[past, cols], after.loc[past, cols].loc[before.loc[past].index])
    assert not before.loc[~past, "other_lag1"].equals(after.loc[~past, "other_lag1"])


def with_awarded(auctions, awarded):
    out = auctions.copy()
    out["awarded"] = out["auction_id"].map(awarded)
    return out


def test_awarded_includes_no_buy_auctions():
    auctions = with_awarded(make_auctions([
        ("H", "upwards", "2024-03-01 10:00", 100.0),         # bought 50 MW
        ("N", "upwards", "2024-03-08 10:00", np.nan),        # no buy: 0 MW, no price
        ("A", "upwards", "2024-03-15 10:00", 10.0),
    ]), {"H": 50, "N": 0, "A": 80})
    f = add_awarded_features(build_features(auctions), auctions).set_index("auction_id")
    assert f.loc["A", "awarded_last"] == 0                   # from N, although N has no price
    assert np.isclose(f.loc["A", "lag1"], 2.0)               # the price lag still skips N (log10(100))
    assert f.loc["N", "awarded_last"] == 50                  # from H
    assert np.isnan(f.loc["H", "awarded_last"])              # nothing published before H


def test_awarded_never_uses_the_auction_itself_or_same_sitting():
    auctions = with_awarded(make_auctions([
        ("H",      "upwards",   "2024-03-01 10:00", 100.0),
        ("A_up",   "upwards",   "2024-03-08 10:00", 10.0),
        ("A_down", "downwards", "2024-03-08 10:00", 10.0),
    ]), {"H": 50, "A_up": 80, "A_down": 90})
    f = add_awarded_features(build_features(auctions), auctions).set_index("auction_id")
    assert f.loc["A_up", "awarded_last"] == 50               # H, not its own 80
    assert np.isnan(f.loc["A_down", "awarded_last"])         # no earlier downwards auction


def test_weekly_awarded_for_daily_auctions():
    auctions = with_awarded(as_daily(make_auctions([
        ("W1", "upwards",   "2024-03-01 10:00", 1000.0),     # weekly, visible
        ("W2", "upwards",   "2024-03-05 10:00", 1000.0),     # weekly, closes after D: not visible
        ("Wd", "downwards", "2024-03-01 10:00", 1000.0),     # other direction: ignored
        ("D0", "upwards",   "2024-03-02 10:00", np.nan),     # daily, no buy
        ("D",  "upwards",   "2024-03-04 10:00", 20.0),       # daily
    ]), ids=["D0", "D"]), {"W1": 500, "W2": 300, "Wd": 400, "D0": 0, "D": 30})
    f = add_awarded_features(build_features(auctions), auctions).set_index("auction_id")
    assert f.loc["D", "weekly_awarded_last"] == 500          # from W1
    assert f.loc["D", "awarded_last"] == 0                   # from D0 (same daily series)
    assert f.loc["W2", "weekly_awarded_last"] == 500         # weekly auctions: their own series


def test_awarded_features_do_not_change_when_future_is_perturbed():
    auctions = make_weekly_auctions(n_weeks=12)
    auctions["awarded"] = np.arange(len(auctions)) * 10
    t = pd.Timestamp("2024-02-13 12:00", tz="UTC")
    perturbed = auctions.copy()
    perturbed.loc[perturbed["avail"] > t, "awarded"] += 1000

    def run(a):
        return add_awarded_features(build_features(a), a).set_index("auction_id")

    before, after = run(auctions), run(perturbed)
    past = before["gc"] <= t
    pd.testing.assert_frame_equal(before.loc[past, AWARDED_FEATURES],
                                  after.loc[before.loc[past].index, AWARDED_FEATURES])
    assert not before.loc[~past, "awarded_last"].equals(after.loc[before.loc[~past].index, "awarded_last"])