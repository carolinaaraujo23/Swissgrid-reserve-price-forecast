"""Inputs built from past auctions, without leakage.

Every input of an auction only uses auctions whose result was published before its gate closure (`avail <= gc`,
avail = gate closure + 2 h): the tables are joined with pd.merge_asof(direction="backward") on the publication
time. Auctions closing in the same sitting therefore never see each other. See tests/test_features.py and
tests/test_leakage.py.

Order of use: build_features (lags, rolling statistics, ratio lags), then the add_* functions, e.g.
    features = add_model_features(build_features(auctions, ratio_lags=1))
    features = add_lag_features(features)
    features = add_other_direction_features(features, auctions)
    features = add_weekly_features(features, auctions)
    features = add_awarded_features(features, auctions)
External inputs (day-ahead prices, reservoir levels) are in src/features/external.py.

Prices are log10 prices (`y`). A series is one product repeated over time: 'freq|direction|block'
(block 'week' for the weekly auctions).
"""
import re

import numpy as np
import pandas as pd

# groups of inputs tested in the selection notebooks (ridge.ipynb, lgbm.ipynb)
LAG_FEATURES = ["mom1", "mom2", "lag_mean", "lag_std"]                         # add_lag_features
RATIO_FEATURES = ["ratio_lag1"]                                                # build_features(ratio_lags=1)
OTHER_DIRECTION_FEATURES = ["other_lag1", "other_gap"]                         # add_other_direction_features
ROLLING_FEATURES = ["roll_mean7", "roll_std7", "roll_mean30", "roll_std30"]   # build_features
WEEKLY_FEATURES = ["weekly_lag1", "weekly_gap"]                                # add_weekly_features
GAP_FEATURES = ["gap_mean7", "gap_mean30", "gap_roll_mean7_30"]               # add_lag_features
CALENDAR_FEATURES2 = ["day_of_week", "month"]                                  # LightGBM: as numbers
AWARDED_FEATURES = ["awarded_last", "weekly_awarded_last"]                     # add_awarded_features
CALENDAR_ONEHOT_FEATURES = [f"dow_{d}" for d in range(7)] + [f"month_{m}" for m in range(1, 13)]
OTHER_DIRECTION = {"upwards": "downwards", "downwards": "upwards"}


def lag_columns(features):
    """Lag columns present in the table (lag1, lag2, …), in order."""
    cols = [c for c in features.columns if re.fullmatch(r"lag\d+", c)]
    return sorted(cols, key=lambda c: int(c[3:]))


def build_history(auctions, n_lags=3, ratio_lags=0):
    """For each auction with a price, the statistics of its series known once its result is published.

    Row i holds, for the series of auction i: lag1 = y of auction i itself, lag2 = the previous priced auction,
    …; the mean and standard deviation of the last 7 and 30 prices; and, if ratio_lags > 0, the last log10
    supply ratios (offered / awarded). No-buy auctions are skipped. The row is keyed by the publication time
    (avail) of auction i, so build_features can only attach it to auctions closing after that time.
    """
    cols = ["auction_id", "series", "avail", "y"] + (["supply_ratio"] if ratio_lags else [])
    history = auctions.loc[auctions["y"].notna(), cols].copy()
    history = history.sort_values(["series", "avail"])          # by publication time

    for i in range(n_lags):
        history[f"lag{i + 1}"] = history.groupby("series")["y"].shift(i)

    # rolling mean and standard deviation of the last 7 / 30 prices of the series
    for w in (7, 30):
        history[f"roll_mean{w}"] = history.groupby("series")["y"].transform(
            lambda s: s.rolling(w, min_periods=1).mean())
        history[f"roll_std{w}"] = history.groupby("series")["y"].transform(
            lambda s: s.rolling(w, min_periods=2).std())

    if ratio_lags:
        history["log_ratio"] = np.log10(history["supply_ratio"])
        for i in range(ratio_lags):
            history[f"ratio_lag{i + 1}"] = history.groupby("series")["log_ratio"].shift(i)
        history = history.drop(columns=["supply_ratio", "log_ratio"])

    return history.drop(columns="y")


def build_features(auctions, n_lags=3, ratio_lags=0):
    """One row per auction (no-buy included) with the history of its series known at its gate closure.

    For each auction, takes the build_history row of the same series with the latest publication time
    avail <= gc (merge_asof backward): lag1 … lag{n_lags}, the rolling statistics and the ratio lags.
    h_auction_id / h_avail say which auction it comes from. Inputs are NaN when nothing is known yet.
    """
    history = build_history(auctions, n_lags, ratio_lags)
    history = history.rename(columns={"auction_id": "h_auction_id", "avail": "h_avail"})
    targets = auctions.sort_values("gc")
    history = history.sort_values("h_avail")

    return pd.merge_asof(
        targets,
        history,
        left_on="gc",
        right_on="h_avail",
        by="series",
        direction="backward",
        allow_exact_matches=True,
    )


def add_model_features(features):
    """One-hots of the 4-hour block (block_*) and of the day type (daytype_*), and the delivery month.

    block_week and daytype_week are not kept: within a model (one per freq × direction) they are constant
    (always 1 in the weekly auctions, always 0 in the daily ones), so they bring nothing.
    """
    out = features.copy()
    block = out["series"].str.split("|").str[-1]
    out = out.join(pd.get_dummies(block, prefix="block", dtype=int))
    if "day_type" in out:
        out = out.join(pd.get_dummies(out["day_type"], prefix="daytype", dtype=int))
    if "date" in out:
        out["month"] = pd.to_datetime(out["date"]).dt.month
    return out.drop(columns=["block_week", "daytype_week"], errors="ignore")


def add_calendar_onehots(features):
    """One column per day of the week (dow_0 … dow_6) and per month (month_1 … month_12), 0 or 1.
    All 19 columns always exist, even if a value never appears in the table."""
    out = features.copy()
    month = pd.to_datetime(out["date"]).dt.month
    for d in range(7):
        out[f"dow_{d}"] = (out["day_of_week"] == d).astype(int)
    for m in range(1, 13):
        out[f"month_{m}"] = (month == m).astype(int)
    return out


def add_lag_features(features):
    """Summaries of the known prices of the series (needs build_features).

    mom1 = lag1 − lag2 and mom2 = lag2 − lag3 (last price changes); lag_mean and lag_std (mean and standard
    deviation of the lags: recent level and volatility); gap_mean7 / gap_mean30 = lag1 minus the rolling means;
    gap_roll_mean7_30 = roll_mean7 − roll_mean30.
    """
    out = features.copy()
    out["mom1"] = out["lag1"] - out["lag2"]
    out["mom2"] = out["lag2"] - out["lag3"]
    lags = lag_columns(out)
    out["lag_mean"] = out[lags].mean(axis=1)
    out["lag_std"] = out[lags].std(axis=1)
    out["gap_mean7"] = out["lag1"] - out["roll_mean7"]
    out["gap_mean30"] = out["lag1"] - out["roll_mean30"]
    out["gap_roll_mean7_30"] = out["roll_mean7"] - out["roll_mean30"]
    return out


def _series_parts(df):
    """freq, direction and block of the series key 'freq|direction|block'."""
    parts = df["series"].str.split("|")
    return parts.str[0], parts.str[1], parts.str[2]


def _direction(df):
    """Direction of each auction (key: the same direction, whatever the frequency)."""
    return _series_parts(df)[1]


def _weekly_direction(df):
    """Direction of the weekly auctions, NaN for the daily ones (key of the last weekly auction)."""
    freq, direction, _ = _series_parts(df)
    return direction.where(freq == "weekly")


def _attach_last_price(features, auctions, target_key, history_key, name, value="y", priced_only=True):
    """Attach `value` of the last auction published (avail <= gc) whose history_key equals the target_key.

    target_key(df) / history_key(df) build the key of the auctions to predict / of the past auctions (rows with
    a NaN history key are ignored). value is "y" (log10 marginal price) or e.g. "awarded" (MW bought).
    priced_only=False also uses the no-buy auctions (y = NaN), e.g. for awarded = 0.
    """
    history = auctions.loc[auctions["y"].notna()] if priced_only else auctions
    history = history.copy()
    history["key"] = history_key(history)
    history = history[["key", "avail", value]].rename(columns={"avail": "_h_avail", value: name})
    history = history.dropna(subset=["key"]).sort_values("_h_avail")

    out = features.copy()
    out["key"] = target_key(out)
    out = pd.merge_asof(
        out.sort_values("gc"),
        history,
        left_on="gc",
        right_on="_h_avail",
        by="key",
        direction="backward",
        allow_exact_matches=True,
    )
    return out.drop(columns=["key", "_h_avail"])


def add_other_direction_features(features, auctions):
    """other_lag1: last known price of the opposite direction, same frequency and block (for daily upwards
    08–12, the last daily downwards 08–12); other_gap = other_lag1 − lag1. The opposite auction closing in the
    same sitting is not known yet, so it is not used."""
    def target_key(df):
        """Series of the opposite direction, same frequency and block (e.g. daily|downwards|08_12)."""
        freq, direction, block = _series_parts(df)
        return freq + "|" + direction.map(OTHER_DIRECTION) + "|" + block

    out = _attach_last_price(features, auctions, target_key, lambda df: df["series"], "other_lag1")
    out["other_gap"] = out["other_lag1"] - out["lag1"]
    return out


def add_weekly_features(features, auctions):
    """weekly_lag1: last known weekly price of the same direction (for a weekly auction it equals lag1);
    weekly_gap = weekly_lag1 − lag1 (always 0 for the weekly auctions)."""
    out = _attach_last_price(features, auctions, _direction, _weekly_direction, "weekly_lag1")
    out["weekly_gap"] = out["weekly_lag1"] - out["lag1"]
    return out


def add_awarded_features(features, auctions):
    """Quantity bought (MW) by Swissgrid in the last published auctions, no-buy auctions included (0 MW).

    awarded_last:        last auction of the same series
    weekly_awarded_last: last weekly auction of the same direction (when the weekly auction buys
                         everything, the daily auctions of the week buy nothing, as in 2024)
    """
    out = _attach_last_price(features, auctions, lambda df: df["series"], lambda df: df["series"],
                             "awarded_last", value="awarded", priced_only=False)
    return _attach_last_price(out, auctions, _direction, _weekly_direction,
                              "weekly_awarded_last", value="awarded", priced_only=False)


if __name__ == "__main__":
    # quick check on the real data: which past auction each lag comes from, and that it was published in time
    from src.data.data import build_auctions, prepare_auctions

    auctions = prepare_auctions(build_auctions(product="mFRR"), ("daily", "weekly"))
    features = build_features(auctions)
    print(features[["auction_id", "series", "gc", "lag1", "lag2", "lag3", "h_auction_id", "h_avail"]].head(8))
    ok = features["h_avail"].isna() | (features["h_avail"] <= features["gc"])
    print("no future data:", ok.all())
    print("no self-reference:", (features["h_auction_id"] != features["auction_id"]).all())