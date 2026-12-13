"""LightGBM quantile models of the mFRR marginal price (daily and weekly auctions).

Monthly walk-forward (WalkForwardSplitter): before each test month, one LightGBM per freq × direction and quantile
(p10, p50, p90 by default) is trained on every auction already published, and the month is predicted. The target
is the change from the last known price (y − lag1). The number of trees is chosen inside each training on its last
3 months (grid 100 / 300 / 600); 100 when there are too few auctions (weekly).

The final model, lgbm_selected, is chosen on the validation period 2022–2024, separately for the daily and the
weekly auctions (constants SELECTED_* below):
    notebooks/lgbm.ipynb           inputs (starting point, add, remove)
    notebooks/lgbm_external.ipynb  external sources (day-ahead kept, reservoirs not)
    notebooks/lgbm_tuning.ipynb    hyperparameters, recent-sample weighting, training window

Run the test period (2025 → end of the data), check the predictions and save them in results/:
    uv run python -m src.models.lgbm                     # lgbm_selected
    uv run python -m src.models.lgbm lgbm_calendar2 ...  # other variants by name
"""

import sys
from functools import partial

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMRegressor

from src.data.data import ROOT, build_auctions, prepare_auctions
from src.evaluation import WalkForwardSplitter
from src.features.build_features import (
    CALENDAR_FEATURES2, LAG_FEATURES, OTHER_DIRECTION_FEATURES,
    add_awarded_features, add_lag_features, add_model_features, add_other_direction_features,
    add_weekly_features, build_features,
)
from src.features.external import DAY_AHEAD_FEATURES, add_day_ahead_features, load_day_ahead
from src.models.ridge import GROUP_COLS, TEST_START, evaluate, model_feature_columns, save

QUANTILES = (0.1, 0.5, 0.9)
MODEL_NAME = "lgbm_quantile"
N_ESTIMATORS_GRID = (100, 300, 600)
VALID_MONTHS = 3
MIN_FIT_ROWS, MIN_VALID_ROWS = 200, 50
PARAMS = dict(
    learning_rate=0.05,
    num_leaves=15,
    min_child_samples=50,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    n_jobs=1,
    verbose=-1,
)
# walk-forwards run at the same time by walk_forward_lgbm_many (one process each, one thread per model)
N_PARALLEL = 4

# ---- lgbm_selected: the final model, one setting per frequency (chosen on 2022–2024) ----
# inputs: lgbm.ipynb § 4 + the day-ahead inputs kept in lgbm_external.ipynb (only those that vary in each frequency)
SELECTED_INPUTS = {
    "daily": ["lag1", "lag2", "lag3", "block_00_04", "block_04_08", "block_08_12", "block_12_16", "block_16_20",
              "block_20_24", "daytype_saturday", "daytype_sunday_holiday", "daytype_workday", "mom1", "mom2",
              "lag_mean", "lag_std", "weekly_lag1", "weekly_gap", "roll_mean7", "roll_std7", "roll_mean30",
              "roll_std30", "day_of_week", "month", "awarded_last", "weekly_awarded_last",
              "da_ch_last", "da_ch_mean7", "da_ch_block"],
    "weekly": ["lag1", "lag2", "lag3", "mom1", "mom2", "lag_mean", "lag_std", "weekly_lag1", "month",
               "da_ch_last", "da_ch_mean7"],
}
# lgbm_tuning.ipynb: § 1 changes to PARAMS, § 2 recent-sample weighting, § 3 training window (None = whole history)
SELECTED_PARAMS = {"daily": {"subsample": 0.6}, "weekly": {}}
SELECTED_HALF_LIFE_MONTHS = {"daily": None, "weekly": 24}
SELECTED_TRAIN_YEARS = {"daily": None, "weekly": None}


def lgbm_quantile_model(q, n_estimators, **overrides):
    """LightGBM for the quantile q, with PARAMS (and the given changes to them)."""
    return LGBMRegressor(objective="quantile", alpha=q, n_estimators=n_estimators, **{**PARAMS, **overrides})


def pinball(y, pred, q):
    """Mean pinball loss: being above the actual value costs (1 - q), below costs q."""
    diff = y - pred
    return np.mean(np.maximum(q * diff, (q - 1) * diff))


def recency_weights(gc, reference, half_life_months):
    """Weight of each training auction: 1 at `reference`, halved every `half_life_months` before it."""
    age_months = (reference - gc).dt.total_seconds() / (30.44 * 24 * 3600)
    return 0.5 ** (age_months / half_life_months)


def choose_n_estimators(tr, feature_cols, y_train, q, make_model=lgbm_quantile_model, weights=None):
    start_valid = tr["gc"].max() - pd.DateOffset(months=VALID_MONTHS)
    fit = (tr["avail"] < start_valid).to_numpy()
    valid = (tr["gc"] >= start_valid).to_numpy()
    if fit.sum() < MIN_FIT_ROWS or valid.sum() < MIN_VALID_ROWS:
        return N_ESTIMATORS_GRID[0]

    X, y = tr[feature_cols], y_train.to_numpy()
    w = None if weights is None else np.asarray(weights)[fit]
    losses = {}
    for n in N_ESTIMATORS_GRID:
        model = make_model(q, n).fit(X[fit], y[fit], sample_weight=w)
        losses[n] = pinball(y[valid], model.predict(X[valid]), q)
    return min(losses, key=losses.get)


def walk_forward_lgbm(features, start_test="2024-01-01", end_test="2024-12-31", feature_cols=None,
                      target="delta", group_cols=GROUP_COLS, quantiles=QUANTILES,
                      make_model=lgbm_quantile_model, half_life_months=None, train_years=None):
    if target not in ("level", "delta"):
        raise ValueError('target must be "level" or "delta"')
    if 0.5 not in quantiles:
        raise ValueError("quantiles must include 0.5 (the prediction)")
    feature_cols = list(
        feature_cols) if feature_cols is not None else model_feature_columns(features)
    quantiles = sorted(quantiles)
    splitter = WalkForwardSplitter(
        start_test=start_test, end_test=end_test, freq="M")
    results, tuning = [], []

    for train, test in splitter.splits(features):
        for key, te in test.groupby(list(group_cols)):
            key = key if isinstance(key, tuple) else (key,)
            in_group = (train[list(group_cols)] == pd.Series(
                key, index=list(group_cols))).all(axis=1)
            tr = train[in_group].dropna(subset=["y", "lag1"]).sort_values("gc")
            if train_years is not None:
                tr = tr[tr["gc"] >= te["gc"].min(
                ) - pd.DateOffset(years=train_years)]
            y_train = tr["y"] - tr["lag1"] if target == "delta" else tr["y"]
            weights = None
            if half_life_months is not None:
                weights = recency_weights(
                    tr["gc"], tr["gc"].max(), half_life_months).to_numpy()

            preds = []
            for q in quantiles:
                n = choose_n_estimators(
                    tr, feature_cols, y_train, q, make_model, weights)
                model = make_model(q, n).fit(
                    tr[feature_cols], y_train, sample_weight=weights)
                pred = model.predict(te[feature_cols])
                if target == "delta":
                    pred = pred + te["lag1"].to_numpy()
                preds.append(pred)
                tuning.append({"month": te["gc"].min().strftime("%Y-%m"), **dict(zip(group_cols, key)),
                               "quantile": q, "n_estimators": n, "n_train": len(tr)})

            # no quantile crossing: sort the predictions of each auction (p10 <= p50 <= p90)
            preds = np.sort(np.column_stack(preds), axis=1)

            out = te[["auction_id", "freq", "direction",
                      "series", "gc", "y"]].copy()
            for j, q in enumerate(quantiles):
                out[f"p{round(100 * q)}_lgbm"] = preds[:, j]
            out["pred_lgbm"] = out["p50_lgbm"]
            out["pred_baseline"] = te["lag1"]
            results.append(out)

    result = pd.concat(results, ignore_index=True)
    result.attrs["tuning"] = pd.DataFrame(tuning)
    return result


def walk_forward_lgbm_many(jobs, n_jobs=N_PARALLEL, **common):
    """Run several walk_forward_lgbm at the same time, one process per job.
    jobs:   {name: dict of walk_forward_lgbm arguments}, e.g. {"x": dict(features=f, feature_cols=cols)}
    common: arguments shared by every job (start_test, end_test, ...); a job's own arguments win.
    Returns {name: predictions}, the same as calling walk_forward_lgbm once per job.
    """
    names = list(jobs)
    results = Parallel(n_jobs=min(n_jobs, len(names)))(
        delayed(walk_forward_lgbm)(**{**common, **jobs[name]}) for name in names
    )
    return dict(zip(names, results))


def selected_features(auctions):
    """Feature table with every input of lgbm_selected (same steps as notebooks/lgbm_tuning.ipynb)."""
    features = add_model_features(build_features(auctions, ratio_lags=1))
    features = add_lag_features(features)
    features = add_other_direction_features(features, auctions)
    features = add_weekly_features(features, auctions)
    features = add_awarded_features(features, auctions)
    prices_ch = load_day_ahead(ROOT / "data" / "raw" / "external" / "day_ahead_ch.parquet")
    n = len(features)
    features = add_day_ahead_features(features, prices_ch)
    assert len(features) == n, "the day-ahead merge changed the number of auctions"
    return features


def walk_forward_lgbm_selected(features, start_test=TEST_START, end_test=None, quantiles=QUANTILES, extra_inputs=()):
    """lgbm_selected: one walk-forward per frequency (run at the same time), each with its own inputs,
    LightGBM parameters, weighting and training window. Returns the predictions of both, as walk_forward_lgbm.
    extra_inputs: columns added to the inputs of both frequencies, to test a new input on top of the final model
    (e.g. notebooks/lgbm_demand_whatif.ipynb); empty for lgbm_selected itself."""
    jobs = {
        freq: dict(features=features[features["freq"] == freq], feature_cols=cols + list(extra_inputs),
                   make_model=partial(lgbm_quantile_model, **SELECTED_PARAMS[freq]),
                   half_life_months=SELECTED_HALF_LIFE_MONTHS[freq], train_years=SELECTED_TRAIN_YEARS[freq])
        for freq, cols in SELECTED_INPUTS.items()
    }
    preds = walk_forward_lgbm_many(jobs, start_test=start_test, end_test=end_test, quantiles=quantiles)
    tuning = pd.concat([p.attrs["tuning"].assign(freq=f) for f, p in preds.items()], ignore_index=True)
    for p in preds.values():
        p.attrs = {}          # pd.concat cannot compare DataFrames kept in attrs
    result = pd.concat(preds.values(), ignore_index=True)
    result.attrs["tuning"] = tuning
    return result


def to_contract(preds, model_name=MODEL_NAME):
    out = pd.DataFrame({
        "auction_id": preds["auction_id"],
        "marginal_price_pred": 10 ** preds["pred_lgbm"],
        "model": model_name,
    })
    if {"p10_lgbm", "p90_lgbm"}.issubset(preds.columns):
        out["marginal_price_p10"] = 10 ** preds["p10_lgbm"]
        out["marginal_price_p90"] = 10 ** preds["p90_lgbm"]
    return out


if __name__ == "__main__":

    FREQUENCIES = ("daily", "weekly")
    RESULTS_DIR = ROOT / "results"

    auctions = prepare_auctions(build_auctions(product="mFRR"), FREQUENCIES)
    features = add_model_features(build_features(
        auctions))                     # lags + one-hots
    features_ref = add_other_direction_features(
        add_lag_features(features), auctions)
    base_cols = model_feature_columns(features)

    variants = {
        # earlier final model (same setting for both frequencies)
        "lgbm_calendar2": (features_ref, base_cols + LAG_FEATURES + OTHER_DIRECTION_FEATURES + CALENDAR_FEATURES2),
        # first LightGBM
        "lgbm_quantile": (features, base_cols),
    }

    # default: the final model; other variants by name, e.g. uv run python -m src.models.lgbm lgbm_calendar2
    models = sys.argv[1:] or ["lgbm_selected"]
    unknown = [m for m in models if m != "lgbm_selected" and m not in variants]
    if unknown:
        raise SystemExit(
            f"unknown model(s) {unknown}, choose from {['lgbm_selected', *variants]}")

    for name in models:
        if name == "lgbm_selected":
            preds = walk_forward_lgbm_selected(selected_features(auctions), start_test=TEST_START, end_test=None)
        else:
            feats, cols = variants[name]
            preds = walk_forward_lgbm(
                feats, start_test=TEST_START, end_test=None, feature_cols=cols)
        contract = to_contract(preds, name)
        metrics = evaluate(contract, auctions)
        save(contract, metrics, RESULTS_DIR)

        print(
            f"\n{name}: predictions_{name}.parquet and metrics_{name}.parquet saved in {RESULTS_DIR}")
        print(metrics.round(3).to_string(index=False))
        print("number of trees chosen (per quantile):")
        print(preds.attrs["tuning"].groupby("quantile")[
              "n_estimators"].value_counts().unstack(fill_value=0))