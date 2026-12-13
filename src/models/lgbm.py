"""LightGBM quantile models of the mFRR marginal price (daily and weekly auctions).

Monthly walk-forward: before each test month, for each freq x direction, one LightGBM per quantile is trained with the
pinball loss on every auction already published; the predictions of an auction are sorted so that they never cross.
The final model, lgbm_selected, is chosen separately for the daily and the weekly auctions in notebooks/lgbm.ipynb
(inputs), lgbm_external.ipynb (day-ahead prices) and lgbm_tuning.ipynb (hyperparameters, weighting).

Run the test period (2025 -> end of the data), check the predictions and save them in results/:
    uv run python -m src.models.lgbm
"""
from functools import partial

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMRegressor

from src.data.data import ROOT, build_auctions, prepare_auctions
from src.evaluation import Metrics, WalkForwardSplitter
from src.features.build_features import (
    add_awarded_features, add_lag_features, add_model_features, add_other_direction_features,
    add_weekly_features, build_features,
)
from src.features.external import add_day_ahead_features, load_day_ahead
from src.models.ridge import GROUP_COLS, TEST_START, evaluate, model_feature_columns, save

QUANTILES = (0.1, 0.5, 0.9)
MODEL_NAME = "lgbm_selected"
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


def recency_weights(gc, reference, half_life_months):
    """Weight of each training auction: 1 at `reference`, halved every `half_life_months` before it."""
    age_months = (reference - gc).dt.total_seconds() / (30.44 * 24 * 3600)
    return 0.5 ** (age_months / half_life_months)


def choose_n_estimators(tr, feature_cols, y_train, q, make_model=lgbm_quantile_model, weights=None):
    """Number of trees of N_ESTIMATORS_GRID with the lowest pinball loss on the last VALID_MONTHS months of the
    training data (fit on the auctions published before them); the smallest one when there are too few auctions."""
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
        losses[n] = Metrics.pinball(y[valid], model.predict(X[valid]), q)
    return min(losses, key=losses.get)


def walk_forward_lgbm(features, start_test="2024-01-01", end_test="2024-12-31", feature_cols=None,
                      target="delta", group_cols=GROUP_COLS, quantiles=QUANTILES,
                      make_model=lgbm_quantile_model, half_life_months=None, train_years=None):
    """Monthly walk-forward over [start_test, end_test], one LightGBM per group (default freq × direction) and quantile.

    target: "level" (y) or "delta" (y − lag1, lag1 added back to the predictions). half_life_months: weight of a
    training auction halved every half_life_months; train_years: only the last train_years of training data.
    Returns one row per test auction with p{q}_lgbm for each quantile, pred_lgbm (= p50) and pred_baseline (= lag1),
    in log10; attrs["tuning"] holds the number of trees chosen per month, group and quantile.
    """
    if target not in ("level", "delta"):
        raise ValueError('target must be "level" or "delta"')
    if 0.5 not in quantiles:
        raise ValueError("quantiles must include 0.5 (the prediction)")
    feature_cols = list(feature_cols) if feature_cols is not None else model_feature_columns(features)
    quantiles = sorted(quantiles)
    splitter = WalkForwardSplitter(start_test=start_test, end_test=end_test, freq="M")
    results, tuning = [], []

    for train, test in splitter.splits(features):
        for key, te in test.groupby(list(group_cols)):
            key = key if isinstance(key, tuple) else (key,)
            in_group = train[list(group_cols)].eq(list(key)).all(axis=1)
            tr = train[in_group].dropna(subset=["y", "lag1"]).sort_values("gc")
            if train_years is not None:
                tr = tr[tr["gc"] >= te["gc"].min() - pd.DateOffset(years=train_years)]
            y_train = tr["y"] - tr["lag1"] if target == "delta" else tr["y"]
            weights = None
            if half_life_months is not None:
                weights = recency_weights(tr["gc"], tr["gc"].max(), half_life_months).to_numpy()

            preds = []
            for q in quantiles:
                n = choose_n_estimators(tr, feature_cols, y_train, q, make_model, weights)
                model = make_model(q, n).fit(tr[feature_cols], y_train, sample_weight=weights)
                pred = model.predict(te[feature_cols])
                if target == "delta":
                    pred = pred + te["lag1"].to_numpy()
                preds.append(pred)
                tuning.append({"month": te["gc"].min().strftime("%Y-%m"), **dict(zip(group_cols, key)),
                               "quantile": q, "n_estimators": n, "n_train": len(tr)})

            # no quantile crossing: sort the predictions of each auction (p10 <= p50 <= p90)
            preds = np.sort(np.column_stack(preds), axis=1)

            out = te[["auction_id", "freq", "direction", "series", "gc", "y"]].copy()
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


def input_importance(features, test_start, groups, n_estimators=300):
    """Importance of each input of lgbm_selected, one p50 model per freq × direction trained once on the auctions
    published before test_start (inputs, hyperparameters and weighting of its frequency):
    - shap: mean absolute contribution of the input to the predictions of the auctions after test_start
      (LightGBM pred_contrib), as a share of the total;
    - gain: reduction of the loss by the cuts on the input during training, as a share of the total.
    groups: list of (freq, direction). Returns one row per freq, direction and input."""
    start = pd.Timestamp(test_start, tz="UTC")
    rows = []
    for freq, direction in groups:
        inputs = SELECTED_INPUTS[freq]
        group = features[(features["freq"] == freq) & (features["direction"] == direction)]
        train = group[group["avail"] < start].dropna(subset=["y", "lag1"])
        test = group[group["gc"] >= start].dropna(subset=["y", "lag1"])
        half_life = SELECTED_HALF_LIFE_MONTHS[freq]
        weights = None if half_life is None else recency_weights(train["gc"], train["gc"].max(), half_life)

        model = lgbm_quantile_model(0.5, n_estimators, **SELECTED_PARAMS[freq])
        model.fit(train[inputs], train["y"] - train["lag1"], sample_weight=weights)
        shap = np.abs(model.predict(test[inputs], pred_contrib=True)[:, :-1]).mean(axis=0)   # last column: base value
        gain = model.booster_.feature_importance(importance_type="gain")
        rows.append(pd.DataFrame({"freq": freq, "direction": direction, "input": inputs,
                                  "shap": shap / shap.sum(), "gain": gain / gain.sum()}))
    return pd.concat(rows, ignore_index=True)


def to_contract(preds, model_name=MODEL_NAME):
    """PREDICTION_CONTRACT format (CHF/MW): p50 as the prediction, p10 and p90 when computed."""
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
    auctions = prepare_auctions(build_auctions(product="mFRR"), ("daily", "weekly"))
    preds = walk_forward_lgbm_selected(selected_features(auctions), start_test=TEST_START, end_test=None)
    contract = to_contract(preds, "lgbm_selected")
    metrics = evaluate(contract, auctions)
    save(contract, metrics, ROOT / "results")
    print(f"lgbm_selected: predictions and metrics saved in {ROOT / 'results'}")
    print(metrics.round(3).to_string(index=False))
