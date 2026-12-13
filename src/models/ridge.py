"""Ridge models of the mFRR marginal price (daily and weekly auctions).

Monthly walk-forward (WalkForwardSplitter): before each test month, one Ridge per freq × direction is trained on
every auction already published, and the month is predicted. Inputs are standardised (StandardScaler) before the
L2 penalty. The target is the log10 price ("level") or its change from the last known price ("delta", y − lag1).
The p10 … p90 are the prediction plus the quantiles of the training residuals.

The final linear model, ridge_selected, is chosen in notebooks/ridge.ipynb on the validation period 2022–2024,
separately for the daily and the weekly auctions: starting variant, inputs, alpha and bid quantile.

Run the test period (2025 → end of the data), check the predictions and save them in results/:
    uv run python -m src.models.ridge                    # ridge_selected
    uv run python -m src.models.ridge ridge_lags3 ...    # other variants by name
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluation import Evaluator, PredictionValidator, WalkForwardSplitter
from src.features.build_features import (
    CALENDAR_ONEHOT_FEATURES, OTHER_DIRECTION_FEATURES,
    add_calendar_onehots, add_lag_features, add_model_features, add_other_direction_features, build_features,
    lag_columns,
)

FEATURES = ["lag1", "lag2", "lag3"]
GROUP_COLS = ["freq", "direction"]
MODEL_NAME = "ridge_lags3"
TEST_START = "2025-01-01"
QUANTILES = (0.1, 0.9)

# ridge_selected, chosen per frequency in notebooks/ridge.ipynb (validation 2022–2024):
# starting point ridge_allfeats_delta (daily) / ridge_lags3_delta (weekly), target delta, one Ridge per direction;
# inputs after adding (§ 3) and removing (§ 4) groups (see selected_feature_columns); alpha of § 5
SELECTED_ALPHA = {"daily": 3000.0, "weekly": 100.0}



def onehot_columns(features):
    """Block and day-type one-hots made by add_model_features, without block_week / daytype_week (constant
    within a model: always 1 in the weekly auctions, always 0 in the daily ones)."""
    return [c for c in features.columns if c.startswith(("block_", "daytype_")) and not c.endswith("_week")]


def model_feature_columns(features):
    """Lags + the block and day-type one-hots made by add_model_features."""
    return lag_columns(features) + onehot_columns(features)


def selected_feature_columns(features, freq):
    """Inputs of ridge_selected for one frequency (ridge.ipynb § 3–4), `features` from selected_features()."""
    if freq == "daily":
        return (["lag2", "lag3"] + onehot_columns(features) + ["lag_std"] + OTHER_DIRECTION_FEATURES
                + CALENDAR_ONEHOT_FEATURES)
    if freq == "weekly":
        # month one-hots only: a weekly auction always closes on the same day, so dow_0 ... dow_6 are constant
        return FEATURES + ["lag_std"] + [c for c in CALENDAR_ONEHOT_FEATURES if c.startswith("month_")]
    raise ValueError(f"unknown frequency {freq!r}")


def selected_features(auctions):
    """Feature table with every input of ridge_selected (lags, one-hots, lag_std, other direction, calendar)."""
    features = add_lag_features(add_model_features(build_features(auctions)))
    features = add_other_direction_features(features, auctions)
    return add_calendar_onehots(features)


def walk_forward_ridge(features, start_test="2024-01-01", end_test="2024-12-31", alpha=1.0,
                       feature_cols=FEATURES, target="level", group_cols=GROUP_COLS,
                       quantiles=QUANTILES):
    """Monthly walk-forward over [start_test, end_test], one Ridge per group (default freq × direction).

    Training auctions with a missing input are dropped. Auctions to predict are all kept: missing lags are
    copied from the previous lag and, if none is known, every missing input takes the training median.
    target: "level" (y) or "delta" (y − lag1, lag1 added back to the prediction).
    Returns one row per test auction with pred_ridge, p{q}_ridge for each quantile (prediction + quantile q of
    the training residuals) and pred_baseline (= lag1), all in log10.
    """
    if target not in ("level", "delta"):
        raise ValueError('target must be "level" or "delta"')
    feature_cols = list(feature_cols)
    splitter = WalkForwardSplitter(start_test=start_test, end_test=end_test, freq="M")
    results = []

    for train, test in splitter.splits(features):
        for key, te in test.groupby(list(group_cols)):

            key = key if isinstance(key, tuple) else (key,)
            in_group = (train[list(group_cols)] == pd.Series(key, index=list(group_cols))).all(axis=1)
            tr = train[in_group].dropna(subset=feature_cols + ["y"])
            y_train = tr["y"] - tr["lag1"] if target == "delta" else tr["y"]

            model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
            model.fit(tr[feature_cols], y_train)

            X = te[feature_cols].copy()
            lags = [c for c in lag_columns(features) if c in feature_cols]
            X[lags] = X[lags].ffill(axis=1)
            X = X.fillna(tr[feature_cols].median())

            pred = model.predict(X)
            pred_train = model.predict(tr[feature_cols])
            if target == "delta":
                pred = pred + te["lag1"].to_numpy()
                pred_train = pred_train + tr["lag1"].to_numpy()
            errors = tr["y"].to_numpy() - pred_train

            out = te[["auction_id", "freq", "direction", "series", "gc", "y"]].copy()
            out["pred_ridge"] = pred
            for q in quantiles:
                out[f"p{round(100 * q)}_ridge"] = pred + np.quantile(errors, q)
            out["pred_baseline"] = te["lag1"]
            results.append(out)

    return pd.concat(results, ignore_index=True)


def walk_forward_ridge_selected(features, start_test=TEST_START, end_test=None, quantiles=QUANTILES):
    """ridge_selected: one walk_forward_ridge per frequency, with the inputs and alpha of that frequency
    (selected_feature_columns, SELECTED_ALPHA), target delta. `features` from selected_features()."""
    parts = []
    for freq in SELECTED_ALPHA:
        f = features[features["freq"] == freq]
        if f.empty:
            continue
        parts.append(walk_forward_ridge(f, start_test=start_test, end_test=end_test, alpha=SELECTED_ALPHA[freq],
                                        feature_cols=selected_feature_columns(features, freq), target="delta",
                                        quantiles=quantiles))
    return pd.concat(parts, ignore_index=True)


def to_contract(preds, model_name=MODEL_NAME):
    """PREDICTION_CONTRACT format (CHF/MW): pred_ridge as the prediction, plus p10 / p90 when computed."""
    out = pd.DataFrame({
        "auction_id": preds["auction_id"],
        "marginal_price_pred": 10 ** preds["pred_ridge"],
        "model": model_name,
    })
    if {"p10_ridge", "p90_ridge"}.issubset(preds.columns):
        # the contract requires p10 <= pred <= p90
        out["marginal_price_p10"] = 10 ** np.minimum(preds["p10_ridge"], preds["pred_ridge"])
        out["marginal_price_p90"] = 10 ** np.maximum(preds["p90_ridge"], preds["pred_ridge"])
    return out


def evaluate(contract_preds, auctions, start_test=TEST_START):
    """Check the prediction file (every test auction predicted, contract rules) and score it per freq × direction."""
    test_ids = auctions.loc[auctions["gc"] >= pd.Timestamp(start_test, tz="UTC"), "auction_id"]
    PredictionValidator.validate(contract_preds, expected_ids=test_ids)
    return Evaluator(actuals=auctions, start_test=start_test).evaluate(contract_preds)


def save(contract_preds, metrics, results_dir):
    """Write predictions_<model>.parquet and metrics_<model>.parquet in results_dir."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    model = contract_preds["model"].iloc[0]
    contract_preds.to_parquet(results_dir / f"predictions_{model}.parquet", index=False)
    metrics.to_parquet(results_dir / f"metrics_{model}.parquet", index=False)


if __name__ == "__main__":
    from src.data.data import ROOT, build_auctions, prepare_auctions

    FREQUENCIES = ("daily", "weekly")
    RESULTS_DIR = ROOT / "results"

    auctions = prepare_auctions(build_auctions(product="mFRR"), FREQUENCIES)
    features = selected_features(auctions)
    variants = {
        "ridge_lags3": dict(feature_cols=FEATURES, target="level"),
        "ridge_lags3_delta": dict(feature_cols=FEATURES, target="delta"),
        "ridge_allfeats_delta": dict(feature_cols=model_feature_columns(features), target="delta"),
        "ridge_lags3_delta_per_series": dict(feature_cols=FEATURES, target="delta", group_cols=["series"]),
    }

    # default: the final linear reference; other variants by name, e.g. uv run python -m src.models.ridge ridge_lags3
    models = sys.argv[1:] or ["ridge_selected"]
    unknown = [m for m in models if m != "ridge_selected" and m not in variants]
    if unknown:
        raise SystemExit(f"unknown model(s) {unknown}, choose from {['ridge_selected', *variants]}")

    for name in models:
        if name == "ridge_selected":
            preds = walk_forward_ridge_selected(features, start_test=TEST_START, end_test=None)
        else:
            preds = walk_forward_ridge(features, start_test=TEST_START, end_test=None, **variants[name])
        contract = to_contract(preds, name)
        metrics = evaluate(contract, auctions)
        save(contract, metrics, RESULTS_DIR)

        print(f"\n{name}: predictions_{name}.parquet and metrics_{name}.parquet saved in {RESULTS_DIR}")
        print(metrics.round(3).to_string(index=False))