"""LightGBM quantile model: quantile order and leakage (future perturbation)."""

import pandas as pd
from test_features import make_weekly_auctions, perturbe_future

from src.evaluation import to_contract
from src.features.build_features import add_model_features, build_features
from src.models.lgbm import walk_forward_lgbm

KW = dict(start_test="2024-03-01", end_test="2024-05-31")


def test_quantiles_do_not_cross():
    feats = add_model_features(build_features(make_weekly_auctions()))
    preds = walk_forward_lgbm(feats, **KW)
    assert len(preds) > 0
    assert (preds["p10_lgbm"] <= preds["p50_lgbm"]).all()
    assert (preds["p50_lgbm"] <= preds["p90_lgbm"]).all()
    contract = to_contract(preds, "lgbm", suffix="lgbm")
    assert (contract["marginal_price_p10"] <= contract["marginal_price_pred"]).all()
    assert (contract["marginal_price_pred"] <= contract["marginal_price_p90"]).all()
    assert (contract["marginal_price_pred"] > 0).all()


def test_lgbm_predictions_do_not_change_when_future_is_perturbed():
    auctions = make_weekly_auctions()
    t = pd.Timestamp("2024-03-26 12:00", tz="UTC")

    preds = walk_forward_lgbm(add_model_features(build_features(auctions)), **KW).set_index("auction_id")
    perturbed = add_model_features(build_features(perturbe_future(auctions, t)))
    perturbed_preds = walk_forward_lgbm(perturbed, **KW).set_index("auction_id")

    past = preds["gc"] <= t
    for col in ["p10_lgbm", "p50_lgbm", "p90_lgbm"]:
        pd.testing.assert_series_equal(preds.loc[past, col], perturbed_preds.loc[past, col])
    assert not preds.loc[~past, "p50_lgbm"].equals(perturbed_preds.loc[~past, "p50_lgbm"])
