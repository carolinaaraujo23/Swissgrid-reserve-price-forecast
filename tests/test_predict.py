"""Predictions script: file names and quantiles of the final models."""

from src.models.predict import MODELS, PERIODS, QUANTILES


def test_quantiles_cover_the_bids_and_the_interval():
    assert {0.1, 0.5, 0.9} <= set(QUANTILES)          # p10, p50 (prediction) and p90 of the project
    assert max(q for q in QUANTILES if q < 0.9) == 0.5  # candidate bids p5 ... p50
    assert set(PERIODS) == {"valid", "test"} and set(MODELS) == {"lgbm", "ridge"}
