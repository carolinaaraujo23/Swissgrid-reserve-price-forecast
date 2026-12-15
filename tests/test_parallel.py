"""walk_forward_parallel: same predictions as the sequential walk-forward, whatever the number of cores."""

import pandas as pd
from test_features import make_weekly_auctions

from src.features.build_features import add_model_features, build_features
from src.models.lgbm import walk_forward_lgbm
from src.models.parallel import month_ranges, walk_forward_parallel
from src.models.ridge import walk_forward_ridge

KW = dict(start_test="2024-03-01", end_test="2024-05-31")


def _feats():
    return add_model_features(build_features(make_weekly_auctions()))


def test_month_ranges():
    assert month_ranges(_feats(), **KW) == [
        ("2024-03-01", "2024-03-31"), ("2024-04-01", "2024-04-30"), ("2024-05-01", "2024-05-31")]


def test_lgbm_parallel_equals_sequential():
    feats = _feats()
    sequential = walk_forward_lgbm(feats, **KW)
    for n_jobs in (1, 3):
        parallel = walk_forward_parallel(walk_forward_lgbm, feats, n_jobs=n_jobs, **KW)
        pd.testing.assert_frame_equal(parallel, sequential)
        pd.testing.assert_frame_equal(parallel.attrs["tuning"], sequential.attrs["tuning"])


def test_ridge_parallel_equals_sequential():
    feats = _feats()
    sequential = walk_forward_ridge(feats, **KW)
    parallel = walk_forward_parallel(walk_forward_ridge, feats, n_jobs=3, **KW)
    pd.testing.assert_frame_equal(parallel, sequential)
