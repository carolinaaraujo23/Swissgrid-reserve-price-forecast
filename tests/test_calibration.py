"""Calibration: quantile columns of a walk-forward output and share of prices below each quantile."""

import numpy as np
import pandas as pd

from src.models.calibration import observed_frequency, quantile_columns


def _preds():
    # prices 1, 2, 3, 4 and a no-buy; p10 = 2.5 for every auction (2 of the 4 priced auctions below it)
    return pd.DataFrame({
        "freq": "daily", "direction": "upwards",
        "y": [1.0, 2.0, 3.0, 4.0, np.nan],
        "p10_m": 2.5, "p90_m": 10.0, "pred_m": 0.0,
    })


def test_quantile_columns():
    assert quantile_columns(_preds(), "m") == {0.1: "p10_m", 0.9: "p90_m"}     # pred_m is not a quantile


def test_observed_frequency():
    obs = observed_frequency(_preds(), "m")
    assert obs.loc[("daily", "upwards"), 0.1] == 0.5          # no-buy auction not counted
    assert obs.loc[("daily", "upwards"), 0.9] == 1.0
