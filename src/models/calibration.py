"""Calibration of predicted quantiles.

A quantile q_tau is calibrated when the price falls below it in a share tau of the auctions. When we bid
q_tau, this share is also the share of our bids that are rejected.
"""
import pandas as pd


def quantile_columns(preds, model):
    """{tau: column} for the quantile columns of a walk-forward output, e.g. {0.1: "p10_lgbm", ...}."""
    cols = {}
    for c in preds.columns:
        name = c.removesuffix(f"_{model}")
        if name != c and name.startswith("p") and name[1:].isdigit():
            cols[int(name[1:]) / 100] = c
    return dict(sorted(cols.items()))


def observed_frequency(preds, model):
    """Share of priced auctions with a price below each quantile (= rejection rate when bidding it).
    Rows: freq x direction, columns: tau."""
    p = preds[preds["y"].notna()]
    return pd.DataFrame({
        tau: (p["y"] < p[col]).groupby([p["freq"], p["direction"]]).mean()
        for tau, col in quantile_columns(preds, model).items()
    })
