"""Unit tests of the evaluation harness (src/evaluation/evaluation.py).

Small hand-made tables with known answers: no real data needed.
Run with: uv run pytest tests/test_evaluation.py
"""

import numpy as np
import pandas as pd
import pytest

from src.evaluation import Evaluator, Metrics, PredictionValidator, WalkForwardSplitter


def make_auctions(rows):
    """rows: list of (auction_id, freq, direction, gate_closure_utc, marginal_price).

    marginal_price None = no-buy auction. Columns follow src.data.data.build_auctions.
    """
    df = pd.DataFrame(rows, columns=["auction_id", "freq", "direction", "gc", "marginal"])
    df["gc"] = pd.to_datetime(df["gc"], utc=True)
    df["marginal"] = df["marginal"].astype(float)
    df["y"] = np.log10(df["marginal"])
    df["avail"] = df["gc"] + pd.Timedelta(hours=2)
    df["series"] = df["freq"] + "|" + df["direction"]
    return df


def perfect_preds(auctions, model="m"):
    """Exact predictions for every auction (no-buy ones get an arbitrary price)."""
    return pd.DataFrame({
        "auction_id": auctions["auction_id"],
        "marginal_price_pred": auctions["marginal"].fillna(1.0),
        "model": model,
    })


# 4 groups (freq x direction), one no-buy auction, one auction before the test period
AUCTIONS = make_auctions([
    ("old",  "daily",  "upwards",   "2024-12-20 13:30", 50.0),   # before 2025: never scored
    ("du1",  "daily",  "upwards",   "2025-01-10 13:30", 10.0),
    ("du2",  "daily",  "upwards",   "2025-01-11 13:30", 100.0),
    ("dd1",  "daily",  "downwards", "2025-01-10 13:30", 5.0),
    ("dd2",  "daily",  "downwards", "2025-01-11 13:30", None),   # no-buy: never scored
    ("wu1",  "weekly", "upwards",   "2025-01-07 12:00", 200.0),
    ("wd1",  "weekly", "downwards", "2025-01-07 12:00", 20.0),
])


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def test_pinball_matches_roadmap_formula():
    rng = np.random.default_rng(0)
    y, p = rng.normal(size=50), rng.normal(size=50)
    d = y - p
    for q in (0.1, 0.5, 0.9):
        assert Metrics.pinball(y, p, q) == pytest.approx(np.mean(np.maximum(q * d, (q - 1) * d)))


def test_coverage_counts_bounds_as_inside():
    y = [1.0, 2.0, 3.0, 4.0]
    lo = [1.0, 1.5, 3.5, 3.0]      # y=1 sits exactly on lo, y=3 is below lo
    hi = [2.0, 2.0, 4.0, 4.0]      # y=2 and y=4 sit exactly on hi
    assert Metrics.coverage(y, lo, hi) == pytest.approx(0.75)


# ---------------------------------------------------------------------------
# WalkForwardSplitter
# ---------------------------------------------------------------------------

SPLIT_DF = make_auctions([
    ("nov",        "daily", "upwards", "2024-11-15 13:30", 10.0),
    ("dec_late",   "daily", "upwards", "2024-12-31 23:30", 10.0),  # known 2025-01-01 01:30
    ("jan_first",  "daily", "upwards", "2025-01-01 00:00", 10.0),
    ("jan_last",   "daily", "upwards", "2025-01-31 23:00", 10.0),  # known 2025-02-01 01:00
    ("mar",        "daily", "upwards", "2025-03-10 13:30", 10.0),  # February is empty
])


def test_train_never_overlaps_test():
    for train, test in WalkForwardSplitter().splits(SPLIT_DF):
        assert (train["avail"] < test["gc"].min()).all()
        assert set(train["auction_id"]).isdisjoint(test["auction_id"])


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------


def test_missing_prediction_raises():
    preds = perfect_preds(AUCTIONS)
    preds = preds[preds["auction_id"] != "du2"]
    with pytest.raises(ValueError, match="no prediction"):
        Evaluator(actuals=AUCTIONS).evaluate(preds)


# ---------------------------------------------------------------------------
# PredictionValidator
# ---------------------------------------------------------------------------

def valid_preds():
    return pd.DataFrame({
        "auction_id": ["a", "b", "c"],
        "marginal_price_pred": [10.0, 20.0, 30.0],
        "marginal_price_p10": [5.0, 10.0, 15.0],
        "marginal_price_p90": [20.0, 40.0, 60.0],
        "model": "m",
    })


def test_valid_file_passes(tmp_path):
    PredictionValidator.validate(valid_preds(), expected_ids=["a", "b", "c"])

    path = tmp_path / "predictions_m.parquet"
    valid_preds().to_parquet(path, index=False)
    PredictionValidator.validate(str(path))

    path = tmp_path / "predictions_m.csv"
    valid_preds().to_csv(path, index=False)
    PredictionValidator.validate(str(path))
