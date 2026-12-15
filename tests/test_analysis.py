"""Unit tests of the per-auction analysis tools (src/evaluation/analysis.py).

Small hand-made tables with known answers: no real data needed.
Run with: uv run pytest tests/test_analysis.py
"""

import numpy as np
import pandas as pd
import pytest

from src.evaluation.analysis import (
    block_bootstrap_ci,
    compare_models,
    paired_diff,
    per_auction_errors,
)


def make_auctions():
    """3 days x 2 blocks of daily downwards, 3 weekly upwards, one no-buy auction, one auction before 2025."""
    rows = []
    for d, day in enumerate(["2025-01-06", "2025-01-07", "2025-02-03"]):
        for b, block in enumerate(["00_04", "04_08"]):
            rows.append((f"d{d}{b}", "daily", "downwards", block, day, f"{day} 13:30", 10.0 * (d + 1) + b))
    for w, day in enumerate(["2025-01-07", "2025-01-14", "2025-02-11"]):
        rows.append((f"w{w}", "weekly", "upwards", "", day, f"{day} 12:00", 100.0 + 10 * w))
    rows.append(("nobuy", "daily", "downwards", "00_04", "2025-02-04", "2025-02-04 13:30", None))
    rows.append(("old", "daily", "downwards", "00_04", "2024-12-20", "2024-12-20 13:30", 50.0))

    df = pd.DataFrame(rows, columns=["auction_id", "freq", "direction", "block", "date", "gc", "marginal"])
    df["gc"] = pd.to_datetime(df["gc"], utc=True)
    df["date"] = pd.to_datetime(df["date"])
    df["marginal"] = df["marginal"].astype(float)
    df["y"] = np.log10(df["marginal"])
    df["avail"] = df["gc"] + pd.Timedelta(hours=2)
    df["series"] = df["freq"] + "|" + df["direction"] + "|" + df["block"].replace("", "week")
    return df


AUCTIONS = make_auctions()
TEST = AUCTIONS[AUCTIONS["auction_id"] != "old"]


def preds(factor, quantiles=True, spread=1.5):
    """Prediction = actual price x factor (no-buy: 1 CHF); p10 / p90 = prediction / and x spread."""
    price = (TEST["marginal"] * factor).fillna(1.0).to_numpy()
    out = pd.DataFrame({"auction_id": TEST["auction_id"].to_numpy(), "marginal_price_pred": price})
    if quantiles:
        out["marginal_price_p10"] = price / spread
        out["marginal_price_p90"] = price * spread
    return out


# "good" is 10% too high (inside [p10, p90]), "bad" 2 times too high, "base" has no quantiles
PREDS = {"good": preds(1.1), "bad": preds(2.0), "base": preds(0.8, quantiles=False)}


@pytest.fixture
def errors():
    return per_auction_errors(PREDS, AUCTIONS)


# --- per_auction_errors ---------------------------------------------------------


# --- paired_diff ------------------------------------------------------------------

def test_paired_diff_mean_is_difference_of_mae(errors):
    d = paired_diff(errors, "good", "bad")
    assert len(d) == 9
    mae = errors.groupby(["model", "freq", "direction"])["abs_err"].mean()
    for (freq, direction), g in d.groupby(["freq", "direction"]):
        assert g["diff"].mean() == pytest.approx(mae[("good", freq, direction)] - mae[("bad", freq, direction)])
    assert (d["diff"] < 0).all()                                  # good better: negative


# --- block_bootstrap_ci -------------------------------------------------------------

def make_diff(n_days=300, per_day=6, mean=-0.05, day_sd=0.1, noise_sd=0.0, seed=1):
    """One group; every auction of a day shares the same day effect (correlated within the day)."""
    rng = np.random.default_rng(seed)
    day_effect = rng.normal(mean, day_sd, n_days)
    rows = [(f"a{d}_{k}", "daily", "downwards", d, day_effect[d] + rng.normal(0, noise_sd))
            for d in range(n_days) for k in range(per_day)]
    return pd.DataFrame(rows, columns=["auction_id", "freq", "direction", "date", "diff"])


def test_bootstrap_ci_contains_true_mean():
    ci = block_bootstrap_ci(make_diff(noise_sd=0.05), block_col="date").iloc[0]
    assert ci["ci_low"] < -0.05 < ci["ci_high"]
    assert ci["significant"]
    assert ci["n"] == 1800 and ci["n_blocks"] == 300


# --- worst_n --------------------------------------------------------------------------


# --- compare_models -----------------------------------------------------------------------

def test_compare_models_winner_and_relative_change(errors):
    c = compare_models(errors, "good", "bad").set_index(["freq", "direction"])
    assert set(c["winner"]) <= {"good", "tie"}                    # good is 10% off, bad 2 times off
    assert (c["mean"] < 0).all()                                  # A − B < 0: A better
    np.testing.assert_allclose(c["mean_rel"], c["mean"] / c["ref"])
    swapped = compare_models(errors, "bad", "good").set_index(["freq", "direction"])
    np.testing.assert_allclose(swapped["mean"], -c["mean"])
