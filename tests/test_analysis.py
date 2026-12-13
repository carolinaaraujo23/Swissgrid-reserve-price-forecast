"""Unit tests of the per-auction analysis tools (src/evaluation/analysis.py).

Small hand-made tables with known answers: no real data needed.
Run with: uv run pytest tests/test_analysis.py
"""

import numpy as np
import pandas as pd
import pytest

from src.evaluation import Evaluator
from src.evaluation.analysis import block_bootstrap_ci, error_by, paired_diff, per_auction_errors, worst_n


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

def test_same_auctions_and_scores_as_evaluator(errors):
    report = Evaluator(actuals=AUCTIONS).evaluate_many(PREDS).set_index(["model", "freq", "direction"])
    mine = errors.groupby(["model", "freq", "direction"])
    np.testing.assert_allclose(mine["abs_err"].mean(), report.loc[mine["abs_err"].mean().index, "mae"])
    assert (mine.size() == report.loc[mine.size().index, "n"]).all()

    with_q = report.dropna(subset=["coverage_80"])
    cov = errors.dropna(subset=["in_80"]).groupby(["model", "freq", "direction"])["in_80"].mean()
    np.testing.assert_allclose(cov.loc[with_q.index], with_q["coverage_80"].astype(float))
    pin = errors.dropna(subset=["pinball_q10"]).groupby(["model", "freq", "direction"])["pinball_q10"].mean()
    np.testing.assert_allclose(pin.loc[with_q.index], with_q["pinball_q10"].astype(float))


def test_no_buy_and_pre_test_auctions_are_not_scored(errors):
    assert not {"nobuy", "old"} & set(errors["auction_id"])
    assert len(errors) == 3 * 9


def test_signed_error(errors):
    good = errors[errors["model"] == "good"]
    np.testing.assert_allclose(good["err"], np.log10(1.1))      # too high: positive
    base = errors[errors["model"] == "base"]
    np.testing.assert_allclose(base["err"], np.log10(0.8))      # too low: negative
    np.testing.assert_allclose(errors["abs_err"], errors["err"].abs())


def test_coverage_is_nan_without_quantiles(errors):
    assert errors.loc[errors["model"] == "base", "in_80"].isna().all()
    assert (errors.loc[errors["model"] == "good", "in_80"] == 1).all()   # x1.1 inside [/1.5, x1.5]
    assert (errors.loc[errors["model"] == "bad", "in_80"] == 0).all()    # x2 outside


def test_month_and_week_columns(errors):
    first = errors[errors["auction_id"] == "d00"].iloc[0]
    assert str(first["month"]) == "2025-01"
    assert first["week"] == errors.loc[errors["auction_id"] == "d10", "week"].iloc[0]   # Mon 6 and Tue 7 Jan


# --- paired_diff ------------------------------------------------------------------

def test_paired_diff_mean_is_difference_of_mae(errors):
    d = paired_diff(errors, "good", "bad")
    assert len(d) == 9
    mae = errors.groupby(["model", "freq", "direction"])["abs_err"].mean()
    for (freq, direction), g in d.groupby(["freq", "direction"]):
        assert g["diff"].mean() == pytest.approx(mae[("good", freq, direction)] - mae[("bad", freq, direction)])
    assert (d["diff"] < 0).all()                                  # good better: negative


def test_paired_diff_sign_flips_when_swapped(errors):
    a = paired_diff(errors, "good", "bad").set_index("auction_id")["diff"]
    b = paired_diff(errors, "bad", "good").set_index("auction_id")["diff"]
    np.testing.assert_allclose(a, -b.loc[a.index])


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


def test_bootstrap_mean_is_mean_of_diff():
    d = make_diff()
    ci = block_bootstrap_ci(d).iloc[0]
    assert ci["mean"] == pytest.approx(d["diff"].mean())


def test_bootstrap_is_reproducible():
    d = make_diff()
    pd.testing.assert_frame_equal(block_bootstrap_ci(d, seed=3), block_bootstrap_ci(d, seed=3))


def test_blocks_widen_the_interval_when_errors_are_correlated():
    d = make_diff()       # the 6 auctions of a day are identical
    by_day = block_bootstrap_ci(d, block_col="date").iloc[0]
    by_auction = block_bootstrap_ci(d, block_col="auction_id").iloc[0]
    assert (by_day["ci_high"] - by_day["ci_low"]) > 1.8 * (by_auction["ci_high"] - by_auction["ci_low"])


def test_bootstrap_not_significant_around_zero():
    ci = block_bootstrap_ci(make_diff(mean=0.0, n_days=50)).iloc[0]
    assert ci["ci_low"] < 0 < ci["ci_high"]
    assert not ci["significant"]


def test_bootstrap_one_row_per_group(errors):
    d = paired_diff(errors, "good", "bad")
    ci = block_bootstrap_ci(d, block_col="date")
    assert set(zip(ci["freq"], ci["direction"])) == {("daily", "downwards"), ("weekly", "upwards")}
    assert ci.set_index("freq").loc["daily", "n_blocks"] == 3       # 3 delivery days


def test_bootstrap_weights_auctions_not_blocks():
    # day 0: one auction at -1, day 1: three auctions at 0 -> mean per auction -0.25, per day -0.5
    d = pd.DataFrame({"freq": "daily", "direction": "downwards",
                      "date": [0, 1, 1, 1], "diff": [-1.0, 0.0, 0.0, 0.0]})
    ci = block_bootstrap_ci(d, n_boot=5000).iloc[0]
    assert ci["mean"] == pytest.approx(-0.25)
    assert ci["ci_low"] == pytest.approx(-1.0) and ci["ci_high"] == pytest.approx(0.0)


# --- worst_n --------------------------------------------------------------------------

def test_worst_n_per_group(errors):
    w = worst_n(errors, "bad", n=2)
    assert len(w) == 4
    assert {"freq", "direction"} <= set(w.columns)
    assert w.groupby(["freq", "direction"]).size().eq(2).all()
    assert {"err_good", "err_bad", "err_base"} <= set(w.columns)


def test_worst_n_are_the_largest(errors):
    e = errors.copy()
    e.loc[(e["model"] == "bad") & (e["auction_id"] == "d21"), "abs_err"] = 9.0
    w = worst_n(e, "bad", n=1, by_group=False)
    assert list(w["auction_id"]) == ["d21"]


# --- error_by ---------------------------------------------------------------------------

def test_error_by_month(errors):
    by = error_by(errors, ["month"])
    daily_good = by[(by["model"] == "good") & (by["freq"] == "daily")].set_index("month")
    assert daily_good["n"].tolist() == [4, 2]                     # 2 days in January, 1 in February
    assert by.groupby("model")["n"].sum().eq(9).all()
    np.testing.assert_allclose(daily_good["mae"], np.log10(1.1))
    np.testing.assert_allclose(daily_good["rmse"], np.log10(1.1))
    np.testing.assert_allclose(daily_good["bias"], np.log10(1.1))


def test_error_by_no_key_matches_evaluator(errors):
    by = error_by(errors, []).set_index(["model", "freq", "direction"])
    report = Evaluator(actuals=AUCTIONS).evaluate_many(PREDS).set_index(["model", "freq", "direction"])
    np.testing.assert_allclose(by["mae"], report.loc[by.index, "mae"])
    np.testing.assert_allclose(by["rmse"], report.loc[by.index, "rmse"])
