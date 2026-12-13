"""Rolling recalibration: fixes a biased quantile, uses only results known before the month."""

import numpy as np
import pandas as pd

from src.models.calibration import calibration_error, observed_frequency, quantile_columns, recalibrate


def _make(n_days=400, bias=0.5, seed=0):
    """Daily auctions with y ~ N(0, 1) and quantiles shifted up by `bias` (too high: too many rejections)."""
    rng = np.random.default_rng(seed)
    gc = pd.date_range("2022-01-01 12:00", periods=n_days, freq="D", tz="UTC")
    y = rng.normal(size=n_days)
    preds = pd.DataFrame({
        "auction_id": [f"a{i}" for i in range(n_days)], "freq": "daily", "direction": "upwards",
        "gc": gc, "y": y, "p10_m": -1.2816 + bias, "p50_m": 0.0 + bias, "p90_m": 1.2816 + bias,
    })
    auctions = preds[["auction_id"]].assign(avail=gc + pd.Timedelta(hours=2))
    return preds, auctions


def test_quantile_columns():
    preds, _ = _make()
    assert quantile_columns(preds.assign(pred_m=0.0), "m") == {0.1: "p10_m", 0.5: "p50_m", 0.9: "p90_m"}


def test_recalibration_fixes_a_biased_quantile():
    preds, auctions = _make()
    before = observed_frequency(preds, "m").iloc[0]
    assert before[0.1] > 0.18                       # biased: about 22% below p10 instead of 10%

    out = recalibrate(preds, auctions, "m", window_months=3)
    corrected = out[out["n_recal"] > 0]
    after = observed_frequency(corrected, "m").iloc[0]
    assert abs(after[0.1] - 0.1) < 0.04 and abs(after[0.5] - 0.5) < 0.06 and abs(after[0.9] - 0.9) < 0.04
    assert calibration_error(corrected, "m").iloc[0] < calibration_error(preds, "m").iloc[0]


def test_first_month_is_not_corrected():
    preds, auctions = _make()
    out = recalibrate(preds, auctions, "m", window_months=3)
    jan = out["gc"] < pd.Timestamp("2022-02-01", tz="UTC")
    assert (out.loc[jan, "n_recal"] == 0).all()
    pd.testing.assert_series_equal(out.loc[jan, "p10_m"], preds.loc[jan, "p10_m"])


def test_no_crossing():
    preds, auctions = _make()
    out = recalibrate(preds, auctions, "m", window_months=1, min_obs=5)
    assert (out["p10_m"] <= out["p50_m"]).all() and (out["p50_m"] <= out["p90_m"]).all()


def test_month_does_not_use_its_own_or_future_results():
    preds, auctions = _make()
    out = recalibrate(preds, auctions, "m", window_months=3)

    t = pd.Timestamp("2022-06-01", tz="UTC")
    perturbed = preds.copy()
    perturbed.loc[perturbed["gc"] >= t, "y"] += 10.0          # change June and later
    out_p = recalibrate(perturbed, auctions, "m", window_months=3)

    june = (out["gc"] >= t) & (out["gc"] < pd.Timestamp("2022-07-01", tz="UTC"))
    pd.testing.assert_frame_equal(out.loc[june, ["p10_m", "p50_m", "p90_m"]],
                                  out_p.loc[june, ["p10_m", "p50_m", "p90_m"]])


def test_result_known_after_month_start_is_not_used():
    preds, auctions = _make()
    late = auctions.copy()
    last_may = preds["gc"] == pd.Timestamp("2022-05-31 12:00", tz="UTC")
    late.loc[last_may, "avail"] = pd.Timestamp("2022-06-01 01:00", tz="UTC")   # published in June
    out = recalibrate(preds, late, "m", window_months=3)
    june = (out["gc"] >= pd.Timestamp("2022-06-01", tz="UTC")) & (out["gc"] < pd.Timestamp("2022-07-01", tz="UTC"))
    ref = recalibrate(preds, auctions, "m", window_months=3)
    assert (out.loc[june, "n_recal"] == ref.loc[june, "n_recal"] - 1).all()
