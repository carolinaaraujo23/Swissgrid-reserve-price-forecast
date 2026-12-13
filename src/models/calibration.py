"""Rolling-window recalibration of predicted quantiles (conformalized quantiles).

Why: the quantiles of both models drift away from their nominal level when the market changes regime
(Ridge: constant offsets estimated on the whole history since 2019; LightGBM weekly: few training
auctions and a lag behind price trends). We correct each quantile with the model's own recent
out-of-sample errors, the same idea as a bidding factor calibrated on a rolling window.

How, for each test month M, each freq x direction group and each quantile tau:
    past  = auctions of the group whose result was known before M starts (avail < start of M)
            and whose gate closure is in the `window_months` months before M
    shift = tau-quantile of (y - q_tau) over `past`
    q_tau(M) <- q_tau(M) + shift
so that, on the window, exactly a share tau of the prices falls below the corrected quantile.
Only past out-of-sample predictions are used: no information from month M or later.
"""
import numpy as np
import pandas as pd


def quantile_columns(preds, model):
    """{tau: column} for the quantile columns of a walk-forward output, e.g. {0.1: "p10_lgbm", ...}."""
    cols = {}
    for c in preds.columns:
        name = c.removesuffix(f"_{model}")
        if name != c and name.startswith("p") and name[1:].isdigit():
            cols[int(name[1:]) / 100] = c
    return dict(sorted(cols.items()))


def recalibrate(preds, auctions, model, window_months=6, min_obs=20, group_cols=("freq", "direction")):
    """Quantiles of `preds` corrected with the errors of the previous `window_months` months.

    preds:    walk-forward output (walk_forward_lgbm / walk_forward_ridge), columns p<k>_<model>
    auctions: auction table, for the time `avail` from which each result is known
    model:    "lgbm" or "ridge" (suffix of the quantile columns)
    min_obs:  below this number of past priced auctions in the window, the month is left unchanged
    Returns a copy of `preds` with corrected quantile columns (sorted, no crossing) and `n_recal`, the
    number of past auctions used for each row (0: not corrected). The point forecast pred_<model> is
    not changed.
    """
    cols = quantile_columns(preds, model)
    p = preds.join(auctions.set_index("auction_id")["avail"], on="auction_id")
    month = p["gc"].dt.tz_localize(None).dt.to_period("M")

    out = preds.copy()
    out["n_recal"] = 0
    for _, g in p.groupby(list(group_cols)):
        priced = g[g["y"].notna()]
        for m in month[g.index].unique():
            start = m.start_time.tz_localize("UTC")
            past = priced[(priced["avail"] < start)
                          & (priced["gc"] >= start - pd.DateOffset(months=window_months))]
            if len(past) < min_obs:
                continue
            rows = g.index[month[g.index] == m]
            for tau, col in cols.items():
                shift = np.quantile(past["y"] - past[col], tau)
                out.loc[rows, col] = g.loc[rows, col] + shift
            out.loc[rows, "n_recal"] = len(past)

    # shifts differ by quantile, so neighbouring quantiles may cross: sort them as the models do
    q = list(cols.values())
    out[q] = np.sort(out[q].to_numpy(), axis=1)
    return out


def observed_frequency(preds, model, group_cols=("freq", "direction")):
    """Share of priced auctions with a price below each quantile (= rejection rate when bidding it)."""
    p = preds[preds["y"].notna()]
    return pd.DataFrame({
        tau: (p["y"] < p[col]).groupby([p[c] for c in group_cols]).mean()
        for tau, col in quantile_columns(preds, model).items()
    })


def calibration_error(preds, model, group_cols=("freq", "direction")):
    """Mean absolute gap |observed share - tau| over the quantiles, per group (0 = perfectly calibrated)."""
    obs = observed_frequency(preds, model, group_cols)
    return (obs - obs.columns.to_numpy()).abs().mean(axis=1)
