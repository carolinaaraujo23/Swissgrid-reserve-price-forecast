"""Analysis of the forecast errors, auction by auction (notebooks/model_comparison.ipynb).

The Evaluator (src/evaluation/evaluation.py) gives one score per freq x direction. These functions keep one row
per auction, to compare two models on the same auctions and to say whether the difference is significant:

    errors = per_auction_errors({"lgbm": c1, "ridge": c2}, auctions)   # contract predictions of each model
    compare_models(errors, "lgbm", "ridge", metric="pinball_q10")       # A - B, 95% interval, winner
    worst_n(errors, "lgbm")                                             # largest errors, with the other models

Significance: the errors of auctions close in time move together (same day, same regime), so the auctions are not
independent. block_bootstrap_ci resamples whole blocks (delivery days for the daily auctions, months for the
weekly ones) instead of single auctions, which gives honest, wider intervals.
"""
import numpy as np
import pandas as pd

from src.evaluation.evaluation import Evaluator


def per_auction_errors(preds_by_model, auctions, start_test="2025-01-01", end_test=None):
    """One row per auction × model, on the auctions scored by the Evaluator: the columns of the auction table,
    log10_pred (and log10_p10 / log10_p90), err = log10_pred − y, abs_err, pinball_q10/q50/q90 and in_80 (actual
    price inside [p10, p90]; NaN without quantiles), month and week. The group means give the Evaluator scores.

    preds_by_model: {model name: predictions in the contract format (results/PREDICTION_CONTRACT.md)}."""
    ev = Evaluator(actuals=auctions, start_test=start_test, end_test=end_test)
    frames = []
    for name, preds in preds_by_model.items():
        p = preds.copy()
        p["model"] = name
        frames.append(ev._merge(p))
    m = pd.concat(frames, ignore_index=True)

    m["err"] = m["log10_pred"] - m["y"]
    m["abs_err"] = m["err"].abs()
    if "log10_p10" in m:
        for q, col in [(0.1, "log10_p10"), (0.5, "log10_pred"), (0.9, "log10_p90")]:
            u = m["y"] - m[col]
            m[f"pinball_q{round(q*100)}"] = np.maximum(q * u, (q - 1) * u)
        m["in_80"] = (m["y"] >= m["log10_p10"]) & (m["y"] <= m["log10_p90"])
        # models without p10 / p90 (baseline): NaN, not False, so they do not count in coverage
        m["in_80"] = m["in_80"].astype(float).where(m["log10_p10"].notna())
    m["month"] = m["gc"].dt.tz_convert(None).dt.to_period("M")
    m["week"] = m["gc"].dt.tz_convert(None).dt.to_period("W")
    return m


def paired_diff(errors, model_a, model_b, metric="abs_err"):
    """One row per auction with diff = metric(model_a) − metric(model_b) on that auction (negative: A better)."""
    keys = ["auction_id", "freq", "direction", "series", "date", "gc", "month", "week"]
    wide = errors.pivot_table(
        index=keys, columns="model", values=metric).reset_index()
    # one row per auction, one column per model; keep the auctions scored for both models
    wide = wide.dropna(subset=[model_a, model_b])
    wide["diff"] = wide[model_a] - wide[model_b]
    return wide


def block_bootstrap_ci(diff, value="diff", block_col="date", group_cols=("freq", "direction"),
                       n_boot=2000, alpha=0.05, seed=0):
    """Mean of `value` per group, with its 1 − alpha interval: whole blocks (e.g. delivery days) are drawn at
    random with replacement n_boot times, so that auctions whose errors move together stay together."""
    rng = np.random.default_rng(seed)
    rows = []
    # one interval per group (by default per freq × direction)
    for key, g in diff.groupby(list(group_cols)):
        # one row per block (e.g. one delivery day with its 6 time blocks): sum of `value` and number of auctions
        blocks = g.groupby(block_col)[value].agg(["sum", "count"])
        sums, counts = blocks["sum"].to_numpy(), blocks["count"].to_numpy()
        B = len(blocks)
        # n_boot resamples, each of B blocks drawn with replacement
        idx = rng.integers(0, B, size=(n_boot, B))
        # mean of each resample, over its auctions: blocks with more auctions weigh more, as in the real mean
        boot = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
        lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
        rows.append({**dict(zip(group_cols, key)),
                     "mean": g[value].mean(), "ci_low": lo, "ci_high": hi,
                     "n": len(g), "n_blocks": B,
                     "significant": (hi < 0) or (lo > 0)})
    return pd.DataFrame(rows)


def worst_n(errors, model, n=20, by_group=True):
    """The n largest absolute errors of `model` (per freq × direction by default, otherwise the worst would all be
    daily auctions), with the error of every model on the same auctions (err_<model>)."""
    e = errors[errors["model"] == model]
    if by_group:
        # sort then keep the n first of each group (groupby.apply would drop freq and direction)
        top = e.sort_values("abs_err", ascending=False).groupby(["freq", "direction"]).head(n)
    else:
        top = e.nlargest(n, "abs_err")
    others = errors.pivot(index="auction_id", columns="model",
                          values="err").add_prefix("err_")
    return top.merge(others, on="auction_id", how="left")


def compare_models(errors, model_a, model_b, metric="abs_err"):
    """Paired difference A − B of `metric` per freq × direction, with its block-bootstrap 95% interval (blocks:
    delivery days in daily, months in weekly), also relative to the score of B (mean_rel, ci_low_rel, ci_high_rel),
    and the winner: model_a or model_b if the interval excludes 0, "tie" otherwise (lower metric is better)."""
    d = paired_diff(errors, model_a, model_b, metric=metric)
    ci = pd.concat([block_bootstrap_ci(d[d["freq"] == "daily"], block_col="date"),
                    block_bootstrap_ci(d[d["freq"] == "weekly"], block_col="month")], ignore_index=True)
    ref = d.groupby(["freq", "direction"])[model_b].mean().rename("ref").reset_index()
    ci = ci.merge(ref, on=["freq", "direction"])
    for c in ["mean", "ci_low", "ci_high"]:
        ci[c + "_rel"] = ci[c] / ci["ref"]
    ci["winner"] = np.select([ci["ci_high"] < 0, ci["ci_low"] > 0], [model_a, model_b], default="tie")
    return ci