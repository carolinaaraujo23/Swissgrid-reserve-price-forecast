import numpy as np
import pandas as pd

from src.evaluation.evaluation import Evaluator


def per_auction_errors(preds_by_model, auctions, start_test="2025-01-01", end_test=None):
    """"1 line per auction × model :
            auction_id, model, series, freq, direction,
            block, gc, y, pred, p10, p90, err, abs_err,
            pinball_q10/50/90, in_80 vs evaluator
            evaluator only has
            """
    ev = Evaluator(actuals=auctions, start_test=start_test, end_test=end_test)
    frames = []
    for name, preds in preds_by_model.items():
        p = preds.copy()
        p["model"] = name
        frames.append(ev._merge(p))
    m = pd.concat(frames, ignore_index=True)
    # m a df for each auction for each model with columnsauction_id, model, y, log10_pred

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
    """-> d_i per auction with d_i =  = metric(model_A) − metric(model_B)"""
    keys = ["auction_id", "freq", "direction", "series", "date", "gc", "month", "week"]
    wide = errors.pivot_table(
        index=keys, columns="model", values=metric).reset_index()
    # wide is a df wit models as columns and line is one auction defined by keys
    # keep non-nan for two compared models
    wide = wide.dropna(subset=[model_a, model_b])
    wide["diff"] = wide[model_a] - wide[model_b]
    return wide


def block_bootstrap_ci(diff, value="diff", block_col="date", group_cols=("freq", "direction"),
                       n_boot=2000, alpha=0.05, seed=0):
    """ gives an inverval of confidence 1-alpha for error on each auction model A vs model B
    we create a random experiment with as many repetitions as auctions in a block, compute the mean diff
    start again for n_boots. take q2.5 and q97.5 to create CI 95

    """
    rng = np.random.default_rng(seed)
    rows = []
    # group_cols : group in which we compute a separate CI95
    for key, g in diff.groupby(list(group_cols)):
        # block_cols : what type of objects do we draw, here ex for daily downwwards we draw the whole day (with alle the time blocs)
        blocks = g.groupby(block_col)[value].agg(["sum", "count"])
        # sums = sum of diff that day, counts = nb of auctions that day
        sums, counts = blocks["sum"].to_numpy(), blocks["count"].to_numpy()
        B = len(blocks)
        # B blocs sampled with replacement, n_boot times
        idx = rng.integers(0, B, size=(n_boot, B))
        # mean (sum of sum days drawn) / (sum of counts days drawn)
        boot = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
        lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
        rows.append({**dict(zip(group_cols, key)),
                     "mean": g[value].mean(), "ci_low": lo, "ci_high": hi,
                     "n": len(g), "n_blocks": B,
                     "significant": (hi < 0) or (lo > 0)})
    return pd.DataFrame(rows)


# by group true otherwise the worst are always in daily
def worst_n(errors, model, n=20, by_group=True):
    """obtain N worst bids of a model. btw the q50 oof the model and the real price"""
    e = errors[errors["model"] == model]
    if by_group:
        # sort then keep the n first of each group (groupby.apply would drop freq and direction)
        top = e.sort_values("abs_err", ascending=False).groupby(["freq", "direction"]).head(n)
    else:
        top = e.nlargest(n, "abs_err")
    others = errors.pivot(index="auction_id", columns="model",
                          values="err").add_prefix("err_")
    return top.merge(others, on="auction_id", how="left")


def error_by(errors, keys=("month",)):
    """MAE / RMSE / bias / pinball / coverage by model x freq x direction x keys,
    e.g. keys=["month"], ["block"] or ["regime"]"""
    g = errors.groupby(["model", "freq", "direction", *keys], observed=True)
    out = g.agg(n=("err", "size"), mae=("abs_err", "mean"), bias=(
        "err", "mean"), rmse=("err", lambda s: np.sqrt(np.mean(s ** 2))))
    for c in ["pinball_q10", "pinball_q50", "pinball_q90", "in_80"]:
        if c in errors:
            out[c if c != "in_80" else "coverage_80"] = g[c].mean()
    return out.reset_index()
