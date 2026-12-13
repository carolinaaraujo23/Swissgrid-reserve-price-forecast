"""Revenue of a bidder who bids a forecast quantile (notebooks/quantile_bidding.ipynb, carina_comparison.ipynb).

Auction rule (pay-as-bid): a bid b (CHF/MW) is accepted if b <= marginal price P, and is then paid b; otherwise it
earns nothing. Auctions without purchase pay nothing. Our bid is assumed not to change the marginal price (we are
a small bidder), so the revenue can be computed from the historical prices.

Scores, always relative to the perfect revenue (bidding exactly the marginal price):
- one bid in every auction: revenue_share, rejected_share, revenue_curve (one value per bid quantile);
- the two-step strategy of a bidder with 2 MW per direction (weekly auction first, else daily auctions):
  two_step, weekly_curve, strategy_weeks, revenue_totals, share_by_direction;
- uncertainty: bootstrap_difference / compare_strategies / bootstrap_interval draw whole months at random,
  because auctions close in time look alike.

Predictions are walk-forward outputs in log10 (columns p<q>_<model>, pred_baseline, y); revenues are in CHF.
"""
import numpy as np
import pandas as pd


def paid(bid, price):
    """Revenue of each auction, bid and price in CHF/MW: the bid when bid <= price, 0 otherwise
    (also 0 when the price is NaN, aka no purchase)"""
    bid, price = np.asarray(bid, dtype=float), np.asarray(price, dtype=float)
    return np.where(bid <= price, bid, 0.0)


def revenue_share(p, col):
    """Share of the perfect revenue when bidding the column `col` (log10 price) in every auction.
    Perfect revenue = bidding exactly the marginal price."""
    p = p[p["y"].notna()]
    return paid(10 ** p[col], 10 ** p["y"]).sum() / (10 ** p["y"]).sum()


def rejected_share(p, col):
    """Share of the priced auctions where the bid in `col` is above the marginal price."""
    p = p[p["y"].notna()]
    return (p[col] > p["y"]).mean()


def revenue_curve(p, model, quantiles):
    """Revenue share for each bid quantile (columns), per frequency: daily / weekly (rows).
    model: "lgbm" or "ridge" (end of the column names, e.g. p20_lgbm)."""
    table = {}
    for freq, g in p.groupby("freq"):
        table[freq] = {q: revenue_share(g, f"p{round(100 * q)}_{model}") for q in quantiles}
    return pd.DataFrame(table).T


def two_step(preds, auctions, weekly_col, daily_col):
    """Weekly-then-daily strategy of a bidder with 2 MW per direction.

    Every week: 1 MW is offered in every daily auction (bid `daily_col`), and 1 MW is first offered in the weekly
    auction (bid `weekly_col`). If the weekly bid is rejected (or nothing is bought), this second MW is offered in
    the daily auctions of the same week instead, which is possible since their gate closures come after the
    weekly one. Our bid is assumed not to change the marginal price, so 2 MW in a daily auction earn twice 1 MW.

    preds:    walk-forward output (log10 prices), with weekly and daily auctions
    auctions: auction table, for the delivery date and the gate closure of each auction
    Returns one row per direction and delivery week, revenues in CHF for the week:
    - daily: 1 MW in every daily auction; weekly: the weekly MW if accepted (else 0); weekly_won;
    - second: the weekly MW, sold in the weekly auction if won, else in the daily auctions;
    - total = daily + second, and perfect_daily, perfect_weekly, perfect_second (the better of the two),
      perfect_total for the bidder who knows every price;
    - month (of the delivery week), for the bootstrap.
    Only complete weeks are kept: one weekly auction, 42 daily auctions, the weekly gate closure first.
    """
    p = preds.merge(auctions[["auction_id", "date"]], on="auction_id")
    p["week"] = p["date"] - pd.to_timedelta(p["date"].dt.day_of_week, unit="D")      # Monday of delivery
    bid = np.where(p["freq"] == "weekly", p[weekly_col], p[daily_col])
    p["revenue"] = paid(10 ** bid, 10 ** p["y"])
    p["perfect"] = (10 ** p["y"]).fillna(0.0)                                           # no-buy: nothing to earn

    keys = ["direction", "week"]
    weekly = p[p["freq"] == "weekly"].groupby(keys).agg(
        weekly=("revenue", "sum"), perfect_weekly=("perfect", "sum"), n_weekly=("gc", "size"), gc_weekly=("gc", "max"))
    daily = p[p["freq"] == "daily"].groupby(keys).agg(
        daily=("revenue", "sum"), perfect_daily=("perfect", "sum"), n_daily=("gc", "size"), gc_daily=("gc", "min"))
    week = weekly.join(daily, how="inner")
    week = week[(week["n_weekly"] == 1) & (week["n_daily"] == 42) & (week["gc_weekly"] < week["gc_daily"])]

    week["weekly_won"] = week["weekly"] > 0
    week["second"] = week["weekly"].where(week["weekly_won"], week["daily"])
    week["total"] = week["daily"] + week["second"]
    week["perfect_second"] = week[["perfect_weekly", "perfect_daily"]].max(axis=1)
    week["perfect_total"] = week["perfect_daily"] + week["perfect_second"]
    week = week.drop(columns=["n_weekly", "n_daily", "gc_weekly", "gc_daily"]).reset_index()
    week["month"] = week["week"].dt.strftime("%Y-%m")
    return week


def quantile_column(q, model):
    """Column of the quantile q in a walk-forward output, e.g. quantile_column(0.15, "lgbm") = "p15_lgbm"."""
    return f"p{round(100 * q)}_{model}"


def weekly_curve(preds, auctions, model, daily_q, quantiles):
    """Two-step strategy, for each weekly bid quantile (daily bids at daily_q): share of the perfect revenue of the
    second MW (weekly auction first, else daily auctions) and share of the weeks where the weekly bid won.
    Returns two Series indexed by the quantile."""
    share, won = {}, {}
    for q in quantiles:
        w = two_step(preds, auctions, quantile_column(q, model), quantile_column(daily_q, model))
        share[q] = w["second"].sum() / w["perfect_second"].sum()
        won[q] = w["weekly_won"].mean()
    return pd.Series(share), pd.Series(won)


def bid_columns(model, best):
    """Columns bid in the weekly and in the daily auctions: the quantiles chosen for the model
    (best[model] = {"weekly": q, "daily": q}), or the last known price for model="baseline"."""
    if model == "baseline":
        return "pred_baseline", "pred_baseline"
    return quantile_column(best[model]["weekly"], model), quantile_column(best[model]["daily"], model)


def strategy_weeks(auctions, p_lgbm, p_ridge, best):
    """Weeks of the two-step strategy (two_step) for each way of bidding: LightGBM and Ridge at their chosen
    quantiles, and the last known price."""
    return {"LightGBM": two_step(p_lgbm, auctions, *bid_columns("lgbm", best)),
            "Ridge": two_step(p_ridge, auctions, *bid_columns("ridge", best)),
            "last known price": two_step(p_lgbm, auctions, *bid_columns("baseline", best))}


def revenue_totals(weeks):
    """Total revenue in CHF per direction of the two-step strategy (2 MW per direction), one column per way of
    bidding in `weeks` (output of strategy_weeks), plus the perfect revenue."""
    totals = pd.DataFrame({name: w.groupby("direction")["total"].sum() for name, w in weeks.items()})
    first = next(iter(weeks.values()))
    totals.insert(0, "perfect", first.groupby("direction")["perfect_total"].sum())
    return totals


def share_by_direction(weeks):
    """Share of the perfect revenue and share of the weeks where the weekly bid won, per way of bidding and
    direction (two-step strategy)."""
    rows = {}
    for name, w in weeks.items():
        g = w.groupby("direction")
        share = g["total"].sum() / g["perfect_total"].sum()
        won = g["weekly_won"].mean()
        for direction in share.index:
            rows[(name, direction)] = {"share of the perfect revenue": share[direction],
                                       "weeks won in the weekly auction": won[direction]}
    return pd.DataFrame(rows).T


def compare_strategies(weeks_a, weeks_b, n_draws=1000, seed=0):
    """Difference of revenue share A - B of the two-step strategy on the same weeks, per direction, with its 95%
    interval (bootstrap_difference). weeks_a, weeks_b: outputs of two_step for the two ways of bidding."""
    keys = ["direction", "week"]
    both = weeks_a[keys + ["month", "total", "perfect_total"]].merge(
        weeks_b[keys + ["total"]], on=keys, suffixes=("_a", "_b"))
    rows = {}
    for direction, g in both.groupby("direction"):
        df = pd.DataFrame({"month": g["month"], "paid_a": g["total_a"], "paid_b": g["total_b"],
                           "perfect": g["perfect_total"]})
        difference, low, high = bootstrap_difference(df, n_draws, seed)
        rows[direction] = {"difference": difference, "low": low, "high": high,
                           "significant": "yes" if low > 0 or high < 0 else "no"}
    return pd.DataFrame(rows).T


def bootstrap_difference(df, n_draws=1000, seed=0):
    """Difference of revenue share between two strategies A and B on the same auctions, with its 95%
    interval. Whole months are drawn at random (with replacement), because auctions close in time look
    alike: drawing them one by one would give an interval that is too narrow.

    df: one row per priced auction (or per week, from compare_strategies), columns month, paid_a, paid_b,
        perfect (CHF)
    Returns (difference, low, high), as shares of the perfect revenue (A better if > 0)."""
    by_month = df.groupby("month")[["paid_a", "paid_b", "perfect"]].sum()
    total = by_month.sum()
    difference = (total["paid_a"] - total["paid_b"]) / total["perfect"]

    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_draws):
        s = by_month.loc[rng.choice(by_month.index, size=len(by_month), replace=True)].sum()
        draws.append((s["paid_a"] - s["paid_b"]) / s["perfect"])
    low, high = np.percentile(draws, [2.5, 97.5])
    return difference, low, high


def bootstrap_interval(p, col, n_draws=1000, seed=0):
    """95% interval of the revenue share when bidding the column `col` (log10 price), drawing whole
    months at random: the difference with a strategy that earns nothing."""
    p = p[p["y"].notna()]
    df = pd.DataFrame({
        "month": p["gc"].dt.strftime("%Y-%m"),
        "paid_a": paid(10 ** p[col], 10 ** p["y"]),
        "paid_b": 0.0,
        "perfect": 10 ** p["y"],
    })
    _, low, high = bootstrap_difference(df, n_draws, seed)
    return np.array([low, high])