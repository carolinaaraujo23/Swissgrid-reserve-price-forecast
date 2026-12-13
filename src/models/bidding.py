"""Revenue of a bidder who offers a predicted quantile in every auction (pay-as-bid).

A bid is accepted when it is at or below the marginal price, and is then paid its own price.
A rejected bid, or an auction without purchase (no-buy), pays nothing.
All prices in the walk-forward outputs are log10 prices.
"""
import numpy as np
import pandas as pd


def paid(bid, price):
    """Revenue of each auction, bid and price in CHF/MW: the bid when bid <= price, 0 otherwise
    (also 0 when the price is NaN, i.e. no purchase)."""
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


def revenue_curve(p, model, quantiles, by=("freq",)):
    """Revenue share for each bid quantile (columns), per group (rows).
    model: "lgbm" or "ridge" (end of the column names, e.g. p20_lgbm)."""
    table = {}
    for key, g in p.groupby(list(by)):
        key = key if isinstance(key, tuple) else (key,)
        table[" ".join(key)] = {q: revenue_share(g, f"p{round(100 * q)}_{model}") for q in quantiles}
    return pd.DataFrame(table).T


def bootstrap_difference(df, n_draws=1000, seed=0):
    """Difference of revenue share between two strategies A and B on the same auctions, with its 95%
    interval. Whole months are drawn at random (with replacement), because auctions close in time look
    alike: drawing them one by one would give an interval that is too narrow.

    df: one row per priced auction, columns month, paid_a, paid_b, perfect (CHF/MW)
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
