"""Factor baseline: the bidding rule used in practice by Carina Power.

    bid = last known price x f

Every month and for each freq x direction group, f is the factor that would have earned the most over
the previous `window_months` months (pay-as-bid: a bid is paid its own price when it is at or below
the marginal price, nothing otherwise). Only auctions whose result was known before the month starts
are used to choose f.
"""
import numpy as np
import pandas as pd

from src.models.bidding import paid

FACTORS = np.round(np.arange(0.50, 1.21, 0.01), 2)      # candidate factors: 0.50, 0.51, ..., 1.20


def best_factor(last_prices, prices):
    """The factor f of FACTORS with the highest revenue when bidding last_price x f."""
    revenues = [paid(f * last_prices, prices).sum() for f in FACTORS]
    return FACTORS[int(np.argmax(revenues))]


def factor_bids(features, start, end=None, window_months=3):
    """Bid of the factor baseline for every auction with gc in [start, end].

    features: one row per auction with auction_id, freq, direction, gc, avail, lag1 and y (log10 prices)
    Returns auction_id, freq, direction, gc, last_price, price (CHF/MW, NaN for no-buy), factor, bid.
    """
    df = features[["auction_id", "freq", "direction", "gc", "avail"]].copy()
    df["last_price"] = 10 ** features["lag1"]
    df["price"] = 10 ** features["y"]
    df["month"] = df["gc"].dt.tz_localize(None).dt.to_period("M")

    end = pd.Timestamp(end) if end else df["gc"].max().tz_localize(None)
    months = pd.period_range(pd.Timestamp(start), end, freq="M")

    results = []
    for (freq, direction), group in df.groupby(["freq", "direction"]):
        for month in months:
            month_start = month.start_time.tz_localize("UTC")
            window_start = month_start - pd.DateOffset(months=window_months)

            # past auctions: result known before the month starts, inside the window
            past = group[(group["avail"] < month_start) & (group["gc"] >= window_start)]
            f = best_factor(past["last_price"], past["price"])

            now = group[group["month"] == month].copy()
            now["factor"] = f
            now["bid"] = f * now["last_price"]
            results.append(now)

    out = pd.concat(results, ignore_index=True).drop(columns=["avail", "month"])
    return out.sort_values("gc", ignore_index=True)


def add_factor_bid(preds, features, start, end=None, window_months=12):
    """`preds` with a column factor_bid: log10 of the factor rule's bid for each auction (NaN when there is no
    last known price), so that the factor rule can be used like a model column, e.g. in bidding.two_step."""
    bids = factor_bids(features, start, end, window_months)
    out = preds.merge(bids[["auction_id", "bid"]], on="auction_id", how="left")
    out["factor_bid"] = np.log10(out["bid"])
    return out.drop(columns="bid")


def bidding_report(bids):
    """Per freq x direction: share of the perfect revenue, share of rejected bids, mean factor."""
    priced = bids[bids["price"].notna()]
    rows = {}
    for (freq, direction), g in priced.groupby(["freq", "direction"]):
        rows[(freq, direction)] = {
            "revenue_share": paid(g["bid"], g["price"]).sum() / g["price"].sum(),
            "rejected": (g["bid"] > g["price"]).mean(),
            "mean_factor": g["factor"].mean(),
        }
    return pd.DataFrame(rows).T
