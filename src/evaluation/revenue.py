"""Score a bidder on the weekly mFRR auctions: 1 MW, one bid per auction.

    bid <  marginal price  -> wins and is paid its own bid
    bid >= marginal price  -> earns 0

Usage:
    weekly = select_weekly(build_auctions())
    scored = score(weekly, bid)        # bid: one price per row of weekly
    summarise(scored)                  # one row per year and direction
"""

import pandas as pd


def select_weekly(auctions: pd.DataFrame) -> pd.DataFrame:
    """Weekly auctions, one per week and direction, with their ISO year."""
    weekly = auctions[(auctions["freq"] == "weekly")
                      & ~auctions["auction_id"].str.contains("KORR")]   # 2019 correction auction
    weekly = weekly.sort_values(["gc", "direction"]).reset_index(drop=True)
    # same year as Swissgrid's auction_id: the week of 30 Dec 2024 is week 1 of 2025
    weekly["year"] = weekly["date"].dt.isocalendar().year.astype(int)
    return weekly


def score(weekly: pd.DataFrame, bid: pd.Series) -> pd.DataFrame:
    """Won or lost, and revenue, for each auction."""
    if bid.index.duplicated().any():
        raise ValueError("one bid per auction")
    scored = weekly[["auction_id", "year", "direction", "marginal"]].assign(bid=bid)
    if scored["bid"].isna().any():
        raise ValueError("every auction needs a bid")   # never count a missing bid as a loss
    scored["won"] = scored["bid"] < scored["marginal"]
    scored["revenue"] = scored["bid"].where(scored["won"], 0.0)
    return scored


def summarise(scored: pd.DataFrame) -> pd.DataFrame:
    """Per year and direction: wins, revenue and % of the best possible revenue.

    Best possible = the sum of the marginal prices (bidding just below every week).
    """
    table = scored.groupby(["year", "direction"]).agg(
        auctions=("auction_id", "size"), wins=("won", "sum"), win_rate=("won", "mean"),
        revenue=("revenue", "sum"), best_possible=("marginal", "sum")).reset_index()
    table["pct_of_best"] = 100 * table["revenue"] / table["best_possible"]
    return table
