"""Auction table: one row per Swissgrid reserve auction, built from the raw offers in data/raw/offers."""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
RAW_OFFERS = ROOT / "data" / "raw" / "offers"
AUCTIONS_PATH = ROOT / "data" / "processed" / "auctions_mFRR.parquet"


def build_auctions(offers_path: str | Path = RAW_OFFERS, product: str = "mFRR", delay_hours: float = 2) -> pd.DataFrame:
    """One row per auction of `product` (anticipated auctions removed), sorted by gate closure (gc).

    marginal: price of the most expensive accepted bid (NaN when nothing was bought), y = log10(marginal),
    avail = gc + delay_hours (when the result is published), series = freq|direction|block.
    """
    table = pq.read_table(offers_path, filters=[
                          ("auction_type", "==", product)])
    offers = table.to_pandas()
    offers = offers[~offers["is_anticipated"]].drop(columns=["is_anticipated"])
    accepted_offers = offers[offers["accepted"]]
    auctions = offers.groupby('auction_id').agg(
        date=('date', 'first'), direction=('direction', 'first'),
        freq=('auction_frequency', 'first'), block=('time_block', 'first'),
        gc=('gate_closure_time_utc', 'first'), n_bids=('power_price', 'size'),
        offered=('offered_volume', 'sum'), awarded=('awarded_volume', 'sum'),
        holiday_share=('holiday_share', 'first'), day_of_week=('day_of_week', 'first'),
        day_type=('day_type', 'first'))

    # nb of accepted bids=> 0 for no-buy auctions
    auctions['n_accepted'] = accepted_offers.groupby('auction_id').size().reindex(
        auctions.index, fill_value=0)
    # offered / awarded volume, Nan when nothing was bought
    auctions['supply_ratio'] = auctions.offered / \
        auctions.awarded.where(auctions.awarded > 0)
    auctions['marginal'] = accepted_offers.groupby(
        # regroups bids accepted per auction
        "auction_id")["power_price"].max()
    auctions['y'] = np.log10(auctions.marginal)
    auctions['avail'] = auctions.gc + pd.Timedelta(hours=delay_hours)
    auctions['series'] = auctions.freq + '|' + \
        auctions.direction + '|' + \
        auctions.block.where(auctions.freq != 'weekly', 'week')    # block of a weekly auction: 'week'

    return auctions.reset_index().sort_values('gc').reset_index(drop=True)  # sort on gc


def prepare_auctions(auctions: pd.DataFrame, frequencies=("daily", "weekly")) -> pd.DataFrame:
    """Keep the auctions of `frequencies` ("daily", "weekly" or both) and drop the 2019 correction auction (KORR)."""
    if isinstance(frequencies, str):
        frequencies = [frequencies]
    keep = auctions["freq"].isin(frequencies) & ~auctions["auction_id"].str.contains("KORR")
    return auctions.loc[keep].reset_index(drop=True)


def save_auctions(
    auctions: pd.DataFrame,
    out_path: str | Path = AUCTIONS_PATH,
) -> None:
    """Save the auction table as parquet (data/processed/auctions_mFRR.parquet by default)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    auctions.to_parquet(out, index=False)


if __name__ == "__main__":
    a = build_auctions()
    save_auctions(a)
