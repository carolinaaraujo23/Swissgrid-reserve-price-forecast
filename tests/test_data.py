"""Checks of the mFRR auction table against the numbers in the project brief.

Run with: uv run pytest tests/test_data.py
"""

import numpy as np
import pandas as pd

N_AUCTIONS = 34_895
N_NO_BUY = 5_425
COUNTS = {
    ("daily", "downwards"): 17_040,
    ("daily", "upwards"): 17_034,
    ("weekly", "downwards"): 410,
    ("weekly", "upwards"): 411,
}

# Gate closure (Zurich time) by weekday of the delivery date, from the brief.
DAILY_GATE_CLOSURE = {
    0: "Fri 14:30",  # Monday
    1: "Fri 15:30",  # Tuesday
    2: "Mon 14:30",  # Wednesday
    3: "Tue 14:30",  # Thursday
    4: "Wed 14:30",  # Friday
    5: "Thu 14:30",  # Saturday
    6: "Thu 15:30",  # Sunday
}
WEEKLY_GATE_CLOSURE = "Tue 13:00"


# --- counts -----------------------------------------------------------------

def test_total_auction_count(mfrr_auctions):
    assert len(mfrr_auctions) == N_AUCTIONS


def test_no_anticipated_auctions(mfrr_offers, mfrr_auctions):
    assert "weekly_anticipated" not in set(mfrr_auctions["freq"])
    assert not mfrr_offers["is_anticipated"].any()


# --- duplicates ---------------------------------------------------------------


# --- time zones and gate closures --------------------------------------------


def test_daily_gate_closure_schedule(mfrr_auctions):
    daily = mfrr_auctions[mfrr_auctions["freq"] == "daily"]
    local = daily["gc"].dt.tz_convert("Europe/Zurich").dt.strftime("%a %H:%M")
    expected = daily["date"].dt.day_of_week.map(DAILY_GATE_CLOSURE)
    assert (local == expected).all()


def test_weekly_gate_closure_schedule(mfrr_auctions):
    weekly = mfrr_auctions[mfrr_auctions["freq"] == "weekly"]
    local = weekly["gc"].dt.tz_convert("Europe/Zurich").dt.strftime("%a %H:%M")
    assert (local == WEEKLY_GATE_CLOSURE).all()
    # delivery starts on Monday
    assert (weekly["date"].dt.day_of_week == 0).all()


def test_avail_is_gate_closure_plus_two_hours(mfrr_auctions):
    delta = mfrr_auctions["avail"] - mfrr_auctions["gc"]
    assert (delta == pd.Timedelta(hours=2)).all()


# --- target and no-buy auctions ----------------------------------------------


def test_target_is_log10_of_max_accepted_price(mfrr_offers, mfrr_auctions):
    expected = mfrr_offers[mfrr_offers["accepted"]].groupby("auction_id")[
        "power_price"].max()
    got = mfrr_auctions.set_index("auction_id")["marginal"].dropna()
    pd.testing.assert_series_equal(
        got.sort_index(), expected.sort_index(), check_names=False
    )
    bought = mfrr_auctions.dropna(subset=["y"])
    np.testing.assert_allclose(bought["y"], np.log10(bought["marginal"]))


# --- series key of the weekly auctions ------------------------------------------


# --- model table ---------------------------------------------------------------
