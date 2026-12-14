"""Tests of src/models/rl_bidder.py on made-up weekly prices."""
import numpy as np
import pandas as pd
import pytest

from src.models.rl_bidder import EDGES_3, EDGES_5, rl_bid, update_scores
from tests.test_bidders import make_weekly


def factors_played(weekly, bids):
    return (bids / weekly.loc[bids.index, "last_price"]).round(2)


@pytest.mark.parametrize("feedback", ["outcome", "published"])
def test_rl_learns_the_best_factor(feedback):
    # the price always falls 10 %: 0.90 always wins and earns most, 0.95 never wins
    weekly = make_weekly(1e9 * 0.9 ** np.arange(70))
    bids = rl_bid(weekly, 2024, feedback, factors=[0.5, 0.90, 0.95])
    assert len(bids) > 0 and factors_played(weekly, bids).eq(0.90).all()


def test_reward_at_the_marginal_price_wins():
    q, count = np.zeros((1, 3)), np.zeros((1, 3))
    update_scores(q, count, np.array([0.8, 0.9, 1.0]), "published", 0, 0, ratio=0.9)   # price = 0.9 x last
    assert q[0].tolist() == [0.8, 0.9, 0.0]


@pytest.mark.parametrize("feedback", ["outcome", "published"])
def test_5_boxes_learn_a_different_factor_for_each_move(feedback):
    # the price repeats 5 moves in a cycle, so last week's move tells this week's:
    # after -30 % comes +30 %, after +30 % comes -7 %, ...: the best factor is just below the next move
    weekly = make_weekly(1e9 * np.cumprod(np.resize([0.70, 1.30, 0.93, 1.07, 1.00], 80)))
    factors = [0.69, 0.92, 0.99, 1.06, 1.29]
    played = weekly.loc[rl_bid(weekly, 2024, feedback, EDGES_5, factors=factors).index]
    best = (played["marginal"] / played["last_price"] - 0.01).round(2)
    assert factors_played(weekly, rl_bid(weekly, 2024, feedback, EDGES_5, factors=factors)).eq(best).all()
    assert not factors_played(weekly, rl_bid(weekly, 2024, feedback, EDGES_3, factors=factors)).eq(best).all()


def test_rl_waits_until_a_result_is_published():
    """With every result published one week late, the agent reacts to a jump one week later."""
    prices = np.r_[1e6 * 0.9 ** np.arange(53), 1e6 * 0.9 ** 52 * 3.0 ** np.arange(1, 8)]
    ontime = make_weekly(prices)
    late = ontime.assign(avail=ontime["gc"].shift(-1, fill_value=ontime["gc"].max() + pd.Timedelta(weeks=1))
                         + pd.Timedelta(seconds=1))

    def first_high(weekly):   # first week where it bids above the last price
        bids = rl_bid(weekly, 2024, "published", factors=[0.85, 2.5])
        return int(np.argmax(factors_played(weekly, bids).to_numpy() > 1))

    assert first_high(late) == first_high(ontime) + 1


def test_full_info_does_not_depend_on_the_seed():
    """It updates every factor every week, so its random tries while practising change nothing."""
    weekly = make_weekly(1e9 * np.cumprod(np.resize([0.70, 1.30, 0.93, 1.07, 1.00], 80)))
    pd.testing.assert_series_equal(rl_bid(weekly, 2024, "published", seed=0),
                                   rl_bid(weekly, 2024, "published", seed=1))


@pytest.mark.parametrize("feedback", ["outcome", "published"])
def test_rl_learns_from_a_given_situation(feedback):
    """A hint column (e.g. from a forecast) as the situation: hint 1 = the price will fall to 0.75 x, hint 0 =
    it stays the same. The agent must learn to bid lower after hint 1."""
    hint = np.random.default_rng(0).integers(0, 2, 80)
    weekly = make_weekly(1e6 * np.cumprod(np.where(hint == 1, 0.75, 1.0))).assign(hint=hint)
    bids = rl_bid(weekly, 2024, feedback, factors=[0.74, 0.99], situation="hint")
    expected = np.where(weekly.loc[bids.index, "hint"] == 1, 0.74, 0.99)
    assert np.allclose(factors_played(weekly, bids), expected)

