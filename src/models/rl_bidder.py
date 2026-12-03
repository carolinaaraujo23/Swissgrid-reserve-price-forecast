"""First reinforcement-learning bidder for the weekly mFRR auctions (1 MW).

Each week the agent
    sees     how the last price moved (fell / stable / rose)
    chooses  a factor: bid = factor x last known price
    earns    the factor if it wins, else 0 (revenue / last price, so every year weighs the same)
and keeps Q[state, factor] = average reward so far.

Its bid changes neither the price nor the next state: a contextual bandit, the
simplest form of RL.
    feedback="outcome"    learns only from its own win or loss
    feedback="published"  the published marginal price also tells what every other
                          factor would have earned

It practises on the learning years (replayed `passes` times, with some random
bids), then plays every later auction with its best factor, learning from each
result once it is published. Defaults were chosen on 2021-2024.
"""

import numpy as np
import pandas as pd

from src.models.bidders import LAST_LEARN_YEAR

FACTORS = np.round(np.arange(0.50, 1.0501, 0.05), 2)
MOVE_EDGES = (-0.05, 0.05)   # log price move: below = fell, between = stable, above = rose


def rl_bid(weekly: pd.DataFrame, feedback: str = "outcome", epsilon: float = 0.2,
           passes: int = 50, seed: int = 0, last_learn_year: int = LAST_LEARN_YEAR,
           factors=FACTORS) -> pd.Series:
    """Bids for every auction after the learning years (index = rows of weekly)."""
    factors = np.asarray(factors)
    table = weekly.sort_values("gc")
    table = table.assign(move=np.log(table["last_price"] / table.groupby("direction")["last_price"].shift(1)),
                         ratio=table["marginal"] / table["last_price"])
    table = table[table["move"].notna()]
    bids = {}
    for i, (direction, g) in enumerate(table.groupby("direction")):
        rng = np.random.default_rng([seed, i])
        q = np.zeros((3, len(factors)))       # score table: situation x factor
        count = np.zeros((3, len(factors)))   # how often each score was updated

        # practise on the learning years
        practice = g[g["year"] <= last_learn_year]
        states = np.digitize(practice["move"].to_numpy(), MOVE_EDGES)
        for _ in range(passes):
            for s, ratio in zip(states, practice["ratio"].to_numpy()):
                a = rng.integers(len(factors)) if rng.random() < epsilon else int(np.argmax(q[s]))
                update_scores(q, count, factors, feedback, s, a, ratio)

        # play the later auctions in order; a result is only learned once published
        waiting = []                                     # (avail, state, action, ratio)
        for row in g[g["year"] > last_learn_year].itertuples():
            for w in [w for w in waiting if w[0] <= row.gc]:
                update_scores(q, count, factors, feedback, *w[1:])
            waiting = [w for w in waiting if w[0] > row.gc]
            s = int(np.digitize(row.move, MOVE_EDGES))
            a = int(np.argmax(q[s]))
            bids[row.Index] = factors[a] * row.last_price
            waiting.append((row.avail, s, a, row.ratio))
    return pd.Series(bids, dtype=float)


def update_scores(q, count, factors, feedback, state, action, ratio) -> None:
    """Move Q towards the reward (plain average); "published" updates every factor."""
    tried = np.arange(len(factors)) if feedback == "published" else np.array([action])
    reward = np.where(factors[tried] < ratio, factors[tried], 0.0)   # equal to the marginal loses
    count[state, tried] += 1
    q[state, tried] += (reward - q[state, tried]) / count[state, tried]
