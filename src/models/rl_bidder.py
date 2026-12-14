"""Reinforcement-learning bidder for the weekly mFRR auctions, 1 MW (notebooks/rl_bidding.ipynb).

Each week the agent
    sees     how the last known price moved: its situation (3 boxes: fell / stable / rose, or 5 boxes)
    chooses  a factor: bid = factor x last known price
    earns    the factor if the bid is at or below the marginal price, else 0 (revenue / last price,
             so every week counts the same)
and keeps Q[situation, factor] = average reward so far. Its bid changes neither the price nor the next
situation: a contextual bandit, the simplest form of RL.

    feedback="outcome"    real RL: learns only from its own win or loss, so it must try other factors
                          (epsilon = share of random tries while practising)
    feedback="published"  full-info learner: the published marginal price tells what EVERY factor would have
                          earned, so it never needs to try; not really RL, more a factor per situation kept
                          up to date

It practises on the weeks up to `last_learn_year` (replayed `passes` times), then bids every later week in order
with its best factor, learning from each result once it is published (avail <= gc of the next auction).
"""
import numpy as np
import pandas as pd

FACTORS = np.round(np.arange(0.50, 1.0501, 0.05), 2)   # 0.50, 0.55, ..., 1.05
EDGES_3 = (-0.05, 0.05)                                 # last move (log): fell / stable / rose
EDGES_5 = (-0.10, -0.05, 0.05, 0.10)                    # also splits a 5-10 % move from a bigger one


def rl_bid(weekly, last_learn_year, feedback="outcome", edges=EDGES_3, epsilon=0.2, passes=50, seed=0,
           factors=FACTORS, situation=None):
    """Bids for every week after last_learn_year (Series, index = rows of weekly).
    weekly: from bidders.weekly_auctions (needs year, gc, avail, direction, marginal, last_price).
    situation: optional name of a column of weekly with each week's box (0, 1, 2, ...), e.g. from LightGBM's
    forecast; weeks without one are skipped. By default the box is the last move, cut by `edges`."""
    factors = np.asarray(factors)
    table = weekly.sort_values("gc")
    table = table.assign(move=np.log(table["last_price"] / table.groupby("direction")["last_price"].shift(1)),
                         ratio=table["marginal"] / table["last_price"])
    table["box"] = np.digitize(table["move"], edges) if situation is None else table[situation]
    table = table[table["move"].notna() & table["box"].notna()]
    n_boxes = len(edges) + 1 if situation is None else int(table["box"].max()) + 1

    bids = {}
    for i, (direction, g) in enumerate(table.groupby("direction")):
        rng = np.random.default_rng([seed, i])
        q = np.zeros((n_boxes, len(factors)))       # score table: situation x factor
        count = np.zeros((n_boxes, len(factors)))   # how often each score was updated

        # practise on the learning years
        practice = g[g["year"] <= last_learn_year]
        for _ in range(passes):
            for s, ratio in zip(practice["box"].astype(int), practice["ratio"]):
                a = rng.integers(len(factors)) if rng.random() < epsilon else np.argmax(q[s])
                update_scores(q, count, factors, feedback, s, a, ratio)

        # bid the later weeks in order; a result is only learned once it is published
        waiting = []                                       # (avail, situation, factor played, ratio)
        for row in g[g["year"] > last_learn_year].itertuples():
            for w in [w for w in waiting if w[0] <= row.gc]:
                update_scores(q, count, factors, feedback, *w[1:])
            waiting = [w for w in waiting if w[0] > row.gc]
            s = int(row.box)
            a = np.argmax(q[s])
            bids[row.Index] = factors[a] * row.last_price
            waiting.append((row.avail, s, a, row.ratio))
    return pd.Series(bids, dtype=float)


def update_scores(q, count, factors, feedback, situation, action, ratio):
    """Move the scores towards the reward (plain average); "published" updates every factor."""
    tried = np.arange(len(factors)) if feedback == "published" else np.array([action])
    reward = np.where(factors[tried] <= ratio, factors[tried], 0.0)   # at or below the marginal price wins
    count[situation, tried] += 1
    q[situation, tried] += (reward - q[situation, tried]) / count[situation, tried]
