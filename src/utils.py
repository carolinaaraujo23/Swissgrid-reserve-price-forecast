"""Small helpers used by the notebooks, grouped by the notebook(s) that use them."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.data import ROOT
from src.evaluation.analysis import compare_models
from src.models.bidders import share
from src.models.bidding import revenue_share
from src.models.factor import factor_bids
from src.models.rl_bidder import EDGES_3, rl_bid

# --- used in data_exploration.ipynb ----------------------------------------------------------------------

def shade_periods(ax, end, val_start="2022-01-01", test_start="2025-01-01"):
    """Validation (light grey) and test (darker grey) periods on a time axis."""
    val_start, test_start = pd.Timestamp(val_start), pd.Timestamp(test_start)
    ax.axvspan(val_start, test_start, color="grey", alpha=0.10, label="validation")
    ax.axvspan(test_start, end, color="grey", alpha=0.25, label="test")


# --- used in model_comparison.ipynb ----------------------------------------------------------------------

def compare(err, model_a, model_b, metric="abs_err", label=None, names=None):
    """compare_models (src/evaluation/analysis.py), with a label and the winner written with `names`
    ({model: readable name})."""
    names = names or {}
    ci = compare_models(err, model_a, model_b, metric)
    ci["winner"] = ci["winner"].map(lambda w: names.get(w, w))
    ci.insert(0, "comparison", label or f"{names.get(model_a, model_a)} vs {names.get(model_b, model_b)}")
    return ci


# --- used in lgbm.ipynb and ridge.ipynb ------------------------------------------------------------------

def _fmt(metric):
    if metric.startswith("pinball"):
        return "{:.4f}"
    if metric.startswith(("revenue", "share", "coverage")):
        return "{:.1%}"
    return "{:.3f}"


def input_group(name):
    """Group of an input, the same for the Ridge and LightGBM (one-hots counted with their input)."""
    groups = {"lag1": "lags", "lag2": "lags", "lag3": "lags", "mom1": "lag features", "mom2": "lag features",
              "lag_mean": "lag features", "lag_std": "lag features", "day_of_week": "day of the week",
              "month": "month", "other_lag1": "other direction", "other_gap": "other direction",
              "weekly_lag1": "weekly price", "weekly_gap": "weekly price", "awarded_last": "awarded quantities",
              "weekly_awarded_last": "awarded quantities"}
    prefixes = {"block_": "block", "daytype_": "day type", "dow_": "day of the week", "month_": "month",
                "roll_": "rolling", "da_ch_": "day-ahead prices"}
    return groups.get(name) or next(g for p, g in prefixes.items() if name.startswith(p))


def contribution_shares(contrib_rows, group=None):
    """Mean absolute contribution of each input to the forecasts, as a share of the total, one column per freq and
    direction. With `group`, the contributions of the inputs of a group are added auction by auction first."""
    shares = {}
    for key, c in contrib_rows.items():
        if group is not None:
            c = c.T.groupby(group).sum().T
        mean_abs = c.abs().mean()
        shares[key] = mean_abs / mean_abs.sum()
    return pd.DataFrame(shares).rename_axis(columns=["freq", "direction"])


# --- used in lgbm.ipynb ----------------------------------------------------------------------------------

def stack(preds_list):
    """Concatenate walk-forward outputs. Their .attrs (the number of trees chosen) are dropped first:
    pandas cannot merge them when concatenating."""
    parts = []
    for p in preds_list:
        p = p.copy()
        p.attrs = {}
        parts.append(p)
    return pd.concat(parts, ignore_index=True)


# --- used in quantile_bidding.ipynb ----------------------------------------------------------------------

def compare_one_two_step(weeks):
    """Revenue in CHF and share of the perfect revenue of the one-step and the two-step strategies, per way of
    bidding and direction, on the same weeks. One-step: a rejected weekly bid earns nothing. Two-step: it is
    sold in the daily auctions of the week (fallback)."""
    rows = {}
    for name, w in weeks.items():
        for direction, g in list(w.groupby("direction")) + [("both", w)]:
            one, two = (g["daily"] + g["weekly"]).sum(), g["total"].sum()
            rows[(name, direction)] = {
                ("one-step", "CHF"): one,
                ("one-step", "share"): one / (g["perfect_daily"] + g["perfect_weekly"]).sum(),
                ("two-step", "CHF"): two,
                ("two-step", "share"): two / g["perfect_total"].sum(),
                ("fallback", "CHF added"): two - one,
            }
    return pd.DataFrame(rows).T


def plot_revenue_totals(totals, title, file_name, colors, directions=("downwards", "upwards")):
    """Bar chart of the totals (revenue_totals), with the share of the perfect revenue on each bar; saved in
    figures/. colors: {strategy: color}."""
    directions = list(directions)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(directions))
    width = 0.2
    for i, strategy in enumerate(totals.columns):
        bars = ax.bar(x + (i - 1.5) * width, totals.loc[directions, strategy], width, label=strategy,
                      color=colors[strategy])
        if strategy != "perfect":
            for bar, share in zip(bars, totals.loc[directions, strategy] / totals.loc[directions, "perfect"]):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{share:.0%}",
                        ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, directions)
    ax.set_ylabel("CHF (2 MW per direction)")
    ax.set_title(f"{title}\n(% = share of the perfect revenue)")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / file_name, dpi=150)
    plt.show()


# --- used in rl_bidding.ipynb ----------------------------------------------------------------------------

def factor_rule(features, rows, start, end, window):
    """The team's factor rule (factor.py) for the weekly auctions in `rows`."""
    bids = factor_bids(features, start, end, window)
    bids = bids[bids["freq"] == "weekly"].set_index("auction_id")["bid"]
    return pd.Series(rows["auction_id"].map(bids).to_numpy(), index=rows.index)


def per_direction(weekly, bid_for):
    """Bids with a separate setting per direction: bid_for(d) bids every row, we keep direction d's rows."""
    return pd.concat([bid_for(d)[lambda b, d=d: weekly.loc[b.index, "direction"] == d]
                      for d in ("downwards", "upwards")])


def rl_on_years(weekly, years, **settings):
    """RL bids for `years`, each year learned only on the years before it."""
    return pd.concat([rl_bid(weekly[weekly["year"] <= y], y - 1, **settings) for y in years])


def rl_score(weekly, rows, years, seeds, **settings):
    """Share of the perfect revenue, average over the seeds."""
    return pd.concat([share(rows, rl_on_years(weekly, years, seed=s, **settings)) for s in seeds],
                     axis=1).mean(axis=1)


def add_forecast_boxes(weekly, predictions):
    """Add to `weekly` box_forecast: does LightGBM's p50 expect a fall / stable / rise (0 / 1 / 2) against the last
    known price; and box_both: last move x forecast (9 boxes). NaN for weeks without a forecast."""
    p50 = predictions[predictions["freq"] == "weekly"].set_index("auction_id")["p50_lgbm"]
    forecast = 10 ** weekly["auction_id"].map(p50)
    box = pd.Series(np.digitize(np.log(forecast / weekly["last_price"]), EDGES_3), index=weekly.index)
    weekly["box_forecast"] = box.where(forecast.notna())
    weekly["box_both"] = 3 * np.digitize(weekly["move"].fillna(0), EDGES_3) + weekly["box_forecast"]


def as_column(bid, test, preds):
    """Our bid (one per row of `test`) as a log10 column of preds, matched on auction_id."""
    return np.log10(pd.Series(bid.loc[test.index].to_numpy(), index=test["auction_id"]).reindex(preds.index))


def score(preds, column):
    """Team's revenue_share of a log10 bid column, per direction and for both."""
    p = preds.assign(bid=column)
    return {**{d: revenue_share(g, "bid") for d, g in p.groupby("direction")}, "both": revenue_share(p, "bid")}
