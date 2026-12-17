"""Small helpers used by the notebooks, grouped by the notebook(s) that use them."""
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from lightgbm import LGBMRegressor

from src.data.data import ROOT
from src.evaluation import to_contract
from src.evaluation.analysis import compare_models
from src.models.bidders import share
from src.models.bidding import paid, quantile_column, revenue_share
from src.models.factor import best_factor, factor_bids
from src.models.lgbm import lgbm_quantile_model
from src.models.rl_bidder import EDGES_3, rl_bid

# --- used in data_exploration.ipynb ----------------------------------------------------------------------

def shade_periods(ax, end, val_start="2022-01-01", test_start="2025-01-01"):
    """Validation (light grey) and test (darker grey) periods on a time axis."""
    val_start, test_start = pd.Timestamp(val_start), pd.Timestamp(test_start)
    ax.axvspan(val_start, test_start, color="grey", alpha=0.10, label="validation")
    ax.axvspan(test_start, end, color="grey", alpha=0.25, label="test")


# --- used in forecast_evaluation.ipynb ----------------------------------------------------------------------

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


# --- used in lgbm.ipynb, ridge.ipynb, lgbm_tuning.ipynb and lgbm_external.ipynb ---------------------------

PINBALL_COLS = ["pinball_q10", "pinball_q50", "pinball_q90"]


def summarise(report, reference="default"):
    """Mean pinball (q10, q50, q90) per config (rows) and freq × direction (columns), their mean, and the number of
    groups where the config beats `reference`; sorted from the best config."""
    r = report.copy()
    r["pinball_mean"] = r[PINBALL_COLS].mean(axis=1)
    table = r.pivot_table(index="config", columns=["freq", "direction"], values="pinball_mean")
    table.columns = [f"{freq} {direction}" for freq, direction in table.columns]   # e.g. "daily upwards"
    groups = list(table.columns)
    table["mean"] = table[groups].mean(axis=1)
    if reference in table.index:
        table["groups_better"] = (table[groups] < table.loc[reference, groups]).sum(axis=1)
    return table.sort_values("mean")


def pinball_table(report, names=None):
    """Decision table of the selection notebooks: one row per model of `report` (output of
    Evaluator.evaluate_many), with the mean pinball loss (q10, q50, q90) of each freq × direction
    (columns such as "daily upwards") and their mean ("mean"), the column that decides.
    Rows sorted from the lowest mean, or in the order of `names` if given."""
    table = summarise(report.assign(config=report["model"]))
    table = table[[c for c in table.columns if c not in ("mean", "groups_better")] + ["mean"]]
    return table if names is None else table.loc[list(names)]


def rule(a, b, table, scope=None):
    """Decision rule of the selection notebooks: model a against model b (two rows of a pinball_table),
    on the columns in `scope` (default: every freq × direction column). a passes if its mean pinball
    loss is lower."""
    scope = scope or [c for c in table.columns if c != "mean"]
    wa, wb = table.loc[a, scope], table.loc[b, scope]
    return {"mean pinball (a)": wa.mean(), "mean pinball (b)": wb.mean(), "passes": bool(wa.mean() < wb.mean())}


BEST = "background-color: #c6efce; color: #006100; font-weight: bold"   # best value (green)


def _best(values, metric):
    """Green on the best value: lowest error, coverage closest to 0.80, highest revenue."""
    v = pd.to_numeric(pd.Series(values), errors="coerce")
    if metric.startswith("coverage"):
        score = (v - 0.80).abs()
    elif metric.startswith(("mae", "rmse", "pinball")):
        score = v
    else:
        score = -v
    return [BEST if s == score.min() else "" for s in score]


def green(table, metric, axis=0):
    """Table with the best value of each column (axis=0) or row (axis=1) in green."""
    return table.style.apply(lambda s: _best(s, metric), axis=axis).format(_fmt(metric), na_rep="")


def green_min(table, fmt="{:.4f}"):
    """Lowest mean pinball loss in green (the only column that decides); the directions are shown for information."""
    return table.style.highlight_min(axis=0, subset=["mean"], props=BEST).format(fmt)


def green_coverage(table):
    """Coverage closest to 0.80 in each column in green."""
    def closest(col):
        d = (col - 0.80).abs()
        return [BEST if v == d.min() else "" for v in d]
    return table.style.apply(closest, axis=0).format("{:.1%}")


def show_and_choose(results, what):
    """Display the tables and return {freq: setting with the lowest mean pinball loss}."""
    best = {}
    for f, (pin, cov) in results.items():
        display(green_min(pin).set_caption(f"{f}: mean pinball loss (q10, q50, q90)"))
        display(green_coverage(cov).set_caption(f"{f}: coverage of [p10, p90] (target 80%)"))
        best[f] = pin["mean"].idxmin()
    print(f"{what} kept:", best)
    return best


def by_freq(report, metric="mae"):
    """Score of each model per frequency, over all its scored auctions (the two directions together).
    MAE and pinball: mean of the two directions weighted by their number of auctions; RMSE: same on the squares."""
    r = report.copy()
    r["_w"] = (r["rmse"] ** 2 if metric == "rmse" else r[metric]) * r["n"]
    g = r.groupby(["model", "freq"])[["_w", "n"]].sum()
    out = (g["_w"] / g["n"]).unstack("freq")
    return out ** 0.5 if metric == "rmse" else out


def with_both(table, report, metric):
    """Per-direction table (columns freq × direction) plus one column per frequency for both directions."""
    b = by_freq(report, metric)
    b.columns = pd.MultiIndex.from_tuples([(f, "both") for f in b.columns], names=table.columns.names)
    return table.join(b)


def model_table(evaluators, preds_by_name, freq, suffix):
    """Decision table (pinball_table) of these models on the validation auctions of `freq`.
    suffix: "lgbm" or "ridge" (end of the prediction columns)."""
    report = evaluators[freq].evaluate_many({n: to_contract(p, n, suffix=suffix) for n, p in preds_by_name.items()})
    return pinball_table(report)


def tables(evaluators, preds, names, freqs):
    """Per frequency: mean pinball loss per direction and over both (one row per setting), and coverage."""
    out = {}
    for f in freqs:
        report = evaluators[f].evaluate_many({n: to_contract(preds[(f, n)], n, suffix="lgbm") for n in names})
        pin = pinball_table(report, names)
        cov = report.pivot_table(index="model", columns="direction", values="coverage_80").loc[list(names)]
        out[f] = (pin, cov)
    return out


def varying_cols(features, cols):
    """The columns of `cols` that are not constant in `features` (the auctions of one frequency): a constant
    input brings nothing."""
    return [c for c in cols if features[c].nunique(dropna=True) > 1]


def varying_groups(features, cols):
    """Directions of `features` (the auctions of one frequency) in which at least one of `cols` is not constant
    (e.g. 'daily upwards')."""
    return [f"{fr} {d}" for (fr, d), g in features.groupby(["freq", "direction"])
            if (g[cols].nunique(dropna=True) > 1).any()]


# --- used in lgbm_tuning.ipynb ---------------------------------------------------------------------------

# change one parameter at a time, starting from PARAMS (src/models/lgbm.py).
# learning_rate stays at 0.05: the number of trees is chosen on the grid (100, 300, 600), which is calibrated for it.
CONFIGS = {
    "default": {},
    "leaves_7": {"num_leaves": 7},
    "leaves_31": {"num_leaves": 31},
    "child_20": {"min_child_samples": 20},
    "child_100": {"min_child_samples": 100},
    "child_200": {"min_child_samples": 200},
    "colsample_05": {"colsample_bytree": 0.5},
    "colsample_10": {"colsample_bytree": 1.0},
    "subsample_06": {"subsample": 0.6},
    "lambda_1": {"reg_lambda": 1.0},
    "lambda_5": {"reg_lambda": 5.0},
}
WEIGHTING = {
    "default": {},
    "half_life_6m": {"half_life_months": 6},
    "half_life_12m": {"half_life_months": 12},
    "half_life_24m": {"half_life_months": 24},
}
WINDOWS = {
    "default": {},
    "last_2_years": {"train_years": 2},
    "last_3_years": {"train_years": 3},
}
EXTRA_LGBM_PARAMS = {"max_bin", "min_data_in_bin", "extra_trees", "path_smooth", "verbose", "seed"}


def make_factory(**overrides):
    """make_model for walk_forward_lgbm: lgbm_quantile_model with `overrides` on top of PARAMS. An unknown parameter
    raises an error (with verbose=-1, LightGBM would silently ignore a typo such as num_leafs)."""
    unknown = set(overrides) - (set(LGBMRegressor().get_params()) | EXTRA_LGBM_PARAMS)
    if unknown:
        raise ValueError(f"unknown LightGBM parameters: {sorted(unknown)}")
    return partial(lgbm_quantile_model, **overrides)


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


def one_step_totals(weeks):
    """Revenue in CHF of the one-step strategy (1 MW in every daily auction and 1 MW in the weekly auction) per
    freq x direction, one column per way of bidding in `weeks` (output of strategy_weeks), plus the perfect
    revenue."""
    first = next(iter(weeks.values()))
    totals = {"perfect": pd.concat({"daily": first.groupby("direction")["perfect_daily"].sum(),
                                    "weekly": first.groupby("direction")["perfect_weekly"].sum()})}
    for name, w in weeks.items():
        totals[name] = pd.concat({"daily": w.groupby("direction")["daily"].sum(),
                                  "weekly": w.groupby("direction")["weekly"].sum()})
    return pd.DataFrame(totals).rename_axis(["freq", "direction"])


def with_total(totals):
    """`totals` (one_step_totals) with a last row: the sum over the freq x direction groups."""
    return pd.concat([totals, totals.sum().to_frame(("total", "")).T])


def plot_revenue_totals(totals, title, file_name, colors):
    """Bar chart of the totals (one_step_totals), one panel per freq x direction, with the share of the perfect
    revenue on each bar; saved in figures/. colors: {strategy: color}."""
    groups = [("daily", "downwards"), ("daily", "upwards"), ("weekly", "downwards"), ("weekly", "upwards")]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.5))
    for ax, group in zip(axes, groups):
        row = totals.loc[group]
        for i, (strategy, value) in enumerate(row.items()):
            ax.bar(i, value, color=colors[strategy], label=strategy)
            if strategy != "perfect":
                ax.text(i, value, f"{value / row['perfect']:.0%}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks([])
        ax.set_title(" ".join(group))
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    axes[0].set_ylabel("CHF (1 MW per auction)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels))
    fig.suptitle(f"{title}\n(% = share of the perfect revenue)")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(ROOT / "figures" / file_name, dpi=150)
    plt.show()


# --- used in factor.ipynb --------------------------------------------------------------------------------

def add_factor_column(preds, base, window, start, history=None):
    """log10 bid of the factor rule (src/models/factor.py) applied to the column `base` (a log10 predicted price)
    instead of the last known price; factors chosen from `start` on the past `window` months.
    history: auctions used to choose the factors (with lag1, y, avail); by default the rows of `preds` themselves,
    e.g. the full auction history since 2019 for the last known price."""
    history = preds.assign(lag1=preds[base]) if history is None else history
    bids = factor_bids(history, start, window_months=window)
    return preds["auction_id"].map(bids.set_index("auction_id")["bid"]).pipe(np.log10)


def shares(p, columns):
    """Share of the perfect revenue per freq x direction (columns), one row per way of bidding, plus their mean.
    columns: {row name: log10 bid column of p}."""
    groups = p.groupby(["freq", "direction"])
    table = pd.DataFrame({name: groups.apply(lambda g, col=col: revenue_share(g, col)) for name, col in columns.items()}).T
    table[("mean", "")] = table.mean(axis=1)
    return table


def periods(preds, val_start, test_start):
    """Validation and test parts of the predictions."""
    return {"validation 2022-02 → 2024": preds[(preds["gc"] >= val_start) & (preds["gc"] < test_start)],
            "test 2025 →": preds[preds["gc"] >= test_start]}


def totals_chf(p, columns):
    """Total revenue in CHF per freq x direction (1 MW in every auction), plus the perfect revenue.
    columns: {name: log10 bid column of p}."""
    p = p[p["y"].notna()]
    price = 10 ** p["y"]
    out = {"perfect": price.groupby([p["freq"], p["direction"]]).sum()}
    for name, col in columns.items():
        out[name] = pd.Series(paid(10 ** p[col], price), index=p.index).groupby([p["freq"], p["direction"]]).sum()
    return pd.DataFrame(out)


def plot_totals(totals, title, colors):
    """Bar chart of the totals (totals_chf), one panel per freq x direction, factor rules hatched, with the share
    of the perfect revenue on each bar. colors: {first word of the name: color}, e.g. {"Ridge": "#f47230"}."""
    groups = [("daily", "downwards"), ("daily", "upwards"), ("weekly", "downwards"), ("weekly", "upwards")]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.5))
    for ax, group in zip(axes, groups):
        row = totals.loc[group]
        for i, (name, value) in enumerate(row.items()):
            ax.bar(i, value, color=colors[name.split()[0]], hatch="//" if "× f" in name else None,
                   edgecolor="white", label=name)
            if name != "perfect":
                ax.text(i, value, f"{value / row['perfect']:.0%}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks([])
        ax.set_title(" ".join(group))
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    axes[0].set_ylabel("CHF (1 MW per auction)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=9)
    fig.suptitle(f"{title}\n(% = share of the perfect revenue)")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig


# --- used in carina_comparison.ipynb ---------------------------------------------------------------------

def one_step_share(weeks):
    """Share of the perfect revenue of the one-step strategy per direction (a rejected weekly bid earns nothing),
    and the share of weeks won in the weekly auction. weeks: output of factor_weeks."""
    g = weeks.groupby("direction")
    return pd.DataFrame({"share of the perfect revenue (one-step)":
                             (g["daily"].sum() + g["weekly"].sum()) / (g["perfect_daily"].sum() + g["perfect_weekly"].sum()),
                         "weeks won in the weekly auction": g["weekly_won"].mean()})


def with_factor_bids(preds, features, start, end, window):
    """Predictions + the factor rule's bid, last known price and price (CHF/MW), on the auctions with a price.
    features: output of build_features; window: months used to choose the factor."""
    bids = factor_bids(features, start, end, window_months=window)
    df = preds.merge(bids[["auction_id", "last_price", "price", "factor", "bid"]], on="auction_id")
    return df[df["price"].notna() & df["last_price"].notna()]


def lgbm_bid(g, q):
    """LightGBM bid at quantile q (CHF/MW)."""
    return 10 ** g[quantile_column(q, "lgbm")]


def factor_table(df, best_q):
    """Per freq x direction: the factor rule's factor and rejections against LightGBM's bid at its quantile
    (best_q: {freq: quantile}) and the factor it implies (bid / last known price)."""
    rows = {}
    for (freq, direction), g in df.groupby(["freq", "direction"]):
        q = best_q[freq]
        implied = lgbm_bid(g, q) / g["last_price"]
        rows[(freq, direction)] = {
            "auctions": len(g),
            "factor rule f": f'{g["factor"].median():.2f} ({g["factor"].min():.2f}–{g["factor"].max():.2f})',
            "best fixed f": best_factor(g["last_price"], g["price"]),
            "factor rule rejected": (g["bid"] > g["price"]).mean(),
            "LightGBM bid": f"p{round(100 * q)}",
            "LightGBM implied f": f"{implied.median():.2f} ({implied.quantile(0.25):.2f}–{implied.quantile(0.75):.2f})",
            "LightGBM rejected": (lgbm_bid(g, q) > g["price"]).mean(),
        }
    return pd.DataFrame(rows).T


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
