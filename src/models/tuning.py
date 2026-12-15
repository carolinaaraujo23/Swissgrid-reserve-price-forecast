"""Helpers of the LightGBM tuning (notebooks/lgbm_tuning.ipynb) and of the selection tables of the notebooks."""
from functools import partial

from lightgbm import LGBMRegressor

from src.models.lgbm import lgbm_quantile_model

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

PINBALL_COLS = ["pinball_q10", "pinball_q50", "pinball_q90"]
EXTRA_LGBM_PARAMS = {"max_bin", "min_data_in_bin", "extra_trees", "path_smooth", "verbose", "seed"}


def make_factory(**overrides):
    """make_model for walk_forward_lgbm: lgbm_quantile_model with `overrides` on top of PARAMS. An unknown parameter
    raises an error (with verbose=-1, LightGBM would silently ignore a typo such as num_leafs)."""
    unknown = set(overrides) - (set(LGBMRegressor().get_params()) | EXTRA_LGBM_PARAMS)
    if unknown:
        raise ValueError(f"unknown LightGBM parameters: {sorted(unknown)}")
    return partial(lgbm_quantile_model, **overrides)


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
