"""Run a walk-forward on several cores, one job per test month.

Every test month only uses the data known before it starts (WalkForwardSplitter), never the
predictions of the previous months, so the months are independent: running them one by one or at the
same time gives the same predictions. The number of cores only changes the running time.
"""
import os

import pandas as pd
from joblib import Parallel, delayed


def default_n_jobs():
    """All the cores of the machine but one, so that it stays usable (at least 1)."""
    return max(1, (os.cpu_count() or 2) - 1)


def month_ranges(features, start_test, end_test=None):
    """(first day, last day) of every test month, as strings, e.g. ("2022-01-01", "2022-01-31").
    end_test=None: until the last gate closure in `features`, as in WalkForwardSplitter."""
    end = pd.Timestamp(end_test) if end_test else features["gc"].max().tz_convert(None)
    months = pd.period_range(pd.Timestamp(start_test), end, freq="M")
    return [(str(m.start_time.date()), str(m.end_time.date())) for m in months]


def walk_forward_parallel(walk_forward, features, start_test, end_test=None, n_jobs=None, **kwargs):
    """Same output as walk_forward(features, start_test, end_test, **kwargs), with the test months run
    at the same time.

    walk_forward: walk_forward_lgbm or walk_forward_ridge
    n_jobs:       number of processes (None: all the cores but one)
    kwargs:       the other arguments of walk_forward (feature_cols, quantiles, target, ...)
    """
    jobs = [
        delayed(walk_forward)(features, start_test=first, end_test=last, **kwargs)
        for first, last in month_ranges(features, start_test, end_test)
    ]
    parts = Parallel(n_jobs=n_jobs or default_n_jobs())(jobs)

    # LightGBM keeps the trees chosen per month in attrs["tuning"]; taken out before concat, which cannot
    # compare attrs that hold DataFrames
    tuning = [p.attrs.pop("tuning") for p in parts if "tuning" in p.attrs]
    out = pd.concat(parts, ignore_index=True)
    out.attrs = {"tuning": pd.concat(tuning, ignore_index=True)} if tuning else {}
    return out
