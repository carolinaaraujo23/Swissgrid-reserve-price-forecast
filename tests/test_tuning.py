import pandas as pd
import pytest

from src.models.lgbm import PARAMS
from src.models.tuning import make_factory, summarise


def test_factory_overrides_one_parameter_and_keeps_the_rest():
    before = dict(PARAMS)
    model = make_factory(num_leaves=7)(0.1, 100)
    params = model.get_params()
    assert params["num_leaves"] == 7
    assert params["alpha"] == 0.1 and params["n_estimators"] == 100
    assert params["min_child_samples"] == PARAMS["min_child_samples"]
    assert PARAMS == before                        # PARAMS itself is not modified


def test_factory_rejects_unknown_parameters():
    with pytest.raises(ValueError):
        make_factory(num_leafs=7)                  # typo


def test_summarise_counts_groups_better_than_default():
    rows = []
    for config, loss in [("default", 1.0), ("better", 0.9), ("mixed", None)]:
        for i, (freq, direction) in enumerate([("daily", "up"), ("daily", "down"), ("weekly", "up"), ("weekly", "down")]):
            value = loss if loss is not None else (0.8 if i < 2 else 1.2)
            rows.append(dict(config=config, freq=freq, direction=direction,
                             pinball_q10=value, pinball_q50=value, pinball_q90=value))
    t = summarise(pd.DataFrame(rows))
    assert t.index[0] == "better"
    assert t.loc["better", "groups_better"] == 4
    assert t.loc["mixed", "groups_better"] == 2