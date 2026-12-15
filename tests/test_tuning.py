
from src.models.lgbm import PARAMS
from src.models.tuning import make_factory


def test_factory_overrides_one_parameter_and_keeps_the_rest():
    before = dict(PARAMS)
    model = make_factory(num_leaves=7)(0.1, 100)
    params = model.get_params()
    assert params["num_leaves"] == 7
    assert params["alpha"] == 0.1 and params["n_estimators"] == 100
    assert params["min_child_samples"] == PARAMS["min_child_samples"]
    assert PARAMS == before                        # PARAMS itself is not modified
