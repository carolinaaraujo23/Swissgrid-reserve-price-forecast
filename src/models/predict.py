"""Predictions of the final models, read by the evaluation notebooks.

The two final models, lgbm_selected and ridge_selected (inputs and hyperparameters chosen separately for the
daily and the weekly auctions in the selection notebooks), are run in monthly walk-forward on the validation
period (2022-2024) and on the test period (2025 -> end of the data). They predict every quantile of QUANTILES:
the candidate bids p5 ... p50 and p90 (for the coverage of the p10-p90 interval).

The predictions are saved in results/quantiles_<period>_<model>.parquet and read by
notebooks/forecast_evaluation.ipynb, notebooks/quantile_bidding.ipynb, notebooks/factor.ipynb and the other notebooks.

    uv run python -m src.models.predict      # several minutes: LightGBM, every month on its own core
"""
import pandas as pd

from src.data.data import ROOT, build_auctions, prepare_auctions
from src.models import lgbm, ridge
from src.models.parallel import walk_forward_parallel

QUANTILES = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.90)
PERIODS = {"valid": ("2022-01-01", "2024-12-31"), "test": ("2025-01-01", None)}
MODELS = {   # model: (feature table, walk-forward of the final model)
    "lgbm": (lgbm.selected_features, lgbm.walk_forward_lgbm_selected),
    "ridge": (ridge.selected_features, ridge.walk_forward_ridge_selected),
}


def predictions_path(period, model):
    """results/quantiles_<period>_<model>.parquet, e.g. predictions_path("test", "lgbm")."""
    return ROOT / "results" / f"quantiles_{period}_{model}.parquet"


def load_predictions(period, model):
    """Predictions saved by this script (walk-forward output: p<q>_<model> columns, pred_baseline, y, ...)."""
    return pd.read_parquet(predictions_path(period, model))


def main():
    """Run both final models on the validation and test periods and save their predictions in results/."""
    auctions = prepare_auctions(build_auctions(product="mFRR"), ("daily", "weekly"))
    for model, (make_features, walk_forward) in MODELS.items():
        features = make_features(auctions)
        for period, (start, end) in PERIODS.items():
            preds = walk_forward_parallel(walk_forward, features, start_test=start, end_test=end, quantiles=QUANTILES)
            preds.attrs = {}      # number of trees per month (a DataFrame): cannot be saved in the parquet file
            path = predictions_path(period, model)
            path.parent.mkdir(parents=True, exist_ok=True)
            preds.to_parquet(path, index=False)
            print(f"{model} {period}: {len(preds)} auctions -> {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
