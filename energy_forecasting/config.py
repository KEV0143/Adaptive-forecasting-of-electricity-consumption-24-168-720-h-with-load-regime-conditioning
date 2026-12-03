from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_DIR / "data" / "hourly_energy.xlsx"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "outputs" / "forecast"


@dataclass(slots=True)
class ExperimentConfig:
    data_path: Path = DEFAULT_DATA_PATH
    output_dir: Path = DEFAULT_OUTPUT_DIR
    train_end: str = "2019-12-31 23:00:00"
    valid_end: str = "2021-12-31 23:00:00"
    test_end: str = "2023-01-31 23:00:00"
    horizons: dict[str, int] = field(
        default_factory=lambda: {
            "24h": 24,
            "7d": 7 * 24,
            "1m": 30 * 24,
        }
    )
    strides: dict[str, int] = field(
        default_factory=lambda: {
            "24h": 24,
            "7d": 7 * 24,
            "1m": 7 * 24,
        }
    )
    lag_hours: tuple[int, ...] = (
        1,
        2,
        3,
        6,
        12,
        24,
        25,
        48,
        72,
        168,
        169,
        336,
        720,
        1440,
        8760,
    )
    rolling_windows: tuple[int, ...] = (24, 168, 720, 1440)
    use_temperature: bool = True
    holiday_country: str | None = "RU"
    random_seed: int = 42
    max_origins_per_horizon: int | None = None
    ridge_alpha: float = 2.0
    xgb_params: dict[str, object] = field(
        default_factory=lambda: {
            "n_estimators": 700,
            "max_depth": 8,
            "learning_rate": 0.05,
            "subsample": 0.85,
            "colsample_bytree": 0.8,
            "reg_lambda": 2.5,
            "reg_alpha": 0.1,
            "min_child_weight": 5,
            "objective": "reg:squarederror",
            "tree_method": "hist",
            "random_state": 42,
        }
    )
    catboost_params: dict[str, object] = field(
        default_factory=lambda: {
            "iterations": 900,
            "depth": 8,
            "learning_rate": 0.05,
            "loss_function": "RMSE",
            "eval_metric": "MAE",
            "l2_leaf_reg": 5.0,
            "subsample": 0.85,
            "random_seed": 42,
            "verbose": False,
            "allow_writing_files": False,
        }
    )
    lightgbm_params: dict[str, object] = field(
        default_factory=lambda: {
            "objective": "regression_l1",
            "n_estimators": 900,
            "learning_rate": 0.05,
            "num_leaves": 127,
            "max_depth": -1,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "reg_alpha": 0.1,
            "reg_lambda": 2.0,
            "min_child_samples": 40,
            "n_jobs": -1,
            "random_state": 42,
            "verbosity": -1,
            "force_col_wise": True,
        }
    )
    torch_params: dict[str, object] = field(
        default_factory=lambda: {
            "hidden_dims": (384, 192, 96),
            "dropout": 0.15,
            "batch_size": 1024,
            "max_epochs": 40,
            "learning_rate": 1e-3,
            "weight_decay": 1e-5,
            "patience": 6,
        }
    )
    regime_window_for_examples: str = "2022-11-15"
    figure_dpi: int = 180
    figure_formats: tuple[str, ...] = ("png",)


BASE_MODEL_ORDER = [
    "SeasonalNaive",
    "Ridge",
    "ETS",
    "XGBoost",
    "LightGBM",
    "CatBoost",
    "TorchMLP",
]

ENSEMBLE_ORDER = [
    "MeanEnsemble",
    "WeightedEnsemble",
    "AdaptiveRegimeWeighted",
    "AdaptiveRegimeBest",
    "AdaptiveLeadRegimeWeighted",
    "AdaptiveLeadRegimeBest",
]

HORIZON_ORDER = ["24h", "7d", "1m"]

HORIZON_LABELS = {
    "24h": "24 hours",
    "7d": "7 days",
    "1m": "1 month",
}

REGIME_LABELS = {
    "stable": "Stable",
    "transition": "Transition",
    "peak": "Peak",
    "__fallback__": "Fallback",
}

MODEL_DISPLAY_NAMES = {
    "SeasonalNaive": "Seasonal naive",
    "Ridge": "Ridge",
    "ETS": "ETS",
    "XGBoost": "XGBoost",
    "LightGBM": "LightGBM",
    "CatBoost": "CatBoost",
    "TorchMLP": "Torch MLP",
    "MeanEnsemble": "Mean ensemble",
    "WeightedEnsemble": "Weighted ensemble",
    "AdaptiveRegimeWeighted": "Adaptive weighted",
    "AdaptiveRegimeBest": "Adaptive best",
    "AdaptiveLeadRegimeWeighted": "Adaptive lead-weighted",
    "AdaptiveLeadRegimeBest": "Adaptive lead-best",
}

MODEL_COLORS = {
    "SeasonalNaive": "#8A8D91",
    "Ridge": "#8BA6B8",
    "ETS": "#6F8194",
    "XGBoost": "#4E6E81",
    "LightGBM": "#5F8A72",
    "CatBoost": "#9C6A4A",
    "TorchMLP": "#8A6A8F",
    "MeanEnsemble": "#B7B7B7",
    "WeightedEnsemble": "#B89B5E",
    "AdaptiveRegimeWeighted": "#8D717B",
    "AdaptiveRegimeBest": "#6E657F",
    "AdaptiveLeadRegimeWeighted": "#C07FA7",
    "AdaptiveLeadRegimeBest": "#7A7496",
}

MODEL_LINESTYLES = {
    "SeasonalNaive": "--",
    "Ridge": "-.",
    "ETS": "--",
    "XGBoost": "-",
    "LightGBM": "-",
    "CatBoost": "-",
    "TorchMLP": "-",
    "MeanEnsemble": ":",
    "WeightedEnsemble": "--",
    "AdaptiveRegimeWeighted": "-",
    "AdaptiveRegimeBest": "-.",
    "AdaptiveLeadRegimeWeighted": "-",
    "AdaptiveLeadRegimeBest": "--",
}

REGIME_COLORS = {
    "stable": "#CDD6DE",
    "transition": "#E1C29E",
    "peak": "#C98F8A",
}
