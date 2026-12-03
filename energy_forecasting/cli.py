from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from energy_forecasting.analysis_tables import (
    add_lead_buckets,
    build_key_results_table,
    compute_adaptive_gain_vs_best_base,
    compute_model_ranks,
    compute_relative_gain,
    select_presentation_models,
    summarize_best_models,
    summarize_by_lead_day,
    summarize_by_lead_day_and_regime,
    summarize_by_lead_hour,
    summarize_regime_share,
)
from energy_forecasting.audit import run_methodology_audit
from energy_forecasting.backtesting import run_backtest
from energy_forecasting.config import (
    BASE_MODEL_ORDER,
    HORIZON_LABELS,
    MODEL_DISPLAY_NAMES,
    REGIME_LABELS,
    ExperimentConfig,
)
from energy_forecasting.data_utils import (
    describe_dataset,
    load_dataset,
    split_boundaries,
)
from energy_forecasting.ensemble import build_all_ensembles
from energy_forecasting.feature_engineering import FeatureSpec, build_feature_frame
from energy_forecasting.gpu_utils import describe_runtime
from energy_forecasting.intervals import (
    apply_prediction_intervals,
    build_interval_calibration_map,
    summarize_interval_coverage,
)
from energy_forecasting.metrics import summarize_predictions
from energy_forecasting.model_insights import collect_tree_feature_importance
from energy_forecasting.models.factory import instantiate_models
from energy_forecasting.plotting import (
    plot_adaptive_gain_map,
    plot_feature_importance,
    plot_forecast_examples,
    plot_horizon_profiles,
    plot_interval_overview,
    plot_leadtime_comparison,
    plot_load_patterns,
    plot_metrics_heatmaps,
    plot_model_ranks,
    plot_overview,
    plot_regime_distribution,
    plot_regime_heatmap,
    plot_regime_sample,
    plot_regime_winner_map,
    plot_relative_gain,
    set_plot_style,
)
from energy_forecasting.regime_segmentation import RegimeSegmenter

try:
    import torch
except Exception:
    torch = None

PROFILE_MODELS = {
    "fast": ["SeasonalNaive", "XGBoost", "CatBoost"],
    "quality": ["SeasonalNaive", "ETS", "XGBoost", "LightGBM", "CatBoost"],
    "final": ["SeasonalNaive", "ETS", "XGBoost", "LightGBM", "CatBoost"],
}

FAST_TEST_MAX_ORIGINS = 3
FAST_TEST_EPOCHS = 3
FAST_TEST_XGB_ESTIMATORS = 60
FAST_TEST_CATBOOST_ITERATIONS = 60


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the adaptive electricity-load forecasting experiment."
    )
    parser.add_argument("--profile", choices=sorted(PROFILE_MODELS), default="quality")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=BASE_MODEL_ORDER,
        help="Override selected base models.",
    )
    parser.add_argument("--data-path", type=str, help="Path to the input dataset.")
    parser.add_argument(
        "--output-dir", type=str, help="Directory for figures and tables."
    )
    parser.add_argument(
        "--max-origins",
        type=int,
        help="Limit the number of forecast origins per horizon.",
    )
    parser.add_argument(
        "--interval-calibration-start",
        default="2021-01-01 00:00:00",
        help="Start of the held-out interval-calibration period within validation.",
    )
    parser.add_argument(
        "--holiday-country",
        type=str,
        help="Country code for holiday features, for example RU.",
    )
    parser.add_argument(
        "--disable-temperature",
        action="store_true",
        help="Disable temperature as an exogenous input.",
    )
    parser.add_argument(
        "--include-torch",
        action="store_true",
        help="Include TorchMLP when torch is available.",
    )
    parser.add_argument(
        "--extended-figures",
        action="store_true",
        help="Generate the full extended figure set.",
    )
    parser.add_argument(
        "--keep-figures",
        action="store_true",
        help="Do not clear existing figures before the run.",
    )
    parser.add_argument(
        "--keep-tables",
        action="store_true",
        help="Do not clear existing tables before the run.",
    )
    parser.add_argument(
        "--keep-debug-tables",
        action="store_true",
        help="Keep raw prediction and debug tables in the output folder.",
    )
    parser.add_argument(
        "--keep-temp-artifacts", action="store_true", help=argparse.SUPPRESS
    )
    args = parser.parse_args()
    if args.max_origins is not None and args.max_origins < 2:
        parser.error("--max-origins must be at least 2 for separate weight fitting and interval calibration.")
    return args


def resolve_selected_models(args: argparse.Namespace) -> list[str]:
    selected_models = list(args.models or PROFILE_MODELS[args.profile])
    if args.include_torch and "TorchMLP" not in selected_models:
        selected_models.append("TorchMLP")

    filtered = [name for name in selected_models if name in BASE_MODEL_ORDER]
    if filtered:
        return filtered

    return PROFILE_MODELS["quality"].copy()


def build_config(args: argparse.Namespace) -> ExperimentConfig:
    cfg = ExperimentConfig()
    if args.data_path:
        cfg.data_path = Path(args.data_path)
    if args.output_dir:
        cfg.output_dir = Path(args.output_dir)
    if (
        cfg.output_dir.exists()
        and any(cfg.output_dir.iterdir())
        and not (args.keep_tables or args.keep_figures)
    ):
        cfg.output_dir = cfg.output_dir / (
            "run_" + datetime.now().strftime("%Y%m%d_%H%M%S")
        )
    cfg.use_temperature = not args.disable_temperature
    if args.holiday_country is not None:
        cfg.holiday_country = args.holiday_country or None
    cfg.max_origins_per_horizon = args.max_origins

    if args.profile == "fast":
        cfg.max_origins_per_horizon = (
            args.max_origins if args.max_origins is not None else FAST_TEST_MAX_ORIGINS
        )
        cfg.xgb_params["n_estimators"] = FAST_TEST_XGB_ESTIMATORS
        cfg.xgb_params["max_depth"] = 6
        cfg.lightgbm_params["n_estimators"] = FAST_TEST_XGB_ESTIMATORS
        cfg.lightgbm_params["num_leaves"] = 63
        cfg.catboost_params["iterations"] = FAST_TEST_CATBOOST_ITERATIONS
        cfg.catboost_params["depth"] = 6
        cfg.torch_params["hidden_dims"] = (128, 64)
        cfg.torch_params["max_epochs"] = FAST_TEST_EPOCHS
        cfg.torch_params["batch_size"] = 2048
    elif args.profile == "final":
        cfg.max_origins_per_horizon = args.max_origins
        cfg.xgb_params.update(
            {
                "n_estimators": 900,
                "learning_rate": 0.04,
                "max_depth": 8,
                "subsample": 0.9,
                "colsample_bytree": 0.85,
            }
        )
        cfg.lightgbm_params.update(
            {
                "n_estimators": 1200,
                "learning_rate": 0.035,
                "num_leaves": 127,
                "subsample": 0.9,
                "colsample_bytree": 0.9,
                "min_child_samples": 35,
            }
        )
        cfg.catboost_params.update(
            {
                "iterations": 1200,
                "learning_rate": 0.04,
                "depth": 8,
                "subsample": 0.9,
            }
        )
        cfg.torch_params.update(
            {
                "hidden_dims": (512, 256, 128),
                "dropout": 0.12,
                "batch_size": 768,
                "max_epochs": 120,
                "patience": 12,
                "learning_rate": 8e-4,
            }
        )
        cfg.figure_dpi = 200

    return cfg


def save_frame(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def add_display_columns(frame: pd.DataFrame) -> pd.DataFrame:
    display = frame.copy()
    if "horizon_name" in display.columns:
        display["horizon_label"] = (
            display["horizon_name"].map(HORIZON_LABELS).fillna(display["horizon_name"])
        )
    if "model" in display.columns:
        display["model_label"] = (
            display["model"].map(MODEL_DISPLAY_NAMES).fillna(display["model"])
        )
    if "issue_regime" in display.columns:
        display["issue_regime_label"] = (
            display["issue_regime"].map(REGIME_LABELS).fillna(display["issue_regime"])
        )
    if "target_regime" in display.columns:
        display["target_regime_label"] = (
            display["target_regime"].map(REGIME_LABELS).fillna(display["target_regime"])
        )
    if "regime" in display.columns:
        display["regime_label"] = (
            display["regime"].map(REGIME_LABELS).fillna(display["regime"])
        )
    return display


def clear_output_figures(output_dir: Path) -> None:
    figures_dir = output_dir / "figures"
    if figures_dir.exists():
        for item in figures_dir.iterdir():
            if item.is_file():
                item.unlink()


def clear_output_tables(output_dir: Path) -> None:
    tables_dir = output_dir / "tables"
    if tables_dir.exists():
        for item in tables_dir.iterdir():
            if item.is_file():
                item.unlink()


def build_training_setup_table(cfg: ExperimentConfig) -> pd.DataFrame:
    rows = [
        {
            "model": "SeasonalNaive",
            "training_type": "Analytical baseline",
            "max_epochs_or_iterations": np.nan,
            "early_stopping": "No",
            "notes": "Repeats the seasonal pattern with weekly seasonality.",
        },
        {
            "model": "ETS",
            "training_type": "Statistical exponential smoothing",
            "max_epochs_or_iterations": np.nan,
            "early_stopping": "No",
            "notes": "Refit analytically on the recent history window for each forecast.",
        },
        {
            "model": "XGBoost",
            "training_type": "Gradient boosting",
            "max_epochs_or_iterations": cfg.xgb_params.get("n_estimators"),
            "early_stopping": "No",
            "notes": "Fixed number of boosting rounds; GPU is used when available unless CPU is forced.",
        },
        {
            "model": "LightGBM",
            "training_type": "Gradient boosting",
            "max_epochs_or_iterations": cfg.lightgbm_params.get("n_estimators"),
            "early_stopping": "No",
            "notes": "Fixed number of boosting rounds; GPU is used when available unless CPU is forced.",
        },
        {
            "model": "CatBoost",
            "training_type": "Gradient boosting",
            "max_epochs_or_iterations": cfg.catboost_params.get("iterations"),
            "early_stopping": "No",
            "notes": "Fixed number of boosting rounds; GPU is used when available unless CPU is forced.",
        },
        {
            "model": "TorchMLP",
            "training_type": "Feed-forward neural network",
            "max_epochs_or_iterations": cfg.torch_params.get("max_epochs"),
            "early_stopping": f"Yes, patience {cfg.torch_params.get('patience', 0)} epochs",
            "notes": "Optional model, enabled only when --include-torch is requested; uses CUDA mixed precision when available.",
        },
    ]
    return pd.DataFrame(rows)


def fit_and_backtest_phase(
    phase_name: str,
    fit_end: pd.Timestamp,
    eval_start: pd.Timestamp,
    eval_end: pd.Timestamp,
    full_df: pd.DataFrame,
    model_frame: pd.DataFrame,
    feature_columns: list[str],
    feature_spec: FeatureSpec,
    cfg: ExperimentConfig,
    selected_models: list[str],
) -> pd.DataFrame:
    fit_frame = model_frame.loc[model_frame["timestamp"] <= fit_end].copy()
    predictions: list[pd.DataFrame] = []

    for model in instantiate_models(selected_models, feature_spec, cfg):
        model.fit(fit_frame, feature_columns)
        for horizon_name, horizon_hours in cfg.horizons.items():
            split_predictions = run_backtest(
                model=model,
                full_df=full_df,
                split_name=phase_name,
                eval_start=eval_start,
                eval_end=eval_end,
                horizon_name=horizon_name,
                horizon_hours=horizon_hours,
                stride_hours=cfg.strides[horizon_name],
                use_temperature=cfg.use_temperature,
                max_origins=cfg.max_origins_per_horizon,
            )
            predictions.append(split_predictions)

    return pd.concat(predictions, ignore_index=True)


def main() -> None:
    args = parse_args()
    cfg = build_config(args)
    selected_models = resolve_selected_models(args)

    np.random.seed(cfg.random_seed)
    if torch is not None:
        torch.manual_seed(cfg.random_seed)

    print("Starting experiment...")
    print(f"Profile: {args.profile}")
    print(f"Models: {', '.join(selected_models)}")
    print(f"Compute backend: {describe_runtime()}")
    print(f"Use temperature: {cfg.use_temperature}")
    print(f"Holiday country: {cfg.holiday_country}")
    print(f"Max origins: {cfg.max_origins_per_horizon}")
    print(f"Data path: {cfg.data_path}")
    print(f"Output dir: {cfg.output_dir}")

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    (cfg.output_dir / "figures").mkdir(parents=True, exist_ok=True)
    (cfg.output_dir / "tables").mkdir(parents=True, exist_ok=True)
    if not args.keep_figures:
        clear_output_figures(cfg.output_dir)
    if not args.keep_tables:
        clear_output_tables(cfg.output_dir)

    print("Loading dataset...")
    data = load_dataset(cfg.data_path)
    boundaries = split_boundaries(
        data,
        train_end=cfg.train_end,
        valid_end=cfg.valid_end,
        test_end=cfg.test_end,
    )

    print("Segmenting time series into load regimes...")
    segmented = RegimeSegmenter().fit_transform(data, train_end=boundaries["train_end"])
    feature_spec = FeatureSpec(
        lag_hours=cfg.lag_hours,
        rolling_windows=cfg.rolling_windows,
        use_temperature=cfg.use_temperature,
        holiday_country=cfg.holiday_country,
    )
    model_frame, feature_columns = build_feature_frame(segmented, feature_spec)

    dataset_description = describe_dataset(segmented)
    training_setup = build_training_setup_table(cfg)
    audit_report = run_methodology_audit(data, boundaries, cfg)
    save_frame(
        dataset_description, cfg.output_dir / "tables" / "dataset_description.csv"
    )
    save_frame(training_setup, cfg.output_dir / "tables" / "training_setup.csv")
    save_frame(audit_report, cfg.output_dir / "tables" / "methodology_audit.csv")
    save_frame(
        segmented[["timestamp", "load", "temperature", "regime"]],
        cfg.output_dir / "tables" / "segmented_series.csv",
    )

    print("Running validation backtest...")
    validation_predictions = fit_and_backtest_phase(
        phase_name="validation",
        fit_end=boundaries["train_end"],
        eval_start=boundaries["valid_start"],
        eval_end=boundaries["valid_end"],
        full_df=segmented,
        model_frame=model_frame,
        feature_columns=feature_columns,
        feature_spec=feature_spec,
        cfg=cfg,
        selected_models=selected_models,
    )
    print("Running test backtest...")
    test_predictions = fit_and_backtest_phase(
        phase_name="test",
        # Weights and calibration were evaluated for models fitted on train.
        # Refitting on validation would change those models after calibration.
        fit_end=boundaries["train_end"],
        eval_start=boundaries["test_start"],
        eval_end=boundaries["test_end"],
        full_df=segmented,
        model_frame=model_frame,
        feature_columns=feature_columns,
        feature_spec=feature_spec,
        cfg=cfg,
        selected_models=selected_models,
    )

    print("Building ensembles, intervals and metrics...")
    calibration_start = pd.Timestamp(args.interval_calibration_start)
    weight_predictions = validation_predictions.loc[
        validation_predictions["target_timestamp"] < calibration_start
    ].copy()
    calibration_predictions = validation_predictions.loc[
        validation_predictions["origin_timestamp"] >= calibration_start
    ].copy()
    if weight_predictions.empty or calibration_predictions.empty:
        raise ValueError(
            "The validation interval must contain both weight-fitting and held-out calibration events."
        )
    validation_ensemble_predictions, _ = build_all_ensembles(
        weight_predictions, calibration_predictions
    )
    validation_predictions_all = pd.concat(
        [calibration_predictions, validation_ensemble_predictions], ignore_index=True
    )
    ensemble_predictions, ensemble_artifacts = build_all_ensembles(
        weight_predictions, test_predictions
    )
    test_predictions_all = pd.concat(
        [test_predictions, ensemble_predictions], ignore_index=True
    )
    interval_calibration_map = build_interval_calibration_map(
        validation_predictions_all
    )
    test_predictions_with_intervals = apply_prediction_intervals(
        test_predictions_all, interval_calibration_map
    )

    validation_metrics = summarize_predictions(
        validation_predictions_all, ["horizon_name", "model"]
    )
    test_metrics = summarize_predictions(
        test_predictions_all, ["horizon_name", "model"]
    )
    test_metrics_by_issue_regime = summarize_predictions(
        test_predictions_all,
        ["horizon_name", "issue_regime", "model"],
    )
    test_metrics_by_target_regime = summarize_predictions(
        test_predictions_all,
        ["horizon_name", "target_regime", "model"],
    )
    test_predictions_enriched = add_lead_buckets(test_predictions_all)
    lead_hour_metrics = summarize_by_lead_hour(test_predictions_all)
    lead_day_metrics = summarize_by_lead_day(test_predictions_all)
    lead_day_regime_metrics = summarize_by_lead_day_and_regime(test_predictions_all)
    overall_regime_share, yearly_regime_share = summarize_regime_share(segmented)
    gain_vs_baseline = compute_relative_gain(
        test_metrics, baseline_model="SeasonalNaive", metric_name="sMAPE"
    )
    model_ranks = compute_model_ranks(test_metrics, metric_name="sMAPE")
    key_results = build_key_results_table(
        test_metrics, gain_vs_baseline, metric_name="sMAPE"
    )
    best_by_issue_regime = summarize_best_models(
        test_metrics_by_issue_regime, ["horizon_name", "issue_regime"]
    )
    best_by_target_regime = summarize_best_models(
        test_metrics_by_target_regime, ["horizon_name", "target_regime"]
    )
    adaptive_gain_issue = compute_adaptive_gain_vs_best_base(
        test_metrics_by_issue_regime,
        ["horizon_name", "issue_regime"],
        metric_name="sMAPE",
    )
    adaptive_gain_target = compute_adaptive_gain_vs_best_base(
        test_metrics_by_target_regime,
        ["horizon_name", "target_regime"],
        metric_name="sMAPE",
    )
    interval_coverage_overall = summarize_interval_coverage(
        test_predictions_with_intervals,
        ["horizon_name", "model"],
    )
    interval_coverage_by_issue_regime = summarize_interval_coverage(
        test_predictions_with_intervals,
        ["horizon_name", "issue_regime", "model"],
    )
    importance_fit_frame = model_frame.loc[
        model_frame["timestamp"] <= boundaries["train_end"]
    ].copy()
    per_model_importance, consensus_importance = collect_tree_feature_importance(
        importance_fit_frame,
        feature_columns,
        feature_spec,
        cfg,
    )

    save_frame(
        add_display_columns(test_metrics),
        cfg.output_dir / "tables" / "test_metrics_overall.csv",
    )
    save_frame(
        add_display_columns(test_metrics_by_issue_regime),
        cfg.output_dir / "tables" / "test_metrics_by_issue_regime.csv",
    )
    save_frame(
        add_display_columns(test_metrics_by_target_regime),
        cfg.output_dir / "tables" / "test_metrics_by_target_regime.csv",
    )
    save_frame(
        add_display_columns(interval_coverage_overall),
        cfg.output_dir / "tables" / "interval_coverage_overall.csv",
    )
    save_frame(
        add_display_columns(interval_coverage_by_issue_regime),
        cfg.output_dir / "tables" / "interval_coverage_by_issue_regime.csv",
    )
    save_frame(
        add_display_columns(overall_regime_share),
        cfg.output_dir / "tables" / "regime_share_overall.csv",
    )
    save_frame(
        add_display_columns(yearly_regime_share),
        cfg.output_dir / "tables" / "regime_share_yearly.csv",
    )
    save_frame(
        add_display_columns(gain_vs_baseline),
        cfg.output_dir / "tables" / "gain_vs_baseline.csv",
    )
    save_frame(
        add_display_columns(key_results),
        cfg.output_dir / "tables" / "key_results_overall.csv",
    )
    save_frame(
        add_display_columns(best_by_issue_regime),
        cfg.output_dir / "tables" / "best_models_by_issue_regime.csv",
    )
    save_frame(
        add_display_columns(best_by_target_regime),
        cfg.output_dir / "tables" / "best_models_by_target_regime.csv",
    )
    save_frame(
        add_display_columns(adaptive_gain_issue),
        cfg.output_dir / "tables" / "adaptive_gain_by_issue_regime.csv",
    )
    save_frame(
        add_display_columns(adaptive_gain_target),
        cfg.output_dir / "tables" / "adaptive_gain_by_target_regime.csv",
    )
    save_frame(
        per_model_importance,
        cfg.output_dir / "tables" / "feature_importance_by_model.csv",
    )
    save_frame(
        consensus_importance,
        cfg.output_dir / "tables" / "feature_importance_consensus.csv",
    )
    # These are scientific results, not disposable debug information.
    save_frame(
        validation_predictions,
        cfg.output_dir / "tables" / "validation_predictions_base.csv",
    )
    save_frame(
        test_predictions, cfg.output_dir / "tables" / "test_predictions_base.csv"
    )
    save_frame(
        test_predictions_all, cfg.output_dir / "tables" / "test_predictions_all.csv"
    )
    for name, artifact in ensemble_artifacts.items():
        save_frame(artifact, cfg.output_dir / "tables" / f"{name}.csv")
    versions = {
        name: importlib.metadata.version(name)
        for name in [
            "numpy",
            "pandas",
            "xgboost",
            "lightgbm",
            "catboost",
            "statsmodels",
        ]
    }
    manifest = {
        "config": asdict(cfg),
        "models": selected_models,
        "versions": versions,
        "interval_calibration_start": str(calibration_start),
        "data_sha256": hashlib.sha256(cfg.data_path.read_bytes()).hexdigest(),
        "training_policy": "Fixed training cutoff for validation and test",
    }
    (cfg.output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )
    if args.keep_debug_tables:
        save_frame(
            add_display_columns(validation_metrics),
            cfg.output_dir / "tables" / "validation_metrics_overall.csv",
        )
        save_frame(
            validation_predictions_all,
            cfg.output_dir / "tables" / "validation_predictions_all.csv",
        )
        save_frame(
            test_predictions_with_intervals,
            cfg.output_dir / "tables" / "test_predictions_with_intervals.csv",
        )
        save_frame(
            test_predictions_enriched,
            cfg.output_dir / "tables" / "test_predictions_enriched.csv",
        )
        save_frame(
            interval_calibration_map,
            cfg.output_dir / "tables" / "interval_calibration_map.csv",
        )
        save_frame(
            add_display_columns(lead_hour_metrics),
            cfg.output_dir / "tables" / "lead_hour_metrics.csv",
        )
        save_frame(
            add_display_columns(lead_day_metrics),
            cfg.output_dir / "tables" / "lead_day_metrics.csv",
        )
        save_frame(
            add_display_columns(lead_day_regime_metrics),
            cfg.output_dir / "tables" / "lead_day_regime_metrics.csv",
        )
        save_frame(
            add_display_columns(model_ranks),
            cfg.output_dir / "tables" / "model_ranks.csv",
        )

    print("Generating figures...")
    set_plot_style()
    presentation_models = select_presentation_models(test_metrics)
    plot_overview(segmented, cfg.output_dir, cfg.figure_dpi, cfg.figure_formats)
    plot_regime_sample(
        segmented,
        cfg.output_dir,
        cfg.regime_window_for_examples,
        cfg.figure_dpi,
        cfg.figure_formats,
    )
    plot_metrics_heatmaps(
        test_metrics,
        cfg.output_dir,
        presentation_models,
        cfg.figure_dpi,
        cfg.figure_formats,
    )
    plot_regime_winner_map(
        test_metrics_by_target_regime,
        cfg.output_dir,
        cfg.figure_dpi,
        cfg.figure_formats,
    )
    plot_relative_gain(
        gain_vs_baseline,
        cfg.output_dir,
        presentation_models,
        cfg.figure_dpi,
        cfg.figure_formats,
    )
    if args.extended_figures:
        plot_load_patterns(
            segmented, cfg.output_dir, cfg.figure_dpi, cfg.figure_formats
        )
        plot_regime_distribution(
            yearly_regime_share, cfg.output_dir, cfg.figure_dpi, cfg.figure_formats
        )
        plot_leadtime_comparison(
            lead_hour_metrics,
            lead_day_metrics,
            cfg.output_dir,
            presentation_models,
            cfg.figure_dpi,
            cfg.figure_formats,
        )
        plot_model_ranks(
            model_ranks,
            cfg.output_dir,
            presentation_models,
            cfg.figure_dpi,
            cfg.figure_formats,
        )
        plot_horizon_profiles(
            lead_hour_metrics,
            lead_day_metrics,
            cfg.output_dir,
            presentation_models,
            cfg.figure_dpi,
            cfg.figure_formats,
        )
        regime_heatmap_frame = test_metrics_by_issue_regime.copy()
        regime_axis_label = "Issue-time regime"
        if regime_heatmap_frame["issue_regime"].nunique() < 2:
            regime_heatmap_frame = test_metrics_by_target_regime.rename(
                columns={"target_regime": "issue_regime"}
            ).copy()
            regime_axis_label = "Target regime"
        plot_regime_heatmap(
            regime_heatmap_frame,
            cfg.output_dir,
            presentation_models,
            cfg.figure_dpi,
            cfg.figure_formats,
            regime_axis_label=regime_axis_label,
        )
    plot_forecast_examples(
        test_predictions_all,
        test_metrics,
        cfg.output_dir,
        cfg.figure_dpi,
        cfg.figure_formats,
    )
    plot_interval_overview(
        test_predictions_with_intervals,
        test_metrics,
        interval_coverage_overall,
        cfg.output_dir,
        cfg.figure_dpi,
        cfg.figure_formats,
    )
    plot_adaptive_gain_map(
        adaptive_gain_issue,
        adaptive_gain_target,
        cfg.output_dir,
        cfg.figure_dpi,
        cfg.figure_formats,
    )
    plot_feature_importance(
        consensus_importance,
        per_model_importance,
        cfg.output_dir,
        cfg.figure_dpi,
        cfg.figure_formats,
    )

    best_models = (
        test_metrics.sort_values(["horizon_name", "sMAPE"])
        .groupby("horizon_name")
        .head(1)
    )
    best_models_display = add_display_columns(best_models)
    print("Completed experiment.")
    print(f"Results saved to: {cfg.output_dir}")
    print("Methodology audit:")
    print(audit_report[["check", "status"]].to_string(index=False))
    print("Best models by horizon (test, sMAPE):")
    print(
        best_models_display[["horizon_label", "model_label", "MAE", "sMAPE"]].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
