"""Reproducible fixed-model experiment with complete prediction exports.

The original outputs remain untouched. Each model is trained once on 2012–2019;
its validation and test forecasts share that fitted model. Weights use 2020–2021.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import pandas as pd

from energy_forecasting.article_ensembles import build_article_ensembles
from energy_forecasting.backtesting import run_backtest
from energy_forecasting.config import ExperimentConfig
from energy_forecasting.data_utils import (
    describe_dataset,
    load_dataset,
    split_boundaries,
)
from energy_forecasting.feature_engineering import FeatureSpec, build_feature_frame
from energy_forecasting.metrics import summarize_predictions
from energy_forecasting.models.factory import instantiate_models
from energy_forecasting.regime_segmentation import RegimeSegmenter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--data-path", type=Path, help="Path to the input Excel dataset."
    )
    parser.add_argument("--max-origins", type=int)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = ExperimentConfig()
    cfg.output_dir = args.output_dir.resolve()
    if args.data_path is not None:
        cfg.data_path = args.data_path.resolve()
    cfg.max_origins_per_horizon = args.max_origins
    cfg.xgb_params["n_jobs"] = 4
    cfg.lightgbm_params["n_jobs"] = 4
    cfg.catboost_params["thread_count"] = 4
    cfg.lightgbm_params["subsample_freq"] = 1
    if args.smoke:
        cfg.xgb_params["n_estimators"] = 30
        cfg.lightgbm_params["n_estimators"] = 30
        cfg.catboost_params["iterations"] = 30
        cfg.max_origins_per_horizon = args.max_origins or 2
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    names = ["SeasonalNaive", "XGBoost", "LightGBM", "CatBoost"]
    source_hash = hashlib.sha256(cfg.data_path.read_bytes()).hexdigest()
    code_paths = [
        Path(__file__).resolve(),
        *(PROJECT / "energy_forecasting").rglob("*.py"),
    ]
    code_hashes = {
        path.relative_to(PROJECT).as_posix(): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in sorted(code_paths)
    }
    signature = hashlib.sha256(
        json.dumps(
            {"config": asdict(cfg), "code": code_hashes, "data": source_hash},
            default=str,
            sort_keys=True,
        ).encode()
    ).hexdigest()
    print("Loading data and causal features", flush=True)
    data = load_dataset(cfg.data_path)
    bounds = split_boundaries(data, cfg.train_end, cfg.valid_end, cfg.test_end)
    segmenter = RegimeSegmenter()
    segmented = segmenter.fit_transform(data, bounds["train_end"])
    spec = FeatureSpec(
        cfg.lag_hours, cfg.rolling_windows, cfg.use_temperature, cfg.holiday_country
    )
    model_frame, columns = build_feature_frame(segmented, spec)
    train = model_frame.loc[model_frame.timestamp <= bounds["train_end"]]
    raw = {"validation": [], "test": []}
    start = time.perf_counter()
    for model in instantiate_models(names, spec, cfg):
        cache = cfg.output_dir / (model.name + "_base.csv.gz")
        key = cfg.output_dir / (model.name + "_signature.txt")
        if cache.exists() and key.exists() and key.read_text() == signature:
            frame = pd.read_csv(
                cache,
                parse_dates=["origin_timestamp", "issue_time", "target_timestamp"],
            )
            print(model.name, "loaded from verified checkpoint", flush=True)
        else:
            print(model.name, "fitting on train only", flush=True)
            model.fit(train, columns)
            frames = []
            for split in raw:
                for horizon, hours in cfg.horizons.items():
                    print(model.name, split, horizon, "forecasting", flush=True)
                    frames.append(
                        run_backtest(
                            model,
                            segmented,
                            split,
                            bounds["valid_start"]
                            if split == "validation"
                            else bounds["test_start"],
                            bounds["valid_end"]
                            if split == "validation"
                            else bounds["test_end"],
                            horizon,
                            hours,
                            cfg.strides[horizon],
                            cfg.use_temperature,
                            cfg.max_origins_per_horizon,
                        )
                    )
            frame = pd.concat(frames, ignore_index=True)
            frame.to_csv(cache, index=False, compression="gzip")
            key.write_text(signature)
        for split in raw:
            raw[split].append(frame.loc[frame.split == split])
        print(
            model.name,
            "complete",
            round(time.perf_counter() - start, 1),
            "seconds",
            flush=True,
        )
    validation = pd.concat(raw["validation"], ignore_index=True)
    test = pd.concat(raw["test"], ignore_index=True)
    print("Estimating context weights and static MAE benchmark", flush=True)
    ensembles, artifacts = build_article_ensembles(validation, test)
    combined = pd.concat([test, ensembles], ignore_index=True)
    combined.to_csv(
        cfg.output_dir / "test_predictions_all.csv.gz", index=False, compression="gzip"
    )
    summarize_predictions(combined, ["horizon_name", "model"]).to_csv(
        cfg.output_dir / "metrics_overall.csv", index=False
    )
    summarize_predictions(combined, ["horizon_name", "model", "lead_hours"]).to_csv(
        cfg.output_dir / "metrics_by_lead.csv", index=False
    )
    summarize_predictions(combined, ["horizon_name", "model", "issue_regime"]).to_csv(
        cfg.output_dir / "metrics_by_regime.csv", index=False
    )
    for name, frame in artifacts.items():
        frame.to_csv(cfg.output_dir / (name + "_weights.csv"), index=False)
    describe_dataset(data).to_csv(
        cfg.output_dir / "dataset_description.csv", index=False
    )
    manifest = {
        "created": datetime.now().isoformat(),
        "signature": signature,
        "config": asdict(cfg),
        "models": names,
        "data_sha256": source_hash,
        "code_sha256": code_hashes,
        "regime_thresholds": asdict(segmenter.thresholds),
        "feature_columns": columns,
        "feature_count": len(columns),
        "training_rows": len(train),
        "smoke_test": args.smoke,
        "python": platform.python_version(),
        "versions": {
            p: importlib.metadata.version(p)
            for p in [
                "numpy",
                "pandas",
                "scipy",
                "scikit-learn",
                "xgboost",
                "lightgbm",
                "catboost",
                "holidays",
            ]
        },
        "origins": {
            split: frame.groupby("horizon_name").origin_timestamp.nunique().to_dict()
            for split, frame in [("validation", validation), ("test", test)]
        },
        "elapsed_seconds": time.perf_counter() - start,
    }
    (cfg.output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )
    print(
        "Completed",
        cfg.output_dir,
        "in",
        round(time.perf_counter() - start, 1),
        "seconds",
        flush=True,
    )


if __name__ == "__main__":
    main()
