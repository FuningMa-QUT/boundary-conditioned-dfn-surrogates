#!/usr/bin/env python
"""Run summary-feature permeability surrogate models on the public feature table."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


METADATA_COLUMNS = {
    "file",
    "sample_id",
    "regime_id",
    "regime_name",
    "log10_k_eq",
    "log10_channeling",
}


def metric_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "n": int(len(y_true)),
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan"),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "bias": float(np.mean(y_pred - y_true)),
    }


def feature_columns(frame: pd.DataFrame) -> list[str]:
    return [col for col in frame.columns if col not in METADATA_COLUMNS]


def indices_for(files: list[str], subset: list[str]) -> np.ndarray:
    lookup = {name: idx for idx, name in enumerate(files)}
    return np.asarray([lookup[name] for name in subset], dtype=int)


def build_models(seed: int) -> dict[str, Any]:
    return {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "extra_trees": ExtraTreesRegressor(n_estimators=400, min_samples_leaf=2, n_jobs=-1, random_state=seed),
        "random_forest": RandomForestRegressor(n_estimators=400, min_samples_leaf=2, n_jobs=-1, random_state=seed),
        "hist_gradient_boosting": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.04, random_state=seed),
    }


def run(args: argparse.Namespace) -> None:
    frame = pd.read_csv(args.data)
    features = feature_columns(frame)
    files = frame["file"].astype(str).tolist()
    x = frame[features].to_numpy(dtype=float)
    y = frame[args.target].to_numpy(dtype=float)

    split_payload = json.loads(args.split.read_text(encoding="utf-8"))
    split = split_payload["split"]
    train_idx = indices_for(files, split["train"])
    subsets = {
        key: indices_for(files, value)
        for key, value in split.items()
        if key not in {"name", "description", "thresholds", "bins"} and isinstance(value, list)
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics: dict[str, Any] = {
        "target": args.target,
        "data": str(args.data),
        "split": str(args.split),
        "feature_count": len(features),
        "models": {},
    }
    prediction_rows: list[dict[str, Any]] = []

    for name, model in build_models(args.seed).items():
        model.fit(x[train_idx], y[train_idx])
        metrics["models"][name] = {"subsets": {}}
        for subset_name, idx in subsets.items():
            pred = model.predict(x[idx])
            metrics["models"][name]["subsets"][subset_name] = metric_dict(y[idx], pred)
            for file_name, truth, prediction in zip(np.asarray(files)[idx], y[idx], pred):
                prediction_rows.append(
                    {
                        "model": name,
                        "subset": subset_name,
                        "file": file_name,
                        "truth": f"{truth:.12g}",
                        "prediction": f"{float(prediction):.12g}",
                        "error": f"{float(prediction - truth):.12g}",
                    }
                )

    (args.out_dir / "summary_model_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    with (args.out_dir / "summary_model_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["model", "subset", "file", "truth", "prediction", "error"])
        writer.writeheader()
        writer.writerows(prediction_rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed/regime_balanced_summary_features.csv"))
    parser.add_argument("--split", type=Path, default=Path("data/splits/stratified_seed_42.json"))
    parser.add_argument("--target", choices=["log10_k_eq", "log10_channeling"], default="log10_k_eq")
    parser.add_argument("--out-dir", type=Path, default=Path("_outputs/summary_models"))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
