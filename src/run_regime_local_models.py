#!/usr/bin/env python
"""Compare a global regressor with regime-based local regressors."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score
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
REGIME_NAMES = ["low_blocked", "transition_low", "transition_mid", "transition_high", "conductive"]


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


class RegimeLocalModel:
    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.classifier = ExtraTreesClassifier(n_estimators=500, min_samples_leaf=2, n_jobs=-1, random_state=seed)
        self.global_model = ExtraTreesRegressor(n_estimators=500, min_samples_leaf=2, n_jobs=-1, random_state=seed)
        self.local_models: dict[int, Any] = {}

    def fit(self, x: np.ndarray, y: np.ndarray, regimes: np.ndarray) -> None:
        self.classifier.fit(x, regimes)
        self.global_model.fit(x, y)
        for regime_id in sorted(set(regimes.astype(int))):
            mask = regimes == regime_id
            model = ExtraTreesRegressor(n_estimators=500, min_samples_leaf=1, n_jobs=-1, random_state=self.seed + regime_id)
            model.fit(x[mask], y[mask])
            self.local_models[int(regime_id)] = model

    def predict(self, x: np.ndarray, true_regimes: np.ndarray) -> dict[str, np.ndarray]:
        pred_regimes = self.classifier.predict(x).astype(int)
        global_pred = self.global_model.predict(x)
        hard_local = np.empty(len(x), dtype=float)
        oracle_local = np.empty(len(x), dtype=float)
        for i in range(len(x)):
            hard_model = self.local_models.get(int(pred_regimes[i]), self.global_model)
            oracle_model = self.local_models.get(int(true_regimes[i]), self.global_model)
            hard_local[i] = float(hard_model.predict(x[i : i + 1])[0])
            oracle_local[i] = float(oracle_model.predict(x[i : i + 1])[0])
        return {
            "pred_regime": pred_regimes,
            "global": global_pred,
            "predicted_regime_local": hard_local,
            "true_regime_local": oracle_local,
        }


def run(args: argparse.Namespace) -> None:
    frame = pd.read_csv(args.data)
    features = feature_columns(frame)
    files = frame["file"].astype(str).tolist()
    x = frame[features].to_numpy(dtype=float)
    y = frame[args.target].to_numpy(dtype=float)
    regimes = frame["regime_id"].to_numpy(dtype=int)

    split_payload = json.loads(args.split.read_text(encoding="utf-8"))
    split = split_payload["split"]
    train_idx = indices_for(files, split["train"])
    subsets = {
        key: indices_for(files, value)
        for key, value in split.items()
        if key not in {"name", "description", "thresholds", "bins"} and isinstance(value, list)
    }

    model = RegimeLocalModel(seed=args.seed)
    model.fit(x[train_idx], y[train_idx], regimes[train_idx])
    args.out_dir.mkdir(parents=True, exist_ok=True)

    metrics: dict[str, Any] = {"target": args.target, "split": str(args.split), "subsets": {}}
    prediction_rows: list[dict[str, Any]] = []
    for subset_name, idx in subsets.items():
        payload = model.predict(x[idx], regimes[idx])
        metrics["subsets"][subset_name] = {
            "regime_classifier": {
                "accuracy": float(accuracy_score(regimes[idx], payload["pred_regime"])),
                "macro_f1": float(f1_score(regimes[idx], payload["pred_regime"], average="macro")),
            },
            "global": metric_dict(y[idx], payload["global"]),
            "predicted_regime_local": metric_dict(y[idx], payload["predicted_regime_local"]),
            "true_regime_local": metric_dict(y[idx], payload["true_regime_local"]),
        }
        for local_i, file_index in enumerate(idx):
            prediction_rows.append(
                {
                    "subset": subset_name,
                    "file": files[file_index],
                    "truth": f"{float(y[file_index]):.12g}",
                    "regime_truth": REGIME_NAMES[int(regimes[file_index])],
                    "regime_prediction": REGIME_NAMES[int(payload['pred_regime'][local_i])],
                    "global": f"{float(payload['global'][local_i]):.12g}",
                    "predicted_regime_local": f"{float(payload['predicted_regime_local'][local_i]):.12g}",
                    "true_regime_local": f"{float(payload['true_regime_local'][local_i]):.12g}",
                }
            )

    (args.out_dir / "regime_local_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    with (args.out_dir / "regime_local_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "subset",
                "file",
                "truth",
                "regime_truth",
                "regime_prediction",
                "global",
                "predicted_regime_local",
                "true_regime_local",
            ],
        )
        writer.writeheader()
        writer.writerows(prediction_rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed/regime_balanced_summary_features.csv"))
    parser.add_argument("--split", type=Path, default=Path("data/splits/stratified_seed_42.json"))
    parser.add_argument("--target", choices=["log10_k_eq", "log10_channeling"], default="log10_k_eq")
    parser.add_argument("--out-dir", type=Path, default=Path("_outputs/regime_local"))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
