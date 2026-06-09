#!/usr/bin/env python
"""Evaluate cumulative descriptor groups with Ridge regression."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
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


def classify_feature(name: str) -> str:
    if name.startswith("path_"):
        return "path_bottleneck"
    if name.startswith("component_") or name.startswith("hyd_"):
        return "hydraulic_connectivity"
    if name.startswith("bc_"):
        return "boundary_contact"
    return "geometry_topology"


def cumulative_groups(feature_names: list[str]) -> list[tuple[str, list[str]]]:
    groups = {
        "geometry_topology": [],
        "boundary_contact": [],
        "hydraulic_connectivity": [],
        "path_bottleneck": [],
    }
    for name in feature_names:
        groups[classify_feature(name)].append(name)
    geo = groups["geometry_topology"]
    bc = groups["boundary_contact"]
    hyd = groups["hydraulic_connectivity"]
    path = groups["path_bottleneck"]
    return [
        ("geometry_topology", geo),
        ("geometry_plus_boundary", geo + bc),
        ("geometry_boundary_hydraulic", geo + bc + hyd),
        ("full_boundary_conditioned_transport", geo + bc + hyd + path),
    ]


def indices_for(files: list[str], subset: list[str]) -> np.ndarray:
    lookup = {name: idx for idx, name in enumerate(files)}
    return np.asarray([lookup[name] for name in subset], dtype=int)


def run(args: argparse.Namespace) -> None:
    frame = pd.read_csv(args.data)
    feature_names = [col for col in frame.columns if col not in METADATA_COLUMNS]
    files = frame["file"].astype(str).tolist()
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
    rows = []
    for group_name, columns in cumulative_groups(feature_names):
        x = frame[columns].to_numpy(dtype=float)
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        model.fit(x[train_idx], y[train_idx])
        for subset_name, idx in subsets.items():
            pred = model.predict(x[idx])
            rows.append(
                {
                    "feature_set": group_name,
                    "subset": subset_name,
                    "feature_count": len(columns),
                    **metric_dict(y[idx], pred),
                }
            )

    with (args.out_dir / "feature_group_comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["feature_set", "subset", "feature_count", "n", "r2", "rmse", "mae", "bias"],
        )
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed/regime_balanced_summary_features.csv"))
    parser.add_argument("--split", type=Path, default=Path("data/splits/stratified_seed_42.json"))
    parser.add_argument("--target", choices=["log10_k_eq", "log10_channeling"], default="log10_k_eq")
    parser.add_argument("--out-dir", type=Path, default=Path("_outputs/feature_groups"))
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
