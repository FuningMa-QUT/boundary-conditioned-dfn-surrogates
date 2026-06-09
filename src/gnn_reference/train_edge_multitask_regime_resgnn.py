#!/usr/bin/env python
"""Train an edge-aware multi-task regime ResGNN.

This variant keeps the same outputs as `train_multitask_regime_resgnn.py` but
adds hydraulic edge attributes computed from existing DFN JSON fields.
"""

from __future__ import annotations

import argparse
import csv
import heapq
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import BatchNorm, GATv2Conv, global_add_pool, global_max_pool, global_mean_pool

from train_multitask_regime_resgnn import (
    REGIME_NAMES,
    MultiTaskDFNDataset,
    class_weights,
    evaluate,
    regression_loss,
)
from train_resgnn import load_split, metric_dict, safe_float, set_seed


EDGE_FEATURE_NAMES = [
    "log10_t_mean",
    "log10_t_harmonic",
    "abs_log10_t_diff",
    "log10_conductance_proxy",
    "log10_resistance_proxy",
    "distance_norm",
    "abs_dx_norm",
    "abs_dy_norm",
    "abs_dz_norm",
    "log10_area_mean",
    "abs_log10_area_diff",
    "dip_abs_diff_norm",
    "dip_dir_alignment",
    "num_inter_mean_norm",
    "self_loop",
    "bc_contact_count_mean",
    "bc_source_endpoint",
    "bc_sink_endpoint",
    "bc_source_sink_edge",
    "component_source_sink_mean",
    "same_hydraulic_component",
]

EDGE_AGG_FEATURE_NAMES = [
    "edge_log10_t_harmonic_mean",
    "edge_log10_t_harmonic_min",
    "edge_log10_t_harmonic_std",
    "edge_log10_conductance_mean",
    "edge_log10_conductance_min",
    "edge_log10_conductance_std",
    "edge_log10_resistance_mean",
    "edge_log10_resistance_max",
    "edge_log10_resistance_std",
    "edge_distance_mean",
    "edge_distance_max",
    "edge_distance_std",
    "edge_abs_log10_t_diff_mean",
    "edge_abs_log10_t_diff_max",
    "edge_self_loop_fraction",
    "edge_bc_contact_count_mean",
    "edge_bc_source_endpoint_fraction",
    "edge_bc_sink_endpoint_fraction",
    "edge_bc_source_sink_edge_fraction",
    "edge_component_source_sink_mean",
    "edge_same_hydraulic_component_fraction",
]

PATH_FEATURE_NAMES = [
    "path_uses_true_boundary",
    "path_source_fraction",
    "path_sink_fraction",
    "path_has_source_sink",
    "path_has_reachable",
    "path_hops_norm",
    "path_log10_shortest_resistance",
    "path_log10_shortest_conductance",
    "path_log10_widest_conductance",
]

BOUNDARY_GRAPH_FEATURE_NAMES = [
    "bc_graph_contact_count_norm",
    "bc_graph_source_count_norm",
    "bc_graph_sink_count_norm",
    "bc_graph_source_length_norm",
    "bc_graph_sink_length_norm",
    "bc_graph_has_source",
    "bc_graph_has_sink",
    "bc_graph_has_source_sink",
    "hyd_component_count_norm",
    "hyd_source_sink_component_fraction",
    "hyd_largest_source_sink_component_fraction",
    "bc_node_source_fraction",
    "bc_node_sink_fraction",
    "hyd_node_source_sink_fraction",
]

EDGE_GRAPH_FEATURE_NAMES = EDGE_AGG_FEATURE_NAMES + PATH_FEATURE_NAMES


def log10_positive(value: float, floor: float = -12.0) -> float:
    return math.log10(value) if value > 0 else floor


def angle_alignment(deg_a: float, deg_b: float) -> float:
    diff = abs((deg_a - deg_b + 180.0) % 360.0 - 180.0)
    return math.cos(math.radians(diff))


def raw_node_values(node: dict[str, Any]) -> dict[str, Any]:
    pos = node.get("pos", [0.0, 0.0, 0.0])
    if not isinstance(pos, list) or len(pos) < 3:
        pos = [0.0, 0.0, 0.0]
    return {
        "area": max(safe_float(node.get("area"), 1e-12), 1e-12),
        "dip": safe_float(node.get("dip"), 0.0),
        "dip_dir": safe_float(node.get("dip_dir"), 0.0),
        "t_val": max(safe_float(node.get("t_val"), 1e-12), 1e-12),
        "num_inter": safe_float(node.get("num_inter"), 0.0),
        "pos": [safe_float(pos[0]), safe_float(pos[1]), safe_float(pos[2])],
        "bc_contact_count": safe_float(node.get("bc_contact_count"), 0.0),
        "bc_source": safe_float(node.get("bc_source"), 0.0),
        "bc_sink": safe_float(node.get("bc_sink"), 0.0),
        "bc_source_length": safe_float(node.get("bc_source_length"), 0.0),
        "bc_sink_length": safe_float(node.get("bc_sink_length"), 0.0),
        "component_id": safe_float(node.get("component_id"), -1.0),
        "component_source_sink": safe_float(node.get("component_source_sink"), 0.0),
    }


def hydraulic_edge_features(nodes: list[dict[str, Any]], edges: list[list[int]]) -> torch.Tensor:
    node_values = [raw_node_values(node) for node in nodes]
    rows: list[list[float]] = []
    n_nodes = len(node_values)
    for edge in edges:
        if not isinstance(edge, list) or len(edge) < 2:
            u = v = 0
        else:
            u, v = int(edge[0]), int(edge[1])
        if not (0 <= u < n_nodes) or not (0 <= v < n_nodes):
            u = v = 0
        a = node_values[u]
        b = node_values[v]

        t_a = float(a["t_val"])
        t_b = float(b["t_val"])
        t_mean = 0.5 * (t_a + t_b)
        t_harmonic = 2.0 * t_a * t_b / max(t_a + t_b, 1e-12)
        log_t_a = log10_positive(t_a)
        log_t_b = log10_positive(t_b)

        pos_a = a["pos"]
        pos_b = b["pos"]
        dx = float(pos_a[0]) - float(pos_b[0])
        dy = float(pos_a[1]) - float(pos_b[1])
        dz = float(pos_a[2]) - float(pos_b[2])
        distance = math.sqrt(dx * dx + dy * dy + dz * dz)
        distance_floor = max(distance, 1e-6)
        conductance_proxy = t_harmonic / distance_floor
        resistance_proxy = distance_floor / max(t_harmonic, 1e-12)

        area_a = float(a["area"])
        area_b = float(b["area"])
        area_mean = 0.5 * (area_a + area_b)
        log_area_a = log10_positive(area_a)
        log_area_b = log10_positive(area_b)
        dip_diff = abs(float(a["dip"]) - float(b["dip"])) / 90.0
        dip_dir_align = angle_alignment(float(a["dip_dir"]), float(b["dip_dir"]))
        num_inter_mean = 0.5 * (float(a["num_inter"]) + float(b["num_inter"])) / 20.0

        rows.append(
            [
                log10_positive(t_mean),
                log10_positive(t_harmonic),
                abs(log_t_a - log_t_b),
                log10_positive(conductance_proxy),
                log10_positive(resistance_proxy),
                distance / 20.0,
                abs(dx) / 20.0,
                abs(dy) / 20.0,
                abs(dz) / 20.0,
                log10_positive(area_mean),
                abs(log_area_a - log_area_b),
                dip_diff,
                dip_dir_align,
                num_inter_mean,
                float(u == v),
                0.5 * (float(a["bc_contact_count"]) + float(b["bc_contact_count"])),
                float(bool(a["bc_source"]) or bool(b["bc_source"])),
                float(bool(a["bc_sink"]) or bool(b["bc_sink"])),
                float((bool(a["bc_source"]) and bool(b["bc_sink"])) or (bool(a["bc_sink"]) and bool(b["bc_source"]))),
                0.5 * (float(a["component_source_sink"]) + float(b["component_source_sink"])),
                float(float(a["component_id"]) >= 0.0 and float(a["component_id"]) == float(b["component_id"])),
            ]
        )
    if not rows:
        return torch.empty((0, len(EDGE_FEATURE_NAMES)), dtype=torch.float)
    return torch.tensor(rows, dtype=torch.float)


def edge_graph_features(edge_attr: torch.Tensor) -> torch.Tensor:
    if edge_attr.numel() == 0:
        return torch.zeros((1, len(EDGE_AGG_FEATURE_NAMES)), dtype=torch.float)

    def col(index: int) -> torch.Tensor:
        return edge_attr[:, index]

    def std(values: torch.Tensor) -> torch.Tensor:
        if values.numel() <= 1:
            return torch.tensor(0.0, dtype=torch.float)
        return torch.std(values, unbiased=False)

    log_t_h = col(1)
    log_cond = col(3)
    log_res = col(4)
    dist = col(5)
    log_t_diff = col(2)
    self_loop = col(14)
    bc_contact_count = col(15)
    bc_source = col(16)
    bc_sink = col(17)
    bc_source_sink = col(18)
    component_source_sink = col(19)
    same_component = col(20)
    values = [
        torch.mean(log_t_h),
        torch.min(log_t_h),
        std(log_t_h),
        torch.mean(log_cond),
        torch.min(log_cond),
        std(log_cond),
        torch.mean(log_res),
        torch.max(log_res),
        std(log_res),
        torch.mean(dist),
        torch.max(dist),
        std(dist),
        torch.mean(log_t_diff),
        torch.max(log_t_diff),
        torch.mean(self_loop),
        torch.mean(bc_contact_count),
        torch.mean(bc_source),
        torch.mean(bc_sink),
        torch.mean(bc_source_sink),
        torch.mean(component_source_sink),
        torch.mean(same_component),
    ]
    return torch.stack(values).view(1, -1).to(dtype=torch.float)


def boundary_path_features(nodes: list[dict[str, Any]], edges: list[list[int]]) -> torch.Tensor:
    node_rows = [raw_node_values(node) for node in nodes if isinstance(node, dict)]
    n_nodes = len(node_rows)
    if n_nodes == 0:
        return torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 12.0, -12.0, -12.0]], dtype=torch.float)

    has_true_boundary = any(
        isinstance(node, dict) and ("bc_source" in node or "bc_sink" in node or "bc_contact_count" in node)
        for node in nodes
    )
    if has_true_boundary:
        sources = [idx for idx, node in enumerate(node_rows) if float(node["bc_source"]) > 0.0]
        sinks = {idx for idx, node in enumerate(node_rows) if float(node["bc_sink"]) > 0.0}
    else:
        sources = [idx for idx, node in enumerate(node_rows) if float(node["pos"][0]) <= -9.5]
        sinks = {idx for idx, node in enumerate(node_rows) if float(node["pos"][0]) >= 9.5}
    has_source_sink = float(bool(sources) and bool(sinks))
    adjacency: list[list[tuple[int, float, float]]] = [[] for _ in range(n_nodes)]

    for edge in edges:
        if not isinstance(edge, list) or len(edge) < 2:
            continue
        u, v = int(edge[0]), int(edge[1])
        if not (0 <= u < n_nodes and 0 <= v < n_nodes) or u == v:
            continue
        a, b = node_rows[u], node_rows[v]
        t_a, t_b = float(a["t_val"]), float(b["t_val"])
        t_h = 2.0 * t_a * t_b / max(t_a + t_b, 1e-12)
        pos_a, pos_b = a["pos"], b["pos"]
        dx = float(pos_a[0]) - float(pos_b[0])
        dy = float(pos_a[1]) - float(pos_b[1])
        dz = float(pos_a[2]) - float(pos_b[2])
        distance = max(math.sqrt(dx * dx + dy * dy + dz * dz), 1e-6)
        conductance = max(t_h / distance, 1e-12)
        resistance = distance / max(t_h, 1e-12)
        adjacency[u].append((v, resistance, conductance))
        adjacency[v].append((u, resistance, conductance))

    if not sources or not sinks:
        return torch.tensor(
            [
                [
                    float(has_true_boundary),
                    len(sources) / n_nodes,
                    len(sinks) / n_nodes,
                    has_source_sink,
                    0.0,
                    0.0,
                    12.0,
                    -12.0,
                    -12.0,
                ]
            ],
            dtype=torch.float,
        )

    # Unweighted multi-source BFS.
    from collections import deque

    hop_dist = [-1] * n_nodes
    queue: deque[int] = deque()
    for source in sources:
        hop_dist[source] = 0
        queue.append(source)
    min_hops = -1
    while queue:
        u = queue.popleft()
        if u in sinks:
            min_hops = hop_dist[u]
            break
        for v, _, _ in adjacency[u]:
            if hop_dist[v] < 0:
                hop_dist[v] = hop_dist[u] + 1
                queue.append(v)

    # Shortest hydraulic resistance path.
    dist = [float("inf")] * n_nodes
    heap: list[tuple[float, int]] = []
    for source in sources:
        dist[source] = 0.0
        heapq.heappush(heap, (0.0, source))
    shortest_resistance = float("inf")
    while heap:
        value, u = heapq.heappop(heap)
        if value != dist[u]:
            continue
        if u in sinks:
            shortest_resistance = value
            break
        for v, resistance, _ in adjacency[u]:
            new_value = value + resistance
            if new_value < dist[v]:
                dist[v] = new_value
                heapq.heappush(heap, (new_value, v))

    # Widest path: maximize the minimum edge conductance along the path.
    width = [0.0] * n_nodes
    width_heap: list[tuple[float, int]] = []
    for source in sources:
        width[source] = float("inf")
        heapq.heappush(width_heap, (-width[source], source))
    widest = 0.0
    while width_heap:
        neg_value, u = heapq.heappop(width_heap)
        value = -neg_value
        if value < width[u]:
            continue
        if u in sinks:
            widest = value
            break
        for v, _, conductance in adjacency[u]:
            new_width = min(value, conductance)
            if new_width > width[v]:
                width[v] = new_width
                heapq.heappush(width_heap, (-new_width, v))

    reachable = math.isfinite(shortest_resistance)
    if reachable:
        log_resistance = log10_positive(max(shortest_resistance, 1e-12))
        log_conductance = -log_resistance
    else:
        log_resistance = 12.0
        log_conductance = -12.0
    log_widest = log10_positive(widest) if widest > 0 else -12.0
    hops_norm = (min_hops / max(n_nodes, 1)) if min_hops >= 0 else 0.0
    return torch.tensor(
        [
            [
                float(has_true_boundary),
                len(sources) / n_nodes,
                len(sinks) / n_nodes,
                has_source_sink,
                float(reachable),
                hops_norm,
                log_resistance,
                log_conductance,
                log_widest,
            ]
        ],
        dtype=torch.float,
    )


def boundary_graph_features(graph: dict[str, Any], nodes: list[dict[str, Any]]) -> torch.Tensor:
    n_nodes = max(len(nodes), 1)
    summary = graph.get("boundary_contact_summary", {}) if isinstance(graph, dict) else {}
    role_counts = summary.get("role_counts", {}) if isinstance(summary, dict) else {}
    role_lengths = summary.get("role_lengths", {}) if isinstance(summary, dict) else {}
    components_payload = graph.get("hydraulic_components", {}) if isinstance(graph, dict) else {}
    components = components_payload.get("components", []) if isinstance(components_payload, dict) else []
    components = components if isinstance(components, list) else []

    source_count = safe_float(role_counts.get("source"), 0.0) if isinstance(role_counts, dict) else 0.0
    sink_count = safe_float(role_counts.get("sink"), 0.0) if isinstance(role_counts, dict) else 0.0
    contact_count = safe_float(summary.get("contact_count"), 0.0) if isinstance(summary, dict) else 0.0
    source_length = safe_float(role_lengths.get("source"), 0.0) if isinstance(role_lengths, dict) else 0.0
    sink_length = safe_float(role_lengths.get("sink"), 0.0) if isinstance(role_lengths, dict) else 0.0
    component_count = safe_float(components_payload.get("component_count"), 0.0) if isinstance(components_payload, dict) else 0.0
    source_sink_component_count = (
        safe_float(components_payload.get("source_sink_component_count"), 0.0)
        if isinstance(components_payload, dict)
        else 0.0
    )

    largest_source_sink_size = 0.0
    for component in components:
        if not isinstance(component, dict) or not bool(component.get("source_sink_connected", False)):
            continue
        largest_source_sink_size = max(largest_source_sink_size, safe_float(component.get("size"), 0.0))

    node_rows = [raw_node_values(node) for node in nodes if isinstance(node, dict)]
    node_source_fraction = sum(float(node["bc_source"]) > 0.0 for node in node_rows) / n_nodes
    node_sink_fraction = sum(float(node["bc_sink"]) > 0.0 for node in node_rows) / n_nodes
    node_source_sink_fraction = sum(float(node["component_source_sink"]) > 0.0 for node in node_rows) / n_nodes

    values = [
        contact_count / n_nodes,
        source_count / n_nodes,
        sink_count / n_nodes,
        source_length / 20.0,
        sink_length / 20.0,
        float(source_count > 0.0),
        float(sink_count > 0.0),
        float(source_count > 0.0 and sink_count > 0.0),
        component_count / n_nodes,
        source_sink_component_count / max(component_count, 1.0),
        largest_source_sink_size / n_nodes,
        node_source_fraction,
        node_sink_fraction,
        node_source_sink_fraction,
    ]
    return torch.tensor([values], dtype=torch.float)


class EdgeAwareMultiTaskDFNDataset(MultiTaskDFNDataset):
    def _load_data(self, idx: int) -> Data:
        data = super()._load_data(idx)
        raw = json.loads((self.data_dir / self.file_names[idx]).read_text(encoding="utf-8"))
        graph = raw.get("graph", {})
        nodes = graph.get("nodes", []) if isinstance(graph, dict) else []
        edges = graph.get("edges", []) if isinstance(graph, dict) else []
        data.edge_attr = hydraulic_edge_features(nodes, edges)
        data.graph_attr = torch.cat(
            [
                data.graph_attr,
                edge_graph_features(data.edge_attr),
                boundary_path_features(nodes, edges),
            ],
            dim=1,
        )
        return data


class EdgeAwareMultiTaskRegimeResGAT(torch.nn.Module):
    def __init__(
        self,
        input_dim: int,
        edge_dim: int,
        global_dim: int,
        hidden_dim: int = 128,
        dropout: float = 0.25,
        num_regimes: int = len(REGIME_NAMES),
        k_mixture_weight: float = 0.5,
    ):
        super().__init__()
        self.num_regimes = num_regimes
        self.k_mixture_weight = k_mixture_weight
        self.lin_in = torch.nn.Linear(input_dim, hidden_dim)
        self.conv1 = GATv2Conv(hidden_dim, hidden_dim, heads=1, concat=True, edge_dim=edge_dim)
        self.bn1 = BatchNorm(hidden_dim)
        self.conv2 = GATv2Conv(hidden_dim, hidden_dim, heads=1, concat=True, edge_dim=edge_dim)
        self.bn2 = BatchNorm(hidden_dim)
        self.conv3 = GATv2Conv(hidden_dim, hidden_dim, heads=1, concat=True, edge_dim=edge_dim)
        self.bn3 = BatchNorm(hidden_dim)

        readout_dim = hidden_dim * 3 + global_dim
        self.shared = torch.nn.Sequential(
            torch.nn.Linear(readout_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
        )
        self.regime_head = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim, hidden_dim // 2),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_dim // 2, num_regimes),
        )
        self.k_heads = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim, hidden_dim // 2),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_dim // 2, num_regimes),
        )
        self.k_direct_head = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim, hidden_dim // 2),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_dim // 2, 1),
        )
        self.channeling_head = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim, hidden_dim // 2),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_dim // 2, 1),
        )

    def encode(self, data: Data) -> torch.Tensor:
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch
        x = F.relu(self.lin_in(x))
        h = F.relu(self.bn1(self.conv1(x, edge_index, edge_attr=edge_attr)))
        x = x + h
        h = F.relu(self.bn2(self.conv2(x, edge_index, edge_attr=edge_attr)))
        x = x + h
        h = F.relu(self.bn3(self.conv3(x, edge_index, edge_attr=edge_attr)))
        x = x + h
        g_mean = global_mean_pool(x, batch)
        g_sum = global_add_pool(x, batch) / 1000.0
        g_max = global_max_pool(x, batch)
        g = torch.cat([g_mean, g_sum, g_max], dim=1)
        if hasattr(data, "graph_attr") and data.graph_attr is not None:
            g = torch.cat([g, data.graph_attr], dim=1)
        return self.shared(g)

    def forward(self, data: Data) -> dict[str, torch.Tensor]:
        z = self.encode(data)
        regime_logits = self.regime_head(z)
        regime_prob = torch.softmax(regime_logits, dim=1)
        k_by_regime = self.k_heads(z)
        k_mixture_pred = torch.sum(regime_prob * k_by_regime, dim=1, keepdim=True)
        k_direct_pred = self.k_direct_head(z)
        k_pred = self.k_mixture_weight * k_mixture_pred + (1.0 - self.k_mixture_weight) * k_direct_pred
        hard_regime = torch.argmax(regime_prob, dim=1, keepdim=True)
        hard_k_pred = torch.gather(k_by_regime, 1, hard_regime)
        channeling_pred = self.channeling_head(z)
        return {
            "regime_logits": regime_logits,
            "regime_prob": regime_prob,
            "k_by_regime": k_by_regime,
            "k_mixture_pred": k_mixture_pred,
            "k_direct_pred": k_direct_pred,
            "k_pred": k_pred,
            "hard_k_pred": hard_k_pred,
            "channeling_pred": channeling_pred,
        }


@dataclass
class EpochLog:
    epoch: int
    train_loss: float
    train_k_loss: float
    train_k_direct_loss: float
    train_k_head_loss: float
    train_channeling_loss: float
    train_regime_loss: float
    val_k_r2: float
    val_channeling_r2: float
    val_regime_accuracy: float
    val_regime_macro_f1: float


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = load_split(args.split)

    load_started = time.time()
    train_ds = EdgeAwareMultiTaskDFNDataset(args.data_dir, split["train"], args.channeling_target, preload=not args.no_preload)
    val_ds = EdgeAwareMultiTaskDFNDataset(args.data_dir, split["val"], args.channeling_target, preload=not args.no_preload)
    test_sets = {
        key: EdgeAwareMultiTaskDFNDataset(args.data_dir, files, args.channeling_target, preload=not args.no_preload)
        for key, files in split.items()
        if key not in {"train", "val"}
    }
    print(f"Loaded datasets in {time.time() - load_started:.1f}s")

    train_classes = np.asarray([int(train_ds[i].regime_class.view(-1)[0]) for i in range(len(train_ds))], dtype=int)
    train_counts = {REGIME_NAMES[idx]: int(np.sum(train_classes == idx)) for idx in range(len(REGIME_NAMES))}
    weights = class_weights(train_ds, args.class_weight_power, device)
    print(f"Train regime counts: {train_counts}")
    print(f"Class weights: {[round(float(value), 4) for value in weights.detach().cpu().tolist()]}")
    print(f"Edge feature names: {EDGE_FEATURE_NAMES}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=0)
    test_loaders = {
        name: DataLoader(ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=0)
        for name, ds in test_sets.items()
    }

    sample = train_ds[0]
    model = EdgeAwareMultiTaskRegimeResGAT(
        input_dim=sample.x.shape[1],
        edge_dim=sample.edge_attr.shape[1],
        global_dim=sample.graph_attr.shape[1],
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        k_mixture_weight=args.k_mixture_weight,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=10)
    regime_criterion = torch.nn.CrossEntropyLoss(weight=weights)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_val_r2 = -float("inf")
    best_state = None
    patience = 0
    logs: list[EpochLog] = []
    started = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        k_sum = 0.0
        k_direct_sum = 0.0
        k_head_sum = 0.0
        channeling_sum = 0.0
        regime_sum = 0.0

        for batch in train_loader:
            batch = batch.to(device)
            y_k = batch.y_k.view(-1)
            y_ch = batch.y_channeling.view(-1)
            regime = batch.regime_class.view(-1)

            optimizer.zero_grad(set_to_none=True)
            out = model(batch)
            k_pred = out["k_pred"].view(-1)
            k_direct_pred = out["k_direct_pred"].view(-1)
            ch_pred = out["channeling_pred"].view(-1)
            k_by_true_regime = torch.gather(out["k_by_regime"], 1, regime.view(-1, 1)).view(-1)

            k_loss = regression_loss(args.regression_loss, k_pred, y_k)
            k_direct_loss = regression_loss(args.regression_loss, k_direct_pred, y_k)
            k_head_loss = regression_loss(args.regression_loss, k_by_true_regime, y_k)
            channeling_loss = regression_loss(args.regression_loss, ch_pred, y_ch)
            regime_loss = regime_criterion(out["regime_logits"], regime)
            loss = (
                args.k_weight * k_loss
                + args.k_direct_weight * k_direct_loss
                + args.k_head_weight * k_head_loss
                + args.channeling_weight * channeling_loss
                + args.regime_weight * regime_loss
            )
            loss.backward()
            optimizer.step()

            loss_sum += float(loss.item())
            k_sum += float(k_loss.item())
            k_direct_sum += float(k_direct_loss.item())
            k_head_sum += float(k_head_loss.item())
            channeling_sum += float(channeling_loss.item())
            regime_sum += float(regime_loss.item())

        if epoch % args.eval_every == 0:
            val_metrics, _ = evaluate(model, val_loader, device)
            val_k_r2 = float(val_metrics["k_soft"]["r2"])
            val_ch_r2 = float(val_metrics["channeling"]["r2"])
            val_regime_accuracy = float(val_metrics["regime"]["accuracy"])
            val_regime_macro_f1 = float(val_metrics["regime"]["macro_f1"])
            scheduler.step(val_k_r2)
            log = EpochLog(
                epoch=epoch,
                train_loss=loss_sum / max(len(train_loader), 1),
                train_k_loss=k_sum / max(len(train_loader), 1),
                train_k_direct_loss=k_direct_sum / max(len(train_loader), 1),
                train_k_head_loss=k_head_sum / max(len(train_loader), 1),
                train_channeling_loss=channeling_sum / max(len(train_loader), 1),
                train_regime_loss=regime_sum / max(len(train_loader), 1),
                val_k_r2=val_k_r2,
                val_channeling_r2=val_ch_r2,
                val_regime_accuracy=val_regime_accuracy,
                val_regime_macro_f1=val_regime_macro_f1,
            )
            logs.append(log)
            print(
                f"Epoch {epoch:03d} | loss={log.train_loss:.5f} | "
                f"val_k_r2={val_k_r2:.4f} | val_ch_r2={val_ch_r2:.4f} | "
                f"val_regime_acc={val_regime_accuracy:.4f} | val_macro_f1={val_regime_macro_f1:.4f} | "
                f"lr={optimizer.param_groups[0]['lr']:.6f}"
            )
            if val_k_r2 > best_val_r2:
                best_val_r2 = val_k_r2
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                torch.save(best_state, args.out_dir / "best_model.pt")
                patience = 0
            else:
                patience += 1
                if patience >= args.patience:
                    print(f"Early stopping at epoch {epoch}")
                    break

    if best_state is not None:
        model.load_state_dict(best_state)

    metrics: dict[str, Any] = {
        "targets": {"k": "log10_k_eq", "channeling": args.channeling_target, "regime": REGIME_NAMES},
        "edge_features": EDGE_FEATURE_NAMES,
        "edge_graph_features": EDGE_GRAPH_FEATURE_NAMES,
        "data_dir": str(args.data_dir.resolve()),
        "split_file": str(args.split.resolve()),
        "device": str(device),
        "train_regime_counts": train_counts,
        "class_weights": [float(value) for value in weights.detach().cpu().tolist()],
        "k_mixture_weight": args.k_mixture_weight,
        "best_val_k_r2": best_val_r2,
        "seconds": time.time() - started,
        "logs": [log.__dict__ for log in logs],
        "subsets": {},
    }
    prediction_rows = []
    for subset_name, loader in test_loaders.items():
        subset_metrics, rows = evaluate(model, loader, device)
        metrics["subsets"][subset_name] = subset_metrics
        for row in rows:
            row["subset"] = subset_name
            prediction_rows.append(row)

    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    fieldnames = [
        "subset",
        "file",
        "log10_k_eq_truth",
        "log10_k_eq_prediction",
        "log10_k_eq_direct_prediction",
        "log10_k_eq_mixture_prediction",
        "log10_k_eq_hard_prediction",
        "channeling_truth",
        "channeling_prediction",
        "regime_truth",
        "regime_prediction",
        *[f"p_{name}" for name in REGIME_NAMES],
    ]
    with (args.out_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(prediction_rows)
    (args.out_dir / "training_log.csv").write_text(
        "epoch,train_loss,train_k_loss,train_k_direct_loss,train_k_head_loss,train_channeling_loss,train_regime_loss,"
        "val_k_r2,val_channeling_r2,val_regime_accuracy,val_regime_macro_f1\n"
        + "\n".join(
            f"{log.epoch},{log.train_loss:.8f},{log.train_k_loss:.8f},{log.train_k_direct_loss:.8f},"
            f"{log.train_k_head_loss:.8f},{log.train_channeling_loss:.8f},{log.train_regime_loss:.8f},"
            f"{log.val_k_r2:.8f},{log.val_channeling_r2:.8f},{log.val_regime_accuracy:.8f},"
            f"{log.val_regime_macro_f1:.8f}"
            for log in logs
        ),
        encoding="utf-8",
    )
    (args.out_dir / "model_config.json").write_text(
        json.dumps(vars(args), indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )

    print(json.dumps(metrics["subsets"], indent=2, ensure_ascii=False))
    print(f"Wrote {args.out_dir / 'metrics.json'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--channeling-target", choices=["channeling", "log10_channeling"], default="log10_channeling")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--regression-loss", choices=["mse", "huber"], default="huber")
    parser.add_argument("--k-weight", type=float, default=1.0)
    parser.add_argument("--k-direct-weight", type=float, default=0.25)
    parser.add_argument("--k-head-weight", type=float, default=0.5)
    parser.add_argument("--k-mixture-weight", type=float, default=0.5)
    parser.add_argument("--channeling-weight", type=float, default=0.3)
    parser.add_argument("--regime-weight", type=float, default=0.5)
    parser.add_argument("--class-weight-power", type=float, default=0.5)
    parser.add_argument("--no-preload", action="store_true")
    return parser.parse_args()


def main() -> None:
    train(parse_args())


if __name__ == "__main__":
    main()
