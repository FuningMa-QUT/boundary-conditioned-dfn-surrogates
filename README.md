# Boundary-conditioned DFN permeability surrogate: minimal reproducibility package

This repository contains the minimal public code and processed data needed to reproduce the main machine-learning analyses reported in the manuscript:

**Boundary-conditioned connectivity controls the predictability of permeability transitions in three-dimensional fracture networks**

The package is intentionally limited to author-generated, shareable analysis materials. It does **not** redistribute DFN.lab, DFN.lab manuals, DFN.lab tutorials, raw DFN graph files, mesh files, figure-generation scripts, generated figures, trained neural-network weights, manuscript drafts, or reference PDFs.

## Repository structure

```text
data/
  processed/
    regime_balanced_summary_features.csv
  splits/
    stratified_seed_42.json
    withheld_regimes.json
    graph_size_extrapolation.json
src/
  run_summary_models.py
  run_feature_group_comparison.py
  run_regime_local_models.py
  gnn_reference/
    train_edge_multitask_regime_resgnn.py
results/
  tables/
  predictions/
requirements.txt
requirements-gnn.txt
CODE_AND_DATA_SCOPE.md
```

## Public data

`data/processed/regime_balanced_summary_features.csv` is the processed graph-level descriptor table used for the summary-feature surrogate analyses. Each row corresponds to one DFN realization and includes:

- sample identifier and permeability-regime label;
- `log10_k_eq` and `log10_channeling` targets;
- geometry and graph-topology descriptors;
- inlet/outlet boundary-contact descriptors;
- source-sink component descriptors;
- source-to-sink path-resistance and bottleneck descriptors.

This processed table does not include fracture-level node coordinates, edge lists, mesh-element flow fields, DFN.lab input/output files, or DFN.lab code.

## Reproducing the main public analyses

Install the lightweight dependencies:

```bash
pip install -r requirements.txt
```

Run the stratified interpolation comparison:

```bash
python src/run_summary_models.py --split data/splits/stratified_seed_42.json --out-dir _outputs/summary_stratified
```

Run the withheld permeability-regime extrapolation comparison:

```bash
python src/run_summary_models.py --split data/splits/withheld_regimes.json --out-dir _outputs/summary_withheld_regimes
```

Run the graph-size extrapolation comparison:

```bash
python src/run_summary_models.py --split data/splits/graph_size_extrapolation.json --out-dir _outputs/summary_graph_size
```

Run the cumulative descriptor-group comparison:

```bash
python src/run_feature_group_comparison.py --split data/splits/stratified_seed_42.json --out-dir _outputs/feature_groups_stratified
python src/run_feature_group_comparison.py --split data/splits/withheld_regimes.json --out-dir _outputs/feature_groups_withheld
```

Run the classification-first local-surrogate comparison:

```bash
python src/run_regime_local_models.py --split data/splits/stratified_seed_42.json --out-dir _outputs/regime_local_stratified
```

## GNN reference code

`src/gnn_reference/train_edge_multitask_regime_resgnn.py` is provided as a reference implementation of the edge-aware multi-task GNN used in the manuscript. Re-training the GNN requires raw graph JSON files with fracture nodes and edges. Those files are not included here because they are derived from DFN.lab simulation outputs and are not necessary for reproducing the public summary-feature analyses.

The GNN predictions and metrics used in the manuscript are provided under `results/predictions/`.

## Excluded materials

The following materials are intentionally excluded from this public package:

- DFN.lab executable files, source code, manuals, tutorials, and example files;
- raw DFN graph JSON files, mesh files, `.disk`, `.fab`, `.vector`, `.stl`, and related simulation artifacts;
- generated manuscript figures and all figure-generation scripts;
- trained neural-network weights such as `.pt`, `.pth`, `.ckpt`, and `.onnx`;
- manuscript drafts, Word files, reference PDFs, temporary logs, notebooks, and cache files.

## Suggested availability wording

The processed feature table, train-test partitions, summary-feature surrogate scripts, prediction files, and result tables are available in this repository. The DFN simulations were generated using DFN.lab v1.0, which was provided under a software loan agreement and is not publicly redistributable by the authors.

## License note

Before public upload, choose the final license for the author-written analysis code in consultation with all co-authors. This repository does not grant any rights to DFN.lab or related materials owned by the Fractory partners.
