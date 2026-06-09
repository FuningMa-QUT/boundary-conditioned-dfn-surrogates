# Code and data scope

This repository is a minimal reproducibility package for the manuscript's public analysis layer.

## Included

The repository includes:

- processed graph-level descriptor table for the regime-balanced DFN dataset;
- fixed train-validation-test partitions used in the manuscript analyses;
- Python scripts for summary-feature regressors, cumulative descriptor-group comparison, and regime-local surrogate comparison;
- a reference GNN training script;
- compact result tables for regime distribution, interpolation, withheld-regime extrapolation, graph-size extrapolation, descriptor importance, multi-seed robustness, mesh sensitivity, wall-clock cost, and GNN loss-weight sensitivity;
- prediction and metric files needed to audit the reported model comparisons.

## Excluded

The repository intentionally excludes:

- DFN.lab v1.0 software, source code, executable files, manuals, tutorials, and example datasets;
- raw DFN simulation outputs, raw fracture graph JSON files, mesh files, and fracture-level geometry files;
- generated manuscript figures and figure-generation scripts;
- trained neural-network model weights;
- manuscript drafts, Word files, reference PDFs, temporary logs, and local cache files.

## Rationale

The manuscript's DFN simulations were generated using DFN.lab v1.0 under a software loan agreement. The authors do not have permission to redistribute DFN.lab or materials derived in a way that would expose DFN.lab internals or raw simulation artifacts. Therefore, this public package provides the processed feature matrix and analysis code needed to reproduce the public machine-learning analyses, while keeping proprietary software and raw simulation artifacts out of the repository.

The public feature table is sufficient to reproduce the summary-feature surrogate comparisons, feature-group tests, and most tabulated results in the manuscript. The raw graph files required to re-train the GNN are not included; the corresponding GNN predictions and metrics are provided for auditing the reported comparison.
