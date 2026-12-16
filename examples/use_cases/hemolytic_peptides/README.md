# HemoPI2 — External peptide descriptors and feature selection

This KaleidoProt-NF use case demonstrates how to characterize externally generated physicochemical descriptors, remove redundant features, and integrate the selected descriptors with protein language model embeddings. The application is the preparation of peptide data for a potential regression task involving hemolytic activity.

Hemolysis is the disruption of red blood cells. The response variable, HC50, is the peptide concentration associated with 50% hemolysis. The workflow retains the original numerical measurements and uses modlAMP for external descriptors, Sylphy for ESM2 embeddings, Ruddy for exploratory analysis and dimensionality reduction, and KaleidoProt-NF for orchestration, feature selection, composition, and reporting.

---

## Table of contents

- [Dataset](#dataset)
- [Repository structure and data availability](#repository-structure-and-data-availability)
  - [Restore the complete case structure](#restore-the-complete-case-structure)
- [Software environment](#software-environment)
- [Reproduce the workflow](#reproduce-the-workflow)
  - [1. Prepare the dataset](#1-prepare-the-dataset)
  - [2. Generate the external descriptor matrix](#2-generate-the-external-descriptor-matrix)
  - [3. Run KaleidoProt-NF](#3-run-kaleidoprot-nf)
- [Reference results](#reference-results)
  - [Main outputs](#main-outputs)

---

## Dataset

The source is [HemoPI2.0](https://webs.iiitd.edu.in/raghava/hemopi2/index.html) ([associated publication](https://pmc.ncbi.nlm.nih.gov/articles/PMC11794569/), 2025).

| Source file               |  Peptides |
| ------------------------- | --------: |
| `cross_val_dataset.csv`   |     1,540 |
| `independent_dataset.csv` |       386 |
| **Total**                 | **1,926** |

All 1,926 sequences are unique, contain canonical amino acids, and range from 6 to 39 residues. HC50 values range from 0.19 to 1,000 µM (median: 101 µM; mean: 184.16 µM), with no missing or non-finite responses. Lower HC50 values indicate greater hemolytic potency. The original cross-validation and independent datasets are combined for exploratory characterization; their original split is not used for model evaluation in this case.

The prepared file, `data/processed_data/sequences.csv`, contains three columns: `id` (stable sequence-derived identifier), `sequence` (amino acid sequence), and `label` (original HC50 value in µM).

## Repository structure and data availability

The GitHub repository contains the README, scripts, and workflow configuration files. The raw and processed data, numerical representations, and computational results are intended to be distributed through Zenodo rather than committed to GitHub.

**Zenodo release DOI:** PENDING

The complete operational structure, after restoring the archived files, is:

```text
examples/use_cases/hemolytic_peptides/
├── README.md
├── config/                         # GitHub
│   └── hemopi2.yaml
├── notebooks_and_scripts/          # GitHub
│   ├── 01_prepare_sequences.py
│   └── 02_generate_modlamp_descriptors.py
├── data/                           # Zenodo
│   ├── raw_dataset/
│   │   ├── HemoPI2.0/
│   │   │   ├── cross_val_dataset.csv
│   │   │   └── independent_dataset.csv
│   │   └── raw_data_description.xlsx
│   └── processed_data/
│       ├── sequences.csv
│       └── metadata_HemoPI2.json
├── results/                        # Zenodo
│   ├── representations/
│   ├── eda/
│   ├── projections/
│   ├── selection/
│   ├── compositions/
│   ├── figures/
│   ├── report/
│   └── pipeline_info/
├── nextflow.log                    # Zenodo
└── trace.tsv                       # Zenodo
```

### Restore the complete case structure

Once the Zenodo release is available, download the proposed `hemolytic_peptides.zip` archive from its record. It should contain a `hemolytic_peptides/` directory with `data/`, `results/`, `nextflow.log`, and `trace.tsv`, preserving their relative paths.

From the root of a fresh KaleidoProt-NF checkout containing this use case, save the downloaded ZIP in `downloads/` and run:

```bash
CASE=examples/use_cases/hemolytic_peptides
mkdir -p downloads/hemopi2_release
unzip downloads/hemolytic_peptides.zip -d downloads/hemopi2_release

RELEASE=downloads/hemopi2_release/hemolytic_peptides
cp -R "$RELEASE/data" "$RELEASE/results" "$CASE/"
cp "$RELEASE/nextflow.log" "$RELEASE/trace.tsv" "$CASE/"
```

Verify the restored files:

```bash
test -f "$CASE/data/raw_dataset/HemoPI2.0/cross_val_dataset.csv" &&
test -f "$CASE/data/raw_dataset/HemoPI2.0/independent_dataset.csv" &&
test -f "$CASE/data/raw_dataset/raw_data_description.xlsx" &&
test -f "$CASE/data/processed_data/sequences.csv" &&
test -f "$CASE/results/representations/modlamp_descriptors.csv" &&
test -f "$CASE/results/report/report.html" &&
echo "Reference data and report available"
```

The restored results can be inspected without running the pipeline. Use a separate working copy for reproduction to avoid replacing the archived outputs. Only the raw data need to be restored to regenerate the processed data, representations, and results. The original HemoPI2 source metadata and applicable source-data terms should be retained.

## Software environment

Follow the [main KaleidoProt-NF installation instructions](../../../README.md) and activate the environment containing KPNF, Sylphy, and Ruddy. The reference execution on 11 December 2026 used the stable workflow release `v0.3.0` on Linux x86_64. In a separate working copy, pin the workflow with `git switch --detach v0.3.0` rather than using the development branch. The case-specific scripts and configuration files were developed separately from the workflow release; if they are not present in a checkout of `v0.3.0`, copy `README.md`, `config/`, and `notebooks_and_scripts/` from the published use case into `examples/use_cases/hemolytic_peptides/` in that checkout.

The reference software versions are:

| Component                      | Reference version                          |
| ------------------------------ | ------------------------------------------ |
| KaleidoProt-NF release         | `v0.3.0`                                   |
| KaleidoProt-NF workflow commit | `55183d7bf814c1e40b7bd24ece0ff472322b0e65` |
| KPNF                           | `0.3.0`                                    |
| Sylphy                         | `1.2.2`                                    |
| Ruddy                          | `0.2.2`                                    |
| Python                         | `3.13.18`                                  |
| Java (OpenJDK)                 | `21.0.13.1-condaforge`                     |
| Nextflow                       | `26.10.7` (build 15252)                    |
| modlAMP                        | `4.3.3`                                    |
| PyTorch                        | `2.11.0+cu130`                             |
| Transformers                   | `4.57.6`                                   |
| Accelerate                     | `1.16.0`                                   |
| NumPy                          | `2.5.5`                                    |
| pandas                         | `3.1.1`                                    |
| Polars                         | `2.2.0`                                    |
| PyArrow                        | `26.0.1`                                   |
| SciPy                          | `1.18.1`                                   |
| scikit-learn                   | `1.9.1`                                    |
| statsmodels                    | `0.15.0`                                   |
| Matplotlib                     | `3.11.2`                                   |
| Biopython                      | `1.88`                                     |
| openpyxl                       | `3.1.5`                                    |
| UMAP-learn                     | `0.6.0`                                    |
| Numba                          | `0.68.1`                                   |
| llvmlite                       | `0.50.0`                                   |
| PyNNDescent                    | `0.8.0`                                    |
| Jinja2                         | `3.1.6`                                    |
| MarkupSafe                     | `3.0.4`                                    |
| PyYAML                         | `6.0.4`                                    |
| Joblib                         | `1.6.0`                                    |

From the repository root, install the local KPNF package and any missing case-specific dependencies:

```bash
git describe --tags --exact-match  # Expected: v0.3.0
git rev-parse HEAD              # Expected: 55183d7bf814c1e40b7bd24ece0ff472322b0e65
python -m pip install -e ./python
kpnf --version                   # Expected: kpnf 0.3.0
python -m pip install modlamp==4.3.3 openpyxl==3.1.5 umap-learn==0.6.0
python -c "import torch, umap; print(torch.cuda.is_available(), umap.__version__)"
python -m pip check
```

The reference environment (`kaleidoprot_nf_gpu`) used an NVIDIA GeForce RTX 5070 Laptop GPU (8 GB class; 8,151 MiB reported by `nvidia-smi`), NVIDIA driver `580.196.07`, and CUDA 13.0. The reference run gave embedding generation four CPU cores and 12 GB of system RAM; the pipeline default requests 32 GB, so on smaller machines cap it with `process.resourceLimits` as described in the [main README](../../../README.md#run). These are reference settings, not minimum requirements. On CPU-only systems, change `device: cuda` to `device: cpu` in `hemopi2.yaml` and adjust resources if necessary. CPU-only execution was not validated in this reference run. The first embedding run requires access to the ESM2 model weights unless they are already cached locally. The final environment passed `python -m pip check`.

## Reproduce the workflow

Run all commands from the KaleidoProt-NF repository root with the software environment activated. To regenerate the case from the original source files, restore `data/raw_dataset/` first, then run the two preparation scripts and Nextflow in sequence.

### 1. Prepare the dataset

```bash
CASE=examples/use_cases/hemolytic_peptides
python "$CASE/notebooks_and_scripts/01_prepare_sequences.py"
```

The script reads the source CSVs, normalizes sequences, validates the canonical amino acid alphabet and finite, positive HC50 values, and checks sequence uniqueness. IDs use the `seq_` prefix followed by the first 16 hexadecimal characters of the sequence SHA-256 digest. Source metadata are read from `raw_data_description.xlsx`. The outputs are `sequences.csv` and `metadata_HemoPI2.json` in `data/processed_data/`.

### 2. Generate the external descriptor matrix

```bash
python "$CASE/notebooks_and_scripts/02_generate_modlamp_descriptors.py" \
    --output-dir "$CASE/results/representations"
```

The script uses modlAMP's `GlobalDescriptor.calculate_all()` at pH 7.4, assuming non-amidated C-termini. It generates ten features: `Length`, `MW`, `Charge`, `ChargeDensity`, `pI`, `InstabilityInd`, `Aromaticity`, `AliphaticInd`, `BomanInd`, and `HydrophRatio`.

The output is `results/representations/modlamp_descriptors.csv`, a numerical matrix with the original sequence IDs and no HC50 column. This file is an external input to Nextflow and must be retained even though it resides under `results/`.

### 3. Run KaleidoProt-NF

```bash
nextflow -log "$CASE/nextflow.log" run . \
    -params-file "$CASE/config/hemopi2.yaml" \
    -work-dir work_hemopi2 \
    -with-trace "$CASE/trace.tsv"
```

The YAML defines the following workflow:

| Stage             | Configuration                                                                                                                                                                   |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Representation    | Import modlAMP descriptors; generate 320-dimensional embeddings using `facebook/esm2_t6_8M_UR50D` through Sylphy (last layer, mean pooling, batch size 8).                      |
| Characterization  | Ruddy exploratory data analysis (EDA) of both representations; PCA for modlAMP and UMAP visualization for ESM2. PCA statistics are also generated for ESM2 and the composition. |
| Feature selection | Unsupervised filtering of modlAMP only: maximum missing fraction 0.0, near-constant threshold 0.99, absolute Spearman correlation threshold 0.90, no feature-count cap.         |
| Composition       | Join selected modlAMP descriptors and the full ESM2 embedding by ID, with strict alignment and block scaling to balance the different feature counts; visualize with UMAP.      |
| Visualization     | Use `label_column: label` and `label_type: continuous` to colour the PCA and UMAP figures by the original HC50 values using a continuous Viridis scale.                         |
| Reporting         | Export matrices, statistics, figures, selection decisions, and provenance in a unified report.                                                                                  |

The workflow uses random seed 42. Pairwise representation comparisons are explicitly disabled (`comparisons: []`). HC50 is used for visualization only; it is not included as a numerical feature or used for feature selection. The reference execution was a fresh run without `-resume`.

## Reference results

| Representation            |  Rows | Numerical features |
| ------------------------- | ----: | -----------------: |
| modlAMP                   | 1,926 |                 10 |
| ESM2-8M                   | 1,926 |                320 |
| Selected modlAMP          | 1,926 |                  9 |
| Integrated modlAMP + ESM2 | 1,926 |                329 |

The final integrity audit covered the external modlAMP CSV and all four Parquet matrices. Each preserved all 1,926 unique IDs in the original order, contained the expected number of numerical features, and had no missing or non-finite feature values. The response column was excluded from every matrix. Strict alignment discarded no IDs.

Selection removed only `Length` because it was redundant with `MW` (absolute Spearman correlation: 0.949147). The nine retained descriptors were combined with the full 320-dimensional ESM2 embedding using block scaling.

| Representation            | Main figure | PC1 + PC2 explained variance |
| ------------------------- | ----------- | ---------------------------: |
| modlAMP                   | PCA         |                       60.66% |
| ESM2-8M                   | UMAP        |                       39.01% |
| Integrated modlAMP + ESM2 | UMAP        |                       44.13% |

The variance percentages refer to PCA, not UMAP. All three main figures contain 1,926 labelled observations, with no unlabelled points, and use a continuous HC50 colour scale spanning 0.19–1,000 µM. The reference run completed all 16 executed tasks with zero failed steps in the integrated report. The elapsed task interval recorded in `trace.tsv` was approximately 28 seconds (first task submission to final task completion), excluding data preparation and external descriptor generation.

This case demonstrates exploratory characterization and representation preparation, not predictive performance. The projections and feature selection are based on the full dataset; for a future predictive evaluation, fit any data-dependent selection and scaling on training data only and apply the fitted transformations to held-out data.

### Main outputs

Paths are relative to the case directory:

| Path                                                                       | Contents                                                                                    |
| -------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| `results/representations/`                                                 | Original modlAMP CSV, imported modlAMP Parquet, and ESM2 embeddings.                        |
| `results/eda/`                                                             | Exploratory statistics and missingness summaries.                                           |
| `results/projections/`                                                     | PCA scores, loadings, explained variance, and UMAP coordinates.                             |
| `results/selection/modlamp_selected_esm2__modlamp.selection.csv`           | Per-feature selection decisions and reasons.                                                |
| `results/selection/modlamp_selected_esm2__modlamp.selected.parquet`        | Selected descriptors.                                                                       |
| `results/compositions/modlamp_selected_esm2.parquet`                       | Integrated 329-feature matrix, accompanied by block metadata.                               |
| `results/figures/`                                                         | PCA of modlAMP, UMAP of ESM2, and UMAP of the composition, all coloured by continuous HC50. |
| `results/report/report.html`                                               | Integrated report for interactive inspection.                                               |
| `results/report/report.md` and `summary.json`                              | Text and machine-readable summaries (both under `results/report/`).                         |
| `results/pipeline_info/execution_report.html`, `nextflow.log`, `trace.tsv` | Nextflow execution records.                                                                 |
