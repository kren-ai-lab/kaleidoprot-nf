# MultiAMP — Structural representation characterization and comparison

This KaleidoProt-NF use case demonstrates the generation, characterization and comparison of structural representations of peptides for a potential binary antimicrobial peptide classification task.

The workflow uses peptide structures provided by MultiAMP, ERIS for graph and point cloud representations, Ruddy for exploratory analysis, dimensionality reduction and representation comparison, and KaleidoProt-NF for orchestration, identifier alignment, visualization and reporting. The original antimicrobial activity labels are retained for exploratory visualization.

---

## Table of contents

- [Dataset](#dataset)
- [Repository structure and data availability](#repository-structure-and-data-availability)
  - [Restore the complete case structure](#restore-the-complete-case-structure)
- [Software environment](#software-environment)
- [Reproduce the workflow](#reproduce-the-workflow)
  - [1. Acquire the MultiAMP dataset](#1-acquire-the-multiamp-dataset)
  - [2. Prepare the dataset](#2-prepare-the-dataset)
  - [3. Run KaleidoProt-NF](#3-run-kaleidoprot-nf)
- [Reference results](#reference-results)
  - [Representations](#representations)
  - [Dimensionality reduction and representation comparisons](#dimensionality-reduction-and-representation-comparisons)
  - [Main outputs](#main-outputs)

---

## Dataset

The source is [MultiAMP](https://huggingface.co/jiayi11/multi_amp) ([associated preprint](https://doi.org/10.64898/2026.02.24.707610), 2026). The original test dataset contains peptide sequences, secondary structure annotations and binary antimicrobial activity labels, together with corresponding structures in PDB format.

| Label     | Class   |  Peptides | Percentage |
| --------- | ------- | --------: | ---------: |
| 0         | Non-AMP |     4,121 |     76.96% |
| 1         | AMP     |     1,234 |     23.04% |
| **Total** |         | **5,355** |   **100%** |

All 5,355 sequences are unique, contain canonical amino acids and range from 5 to 183 residues. Each sequence has a corresponding PDB file. All records are retained. Labels are taken directly from the original test dataset; experimental validation of the negative labels is not specified in the source metadata.

The prepared file, `data/processed_data/sequences.csv`, contains three columns: `id` (original MultiAMP identifier), `sequence` (amino acid sequence), and `label` (binary antimicrobial activity class). The companion `structures_manifest.csv` contains `id` and `path`, linking each peptide to its PDB file through a path relative to the manifest directory. The metadata record the source and dataset preparation statistics.

## Repository structure and data availability

The GitHub repository contains the README, preparation script and workflow configuration files. The raw and processed data, structural representations and computational results are intended to be distributed through Zenodo rather than committed to GitHub, subject to applicable source-data terms. The MultiAMP source repository declares an MIT license; retain the original source information and applicable attribution and license notices.

**Zenodo release DOI:** PENDING

The complete operational structure, after restoring the archived files, is:

```text
examples/use_cases/amp_structural_characterization/
├── README.md
├── config/                         # GitHub
│   └── multiamp.yaml
├── notebooks_and_scripts/          # GitHub
│   └── 01_prepare_sequences.py
├── data/                           # Zenodo
│   ├── raw_dataset/
│   │   ├── MultiAMP/
│   │   │   ├── README.md
│   │   │   ├── data.tar.gz
│   │   │   ├── test_amp/
│   │   │   └── structure/
│   │   │       ├── amp_testset/
│   │   │       └── nonamp_testset/
│   │   └── raw_data_description.xlsx
│   └── processed_data/
│       ├── sequences.csv
│       ├── structures_manifest.csv
│       └── metadata_multiamp.json
├── results/                        # Zenodo
│   ├── representations/
│   ├── eda/
│   ├── projections/
│   ├── comparisons/
│   ├── figures/
│   ├── report/
│   └── pipeline_info/
├── nextflow.log                    # Zenodo
└── trace.tsv                       # Zenodo
```

### Restore the complete case structure

Once the Zenodo release is available, download the proposed `amp_structural_characterization.zip` archive from its record. It should contain an `amp_structural_characterization/` directory with `data/`, `results/`, `nextflow.log` and `trace.tsv`, preserving their relative paths.

From the root of a fresh KaleidoProt-NF checkout containing this use case, save the downloaded ZIP in `downloads/` and run:

```bash
CASE=examples/use_cases/amp_structural_characterization
mkdir -p downloads/multiamp_release
unzip downloads/amp_structural_characterization.zip -d downloads/multiamp_release

RELEASE=downloads/multiamp_release/amp_structural_characterization
cp -R "$RELEASE/data" "$RELEASE/results" "$CASE/"
cp "$RELEASE/nextflow.log" "$RELEASE/trace.tsv" "$CASE/"
```

Verify the restored files:

```bash
test -d "$CASE/data/raw_dataset/MultiAMP/test_amp" &&
test -d "$CASE/data/raw_dataset/MultiAMP/structure/amp_testset" &&
test -d "$CASE/data/raw_dataset/MultiAMP/structure/nonamp_testset" &&
test -f "$CASE/data/raw_dataset/raw_data_description.xlsx" &&
test -f "$CASE/data/processed_data/sequences.csv" &&
test -f "$CASE/data/processed_data/structures_manifest.csv" &&
test -f "$CASE/results/report/report.html" &&
echo "Reference data and report available"
```

The restored results can be inspected without running the pipeline. Use a separate checkout for reproduction to avoid overwriting the archived outputs. Retain the relative directory structure so that the manifest paths remain valid.

## Software environment

Follow the [main KaleidoProt-NF installation instructions](../../../README.md) and activate an environment containing KPNF, ERIS and Ruddy, together with the dependencies of the preparation script. Reproduction requires the workflow revision and the case-specific script and configuration files. The reference execution completed on 13 December 2026 (Chile local date) on Linux x86_64.

| Component                                                | Reference version       |
| -------------------------------------------------------- | ----------------------- |
| KaleidoProt-NF workflow revision (as logged by Nextflow) | `4fe5496f3e`            |
| KPNF                                                     | `0.3.0`                 |
| ERIS                                                     | `0.3.2`                 |
| Ruddy                                                    | `0.2.2`                 |
| Python                                                   | `3.13.18`               |
| Java (OpenJDK)                                           | `21.0.13.1-condaforge`  |
| Nextflow                                                 | `26.10.7` (build 15252) |
| nf-schema                                                | `3.1.0`                 |
| NumPy                                                    | `2.5.5`                 |
| pandas                                                   | `3.1.1`                 |
| Polars                                                   | `2.2.0`                 |
| SciPy                                                    | `1.18.1`                |
| scikit-learn                                             | `1.9.1`                 |
| statsmodels                                              | `0.15.0`                |
| Matplotlib                                               | `3.11.2`                |
| Biopython                                                | `1.88`                  |
| openpyxl                                                 | `3.1.5`                 |
| UMAP-learn                                               | `0.6.0`                 |
| Numba                                                    | `0.68.1`                |
| PyYAML                                                   | `6.0.4`                 |

The table lists reference components rather than a complete environment lockfile. ERIS is distributed as `erislib` and exposes the `eris` command-line interface.

From the repository root, install the local KPNF package and any missing case-specific dependencies in the configured environment:

```bash
python -m pip install -e ./python
python -m pip install erislib==0.3.2 biopython==1.88 openpyxl==3.1.5 umap-learn==0.6.0
kpnf --version
eris --version
ruddy --version
python -m pip check
```

The reference environment was named `kaleidoprot_nf_gpu`, but this case uses CPU execution. The host reported 32 logical CPUs and 31.1 GB of memory. The reference run used a local executor with eight CPUs and 20 GB of memory; `process_single` tasks requested one CPU and 4 GB, and `process_medium` tasks eight CPUs and 16 GB, with OpenMP, OpenBLAS and MKL set to eight threads. These were scheduling requests rather than minimum hardware requirements. On smaller machines, cap requests with `process.resourceLimits` as described in the [main README](../../../README.md#run). No additional structure prediction or pretrained model weights are required.

## Reproduce the workflow

Run all commands from the KaleidoProt-NF repository root with the software environment activated. Restore the archived raw data to reproduce the reference dataset, or retrieve the original MultiAMP archive as described below.

### 1. Acquire the MultiAMP dataset

```bash
CASE=examples/use_cases/amp_structural_characterization
RAW="$CASE/data/raw_dataset/MultiAMP"
mkdir -p "$RAW"

curl --fail --location --retry 3 \
    "https://huggingface.co/jiayi11/multi_amp/resolve/main/data.tar.gz" \
    -o "$RAW/data.tar.gz"

curl --fail --location --retry 3 \
    "https://huggingface.co/jiayi11/multi_amp/resolve/main/README.md" \
    -o "$RAW/README.md"
```

Verify the source archive against the reference SHA-256 checksum:

```bash
(
    cd "$RAW" || exit 1
    echo 'a3357c5a62e1c07e1abf793da14b955b90ec3160492557aa31af08b1c15cafa0  data.tar.gz' | sha256sum -c -
)
```

The preparation script requires the extracted `test_amp/` and `structure/` directories. Extract the archive into the raw data directory, preserving these paths:

```bash
tar -xzf "$RAW/data.tar.gz" -C "$RAW"
test -d "$RAW/test_amp" &&
test -d "$RAW/structure/amp_testset" &&
test -d "$RAW/structure/nonamp_testset"
```

Restore `data/raw_dataset/raw_data_description.xlsx` from the case archive. This workbook is required by the preparation script and contains the source metadata. The archived source snapshot is recommended for exact reproduction.

### 2. Prepare the dataset

```bash
CASE=examples/use_cases/amp_structural_characterization
python "$CASE/notebooks_and_scripts/01_prepare_sequences.py"
```

The script reads the original three-line `.fas` records containing the identifier, binary label, amino acid sequence and secondary structure annotation. It validates sequence uniqueness, canonical amino acids, label values and secondary structure length and alphabet. Each source identifier is matched to its PDB file in the corresponding class directory.

Biopython is used to verify that each structure contains one model and one chain, that the PDB residue sequence matches the original amino acid sequence, that each residue has a C-alpha atom and that all atomic coordinates are finite. Original identifiers are preserved to maintain the sequence-to-structure correspondence.

The outputs are `sequences.csv`, `structures_manifest.csv` and `metadata_multiamp.json` in `data/processed_data/`. Reference output checksums are:

| File                      | SHA-256                                                            |
| ------------------------- | ------------------------------------------------------------------ |
| `sequences.csv`           | `6c1dd37663e23e32a5cb04a0ce3aae44e4aef2c8b692905be01d602bc57afc42` |
| `structures_manifest.csv` | `3d3bcba7ee31b1e92161a97e6e7babd10e2db9881e9c16a94b42db98707d39da` |

### 3. Run KaleidoProt-NF

```bash
nextflow -log "$CASE/nextflow.log" run . \
    -params-file "$CASE/config/multiamp.yaml" \
    -work-dir work_multiamp \
    -with-trace "$CASE/trace.tsv"
```

The YAML defines the following workflow:

| Stage                 | Configuration                                                                                                                                                                   |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Input                 | `sequences.csv` and `structures_manifest.csv`, with `label_column: label` and `label_type: categorical`.                                                                        |
| Representation — ERIS | Atom-level KNN graph (`k: 8`), residue-level KNN graph (`k: 8`), residue contact graph (`cutoff: 8.0` Å), and residue point cloud.                                              |
| Numerical features    | Graph-level attributes (`features_source: graph_attr`) for the three graph representations; mean and standard deviation pooling (`pool: mean_std`) for the residue point cloud. |
| Characterization      | Ruddy exploratory data analysis and PCA statistics for all four representations.                                                                                                |
| Visualization         | Two-dimensional PCA for the atom KNN graph and residue point cloud, UMAP for the residue KNN graph and t-SNE for the residue contact graph. Figures use categorical AMP labels. |
| Comparison            | All six representation pairs using five principal components, linear CKA, CCA, Mantel correlation, distance similarity and Procrustes; 99 Mantel permutations.                  |
| Reporting             | Export structural artifacts, numerical matrices, statistics, projections, comparison metrics, figures and provenance in a unified report.                                       |

The workflow uses strict alignment by ID, random seed 42 and standard projection scaling. Feature selection and composition are disabled. The antimicrobial activity label is used for visualization and is not included in the numerical feature matrices.

## Reference results

### Representations

| Representation               |  Rows | Numerical features | Constant features | Structural objects |
| ---------------------------- | ----: | -----------------: | ----------------: | -----------------: |
| Atom KNN graph               | 5,355 |                 13 |                 3 |              5,355 |
| Residue KNN graph            | 5,355 |                 13 |                 2 |              5,355 |
| Residue contact graph        | 5,355 |                 13 |                 2 |              5,355 |
| Residue point cloud          | 5,355 |                 74 |                 2 |              5,355 |
| **Total structural objects** |       |                    |                   |         **21,420** |

All four CSV matrices preserve the complete set of unique peptide IDs, with no missing or non-finite numerical values and no response column. Matrix row order differs from the input dataset; correspondence is established by ID rather than row position. The matrix checksums match the reference report.

ERIS reports 5,355 successfully encoded structures for each representation, with zero failed records. Each artifact directory contains 5,355 NPZ files, 5,355 corresponding per-record JSON files and three auxiliary files. Constant features remain in the exported matrices. These include graph statistics and pooled indicators for the unknown amino acid category (`X`), which are constant in this dataset.

### Dimensionality reduction and representation comparisons

| Representation        |    PC1 |    PC2 | First two PCs | First five PCs | Main visualization |
| --------------------- | -----: | -----: | ------------: | -------------: | ------------------ |
| Atom KNN graph        | 37.79% | 25.64% |        63.43% |         92.63% | PCA                |
| Residue KNN graph     | 43.51% | 18.19% |        61.70% |         92.00% | UMAP               |
| Residue contact graph | 46.20% | 20.81% |        67.01% |         92.63% | t-SNE              |
| Residue point cloud   | 14.78% | 11.46% |        26.24% |         47.70% | PCA                |

The three graph-derived matrices concentrate more variance in the first five principal components than the pooled point cloud features. Percentages describe PCA statistics, not explained variance of UMAP or t-SNE.

All six comparisons use the first five PCA scores of each representation and the same 5,355 aligned peptides:

| Representation pair                   | Linear CKA | CCA r1 | Mantel r | Mantel p | Distance rho | Procrustes |
| ------------------------------------- | ---------: | -----: | -------: | -------: | -----------: | ---------: |
| Atom KNN / residue contact            |      0.526 |  0.984 |    0.525 |    0.010 |        0.424 |      0.294 |
| Atom KNN / residue KNN                |      0.474 |  0.985 |    0.493 |    0.010 |        0.405 |      0.249 |
| Atom KNN / residue point cloud        |      0.173 |  0.638 |    0.162 |    0.010 |        0.173 |      0.111 |
| Residue contact / residue point cloud |      0.064 |  0.440 |    0.020 |    0.020 |        0.044 |      0.043 |
| Residue KNN / residue contact         |      0.819 |  0.999 |    0.853 |    0.010 |        0.804 |      0.710 |
| Residue KNN / residue point cloud     |      0.039 |  0.356 |    0.023 |    0.020 |        0.033 |      0.029 |

The residue KNN and residue contact graphs show the highest linear CKA and distance correlations. Comparisons involving the residue point cloud show lower agreement in the evaluated PCA spaces. These metrics describe different aspects of representation similarity and do not establish predictive performance or complementarity. Mantel p-values reflect the resolution of 99 permutations and are reported without multiple-testing adjustment.

The reference execution completed all 30 tasks in approximately 14 min 44 s, generated four figures and passed all 46 integrity checks. All six projection tables retain the complete set of 5,355 IDs, and all four figures contain labelled observations with no unlabelled points. The execution duration excludes source acquisition and dataset preparation.

This case demonstrates exploratory analysis of predicted peptide structures rather than validation of antimicrobial activity classifiers. Class imbalance, peptide length variation, structural prediction quality and sequence redundancy beyond exact identity may influence the results.

### Main outputs

Paths are relative to the case directory:

| Path                                                                       | Contents                                                                                                          |
| -------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| `results/representations/`                                                 | Four numerical CSV matrices, four structural artifact directories and their provenance.                           |
| `results/eda/`                                                             | Exploratory statistics and missingness summaries.                                                                 |
| `results/projections/`                                                     | Four PCA analyses, one UMAP projection and one t-SNE projection, with numerical outputs and provenance.           |
| `results/comparisons/`                                                     | Six pairwise comparison directories with CKA, CCA, Mantel, distance similarity, Procrustes and alignment records. |
| `results/figures/atom_knn_graph.png`                                       | PCA visualization of atom KNN graph features.                                                                     |
| `results/figures/residue_knn_graph.png`                                    | UMAP visualization of residue KNN graph features.                                                                 |
| `results/figures/residue_contact_graph.png`                                | t-SNE visualization of residue contact graph features.                                                            |
| `results/figures/residue_point_cloud.png`                                  | PCA visualization of pooled residue point cloud features.                                                         |
| `results/report/report.html`                                               | Integrated report for interactive inspection.                                                                     |
| `results/report/report.md` and `results/report/summary.json`               | Text and machine-readable summaries.                                                                              |
| `results/pipeline_info/execution_report.html`, `nextflow.log`, `trace.tsv` | Nextflow execution records.                                                                                       |
