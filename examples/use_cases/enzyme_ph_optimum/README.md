# EpHod — Physicochemical characterization and representation integration

This KaleidoProt-NF use case demonstrates the generation, characterization, comparison and composition of protein sequence representations for a potential regression task involving enzyme catalytic optimum pH.

The workflow uses Roxy for physicochemical descriptors, Sylphy for dipeptide TF-IDF encodings and protein language model embeddings, Ruddy for exploratory analysis and representation comparison, and KaleidoProt-NF for orchestration, feature selection, composition, visualization and reporting. The numerical response is used for visualization rather than supervised model training.

---

## Table of contents

- [Dataset](#dataset)
- [Repository structure and data availability](#repository-structure-and-data-availability)
  - [Restore the complete case structure](#restore-the-complete-case-structure)
- [Software environment](#software-environment)
- [Reproduce the workflow](#reproduce-the-workflow)
  - [1. Acquire the EpHod dataset](#1-acquire-the-ephod-dataset)
  - [2. Prepare the dataset](#2-prepare-the-dataset)
  - [3. Run KaleidoProt-NF](#3-run-kaleidoprot-nf)
- [Reference results](#reference-results)
  - [Representations and feature selection](#representations-and-feature-selection)
  - [Dimensionality reduction and representation comparisons](#dimensionality-reduction-and-representation-comparisons)
  - [Computational performance](#computational-performance)
  - [Main outputs](#main-outputs)

---

## Dataset

The source is [EpHod](https://doi.org/10.5281/zenodo.14252615) ([associated publication](https://doi.org/10.1038/s42256-025-01026-6), 2025). The `pHopt_data.csv` table contains enzyme sequences, UniProt accessions, organism names, EC annotations, catalytic optimum pH values, sample weights and original dataset partitions. The organismal environmental pH dataset is not used.

| Original partition |   Records |
| ------------------ | --------: |
| Training           |     7,124 |
| Validation         |       760 |
| Testing            |     1,971 |
| **Total**          | **9,855** |

All three partitions are pooled for exploratory characterization, not predictive evaluation. The response is catalytic optimum pH (`pHopt`), a dimensionless numerical quantity. No response transformation, sample weighting, subsampling or homology reduction is applied in this case.

| Dataset preparation                                |   Records |
| -------------------------------------------------- | --------: |
| Source records                                     |     9,855 |
| Noncanonical sequences containing X (excluded)     |        50 |
| Invalid response values (excluded)                 |         0 |
| Valid records                                      |     9,805 |
| Exact duplicate records (consolidated by sequence) |        81 |
| **Unique retained sequences**                      | **9,724** |

The retained dataset represents 98.67% of source records. Among the valid records, 152 belong to 71 groups of identical sequences; 41 groups contain differing pH values and 24 span more than one original partition. Identical sequences are represented by their median pH annotation. This aggregation summarizes the available measurements and does not establish a unique experimentally validated optimum across assay conditions.

| Statistic          | Length (residues) | Optimum pH |
| ------------------ | ----------------: | ---------: |
| Minimum            |                33 |       1.00 |
| First quartile     |               304 |       6.88 |
| Median             |               397 |       7.50 |
| Mean               |            427.92 |       7.22 |
| Third quartile     |               525 |       8.00 |
| Maximum            |             1,021 |      12.00 |
| Standard deviation |            178.22 |       1.15 |

The prepared file, `data/processed_data/sequences.csv`, contains `id` (stable sequence-derived identifier), `sequence` (canonical amino acid sequence), and `label` (catalytic optimum pH). All retained responses are finite. Source annotations are retained in the original CSV. No additional length filter is applied.

## Repository structure and data availability

The GitHub repository contains the README, preparation script and workflow configuration files. Raw and processed data, numerical representations and computational results are intended to be distributed through Zenodo rather than committed to GitHub, subject to applicable source-data terms. Retain attribution to the original EpHod authors and identify the processing applied in this case.

**Zenodo release DOI:** PENDING

The complete operational structure, after restoring the archived files, is:

```text
examples/use_cases/enzyme_ph_optimum/
├── README.md
├── config/                         # GitHub
│   └── ephod.yaml
├── notebooks_and_scripts/          # GitHub
│   └── 01_prepare_sequences.py
├── data/                           # Zenodo
│   ├── raw_dataset/
│   │   ├── EpHod/
│   │   │   ├── pHopt_data.csv
│   │   │   └── README.txt
│   │   └── raw_data_description.xlsx
│   └── processed_data/
│       ├── sequences.csv
│       └── metadata_EpHod.json
├── results/                        # Zenodo
│   ├── representations/
│   ├── eda/
│   ├── projections/
│   ├── comparisons/
│   ├── selection/
│   ├── compositions/
│   ├── figures/
│   ├── report/
│   └── pipeline_info/
├── nextflow.log                    # Zenodo
└── trace.tsv                       # Zenodo
```

### Restore the complete case structure

Once the Zenodo release is available, download the proposed `enzyme_ph_optimum.zip` archive from its record. It should contain an `enzyme_ph_optimum/` directory with `data/`, `results/`, `nextflow.log` and `trace.tsv`, preserving their relative paths.

From the root of a fresh KaleidoProt-NF checkout containing this use case, save the downloaded ZIP in `downloads/` and run:

```bash
CASE=examples/use_cases/enzyme_ph_optimum
mkdir -p downloads/ephod_release
unzip downloads/enzyme_ph_optimum.zip -d downloads/ephod_release

RELEASE=downloads/ephod_release/enzyme_ph_optimum
cp -R "$RELEASE/data" "$RELEASE/results" "$CASE/"
cp "$RELEASE/nextflow.log" "$RELEASE/trace.tsv" "$CASE/"
```

Verify the restored files:

```bash
test -f "$CASE/data/raw_dataset/EpHod/pHopt_data.csv" &&
test -f "$CASE/data/raw_dataset/EpHod/README.txt" &&
test -f "$CASE/data/raw_dataset/raw_data_description.xlsx" &&
test -f "$CASE/data/processed_data/sequences.csv" &&
test -f "$CASE/results/compositions/roxy_esm2.parquet" &&
test -f "$CASE/results/report/report.html" &&
echo "Reference data and report available"
```

The restored results can be inspected without running the pipeline. Use a separate checkout for reproduction to avoid overwriting the archived outputs. The original EpHod dataset DOI is distinct from the proposed release of this demonstration.

## Software environment

Follow the [main KaleidoProt-NF installation instructions](../../../README.md) and activate an environment containing KPNF, Roxy, Sylphy and Ruddy. Reproduction requires the workflow release and case-specific scripts and configuration files. The reference execution completed on 13 December 2026 (Chile local date).

| Component                | Reference version                          |
| ------------------------ | ------------------------------------------ |
| KaleidoProt-NF release   | `v0.3.0`                                   |
| Git HEAD                 | `55183d7bf814c1e40b7bd24ece0ff472322b0e65` |
| Nextflow script revision | `4fe5496f3e`                               |
| KPNF                     | `0.3.0`                                    |
| Roxy                     | `0.4.0`                                    |
| Sylphy                   | `1.2.2`                                    |
| Ruddy                    | `0.2.2`                                    |
| Python                   | `3.13.18`                                  |
| Java (OpenJDK)           | `21.0.13.1-condaforge`                     |
| Nextflow                 | `26.10.7` (build 15252)                    |
| PyTorch                  | `2.11.0+cu130`                             |
| Transformers             | `4.57.6`                                   |
| Accelerate               | `1.16.0`                                   |
| NumPy                    | `2.5.5`                                    |
| pandas                   | `3.1.1`                                    |
| Polars                   | `2.2.0`                                    |
| PyArrow                  | `26.0.1`                                   |
| SciPy                    | `1.18.1`                                   |
| scikit-learn             | `1.9.1`                                    |
| statsmodels              | `0.15.0`                                   |
| Matplotlib               | `3.11.2`                                   |
| Biopython                | `1.88`                                     |
| openpyxl                 | `3.1.5`                                    |
| UMAP-learn               | `0.6.0`                                    |
| Numba                    | `0.68.1`                                   |
| llvmlite                 | `0.50.0`                                   |
| PyNNDescent              | `0.8.0`                                    |
| PyYAML                   | `6.0.4`                                    |
| Joblib                   | `1.6.0`                                    |
| Jinja2                   | `3.1.6`                                    |
| Pillow                   | `13.0.0`                                   |

The table lists reference components rather than a complete environment lockfile. From the repository root, install the local KPNF package and any missing case-specific dependencies in the configured environment:

```bash
python -m pip install -e ./python
python -m pip install openpyxl==3.1.5 umap-learn==0.6.0
roxy --version
sylphy --version
ruddy --version
kpnf --version
python -m pip check
python -c "import torch; print(torch.cuda.is_available())"
```

The reference environment (`kaleidoprot_nf_gpu`) uses an NVIDIA GeForce RTX 5070 Laptop GPU with 8,151 MiB of reported VRAM, driver `580.196.07` and CUDA 13.0. The host has 31 GiB of RAM. The reference run used a local executor with eight CPUs and 20 GB of system memory; medium tasks requested eight CPUs and 16 GB, and embedding generation four CPUs and 20 GB with one concurrent embedding task, with OpenMP, OpenBLAS and MKL set to eight threads. These were scheduling requests, not hard resource limits. On smaller machines, cap requests with `process.resourceLimits` as described in the [main README](../../../README.md#run). The reference environment passed `pip check`. Model weights must be accessible or cached locally. CPU-only reproduction requires adapting the embedding device and precision and was not validated in this case.

## Reproduce the workflow

Run all commands from the KaleidoProt-NF repository root with the software environment activated. Restore the raw data and source description workbook from the case archive, or retrieve the original source files directly from Zenodo as described below.

### 1. Acquire the EpHod dataset

```bash
CASE=examples/use_cases/enzyme_ph_optimum
RAW="$CASE/data/raw_dataset/EpHod"
BASE_URL="https://zenodo.org/records/14252615/files"
mkdir -p "$RAW"

curl --fail --location --retry 3 \
    "$BASE_URL/pHopt_data.csv?download=1" -o "$RAW/pHopt_data.csv"
curl --fail --location --retry 3 \
    "$BASE_URL/README.txt?download=1" -o "$RAW/README.txt"
```

Verify the source files against the reference MD5 checksums:

```bash
(
    cd "$RAW" || exit 1
    md5sum -c <<'CHECKSUMS'
d5d0887710e70f2aa5153c15178a6d08  pHopt_data.csv
245cc8c890c23c25772c73a60b9a5909  README.txt
CHECKSUMS
)
```

Both reference downloads match these checksums. The preparation script also requires `data/raw_dataset/raw_data_description.xlsx`, which is provided with the case archive.

### 2. Prepare the dataset

```bash
CASE=examples/use_cases/enzyme_ph_optimum
python "$CASE/notebooks_and_scripts/01_prepare_sequences.py"
```

The script validates the source columns and partitions, normalizes amino acid sequences, excludes empty or noncanonical sequences and non-finite responses, and consolidates identical sequences using the median pH. IDs use the `seq_` prefix followed by the first 16 hexadecimal characters of the sequence SHA-256 digest. The outputs are `sequences.csv` and `metadata_EpHod.json` in `data/processed_data/`.

### 3. Run KaleidoProt-NF

```bash
nextflow -log "$CASE/nextflow.log" run . \
    -params-file "$CASE/config/ephod.yaml" \
    -work-dir work_ephod \
    -with-trace "$CASE/trace.tsv"
```

The YAML defines the following workflow:

| Stage                       | Configuration                                                                                                                                                                                                                                                             |
| --------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Representation — Roxy       | `charge` (pH 5, 7 and 9; local window 5; terminal window 10), `global_basic`, `hydrophobicity` (windows 5, 7 and 9; terminal window 10), `functional_residue_content`, and AAindex scales `ANDN920101`, `ARGP820101`, `KYTJ820101`, `FAUJ880104` with terminal window 10. |
| Representation — Sylphy     | Dipeptide TF-IDF encoding (`method: kmers`, `size_kmer: 2`) and `facebook/esm2_t6_8M_UR50D` embeddings (last layer, mean layer aggregation and pooling, CUDA FP16, batch size 4, `max_length: 1024`).                                                                     |
| Characterization            | Ruddy EDA and PCA for all three original representations; PCA for Roxy, t-SNE for dipeptides and UMAP for ESM2 visualizations.                                                                                                                                            |
| Comparison                  | All three pairs of original representations; five comparison components and 99 Mantel permutations.                                                                                                                                                                       |
| Feature selection           | Roxy only: maximum missing fraction 0.0, near-constant threshold 0.99, absolute Spearman correlation threshold 0.90, no feature-count cap.                                                                                                                                |
| Composition                 | Selected Roxy + full ESM2 embedding, strict ID alignment, block scaling and two-dimensional PCA.                                                                                                                                                                          |
| Visualization and reporting | Continuous pH labels; export matrices, statistics, projections, comparison metrics, selection decisions, block metadata, figures and provenance.                                                                                                                          |

The workflow uses random seed 42, standard projection scaling and strict alignment. Charge descriptors are evaluated at fixed pH values independent of the response. The functional residue descriptors are sequence-derived proxies, not experimentally identified catalytic sites. The dipeptide representation is characterized and compared independently and is not included in the composition.

## Reference results

### Representations and feature selection

| Representation                   |  Rows | Numerical features | Missing values | Constant features |
| -------------------------------- | ----: | -----------------: | -------------: | ----------------: |
| Roxy physicochemical descriptors | 9,724 |                335 |              9 |                 7 |
| Dipeptide TF-IDF                 | 9,724 |                400 |              0 |                 0 |
| ESM2-8M                          | 9,724 |                320 |              0 |                 0 |
| Selected Roxy                    | 9,724 |                182 |              0 |                 0 |
| Integrated Roxy + ESM2           | 9,724 |                502 |              0 |                 0 |

All five matrices preserve the complete sequence ID set and original order, exclude the response column and contain no infinite feature values. The original Roxy matrix contains nine missing entries in two ratio descriptors: `functional_residue_content_aromatic_sulfur_ratio` (one) and `functional_residue_content_cys_met_ratio` (eight). The original matrix is retained for characterization, while both columns are excluded by the configured feature selection. The selected and composed matrices contain only finite values.

| Selection decision | Features |
| ------------------ | -------: |
| Retained           |      182 |
| Redundant          |      137 |
| Constant           |        7 |
| Near-constant      |        7 |
| Missing            |        2 |
| **Total**          |  **335** |

Selection preserves the numerical values of the retained Roxy columns before block scaling. The composition combines 182 selected descriptors with all 320 embedding features, retaining all 9,724 proteins with no dropped IDs. No response-dependent selection is applied.

### Dimensionality reduction and representation comparisons

| Representation   |   PC1 |   PC2 | First two PCs | Main visualization |
| ---------------- | ----: | ----: | ------------: | ------------------ |
| Roxy             | 17.0% | 11.9% |         28.9% | PCA                |
| Dipeptide TF-IDF |  3.4% |  2.5% |          5.9% | t-SNE              |
| ESM2-8M          | 11.0% |  8.9% |         19.9% | UMAP               |
| Roxy + ESM2      |  9.6% |  8.2% |         17.8% | PCA                |

Percentages are approximate, based on the rounded report values, and refer to PCA rather than explained variance of nonlinear projections. The first five PCs explain approximately 49.3%, 10.4% and 35.0% of variance for Roxy, dipeptide TF-IDF and ESM2, respectively. The composition PCA uses two components.

| Representation pair     | Linear CKA | CCA r1 | Mantel r | Mantel p | Distance rho | Procrustes |
| ----------------------- | ---------: | -----: | -------: | -------: | -----------: | ---------: |
| Roxy / ESM2             |      0.332 |  0.892 |    0.294 |    0.010 |        0.296 |      0.243 |
| Roxy / dipeptide TF-IDF |      0.511 |  0.972 |    0.509 |    0.010 |        0.515 |      0.421 |
| Dipeptide TF-IDF / ESM2 |      0.567 |  0.947 |    0.597 |    0.010 |        0.576 |      0.472 |

All comparisons include 9,724 aligned proteins. Dipeptide TF-IDF and ESM2 show the highest linear CKA and distance agreement, while Roxy and dipeptide TF-IDF show the highest first canonical correlation. These metrics capture different aspects of representation similarity. The Mantel p-values reflect the 99-permutation resolution and are descriptive, without multiple-testing adjustment in this summary.

All six projection tables retain the complete ID set with finite numerical coordinates. The four figures contain 9,724 labelled observations each. This case demonstrates exploratory characterization and representation preparation, not predictive performance or validated causal relationships with catalytic pH. Sequence homology, source annotation quality and assay conditions may influence the results. For supervised evaluation, establish independent partitions and fit data-dependent encodings, selection and scaling on training data only.

### Computational performance

The reference Nextflow execution completed all 25 tasks in 8 min 10 s (0.5 CPU hours as reported by Nextflow), with no failed workflow steps. This duration excludes data acquisition and dataset preparation.

| Process                        | Tasks | Largest reported task duration | Largest reported peak RSS |
| ------------------------------ | ----: | -----------------------------: | ------------------------: |
| ROXY_COMPUTE                   |     1 |                         30.4 s |                  282.6 MB |
| SYLPHY_ENCODE                  |     1 |                          1.5 s |                  298.9 MB |
| SYLPHY_EMBED                   |     1 |                           30 s |                    1.5 GB |
| RUDDY_EDA                      |     3 |                          2.1 s |                    352 MB |
| RUDDY_PCA / RUDDY_PCA_COMPOSED |     4 |                          1.2 s |                  491.4 MB |
| RUDDY_PROJECT                  |     2 |                           12 s |                  562.5 MB |
| RUDDY_COMPARE                  |     3 |                     2 min 15 s |                    5.3 GB |

Values are task-level measurements from `trace.tsv`, not total host or GPU memory peaks or guaranteed resource requirements. The embedding duration may depend on cache availability. Pairwise comparisons dominate the recorded task durations.

### Main outputs

Paths are relative to the case directory:

| Path                                                                       | Contents                                                              |
| -------------------------------------------------------------------------- | --------------------------------------------------------------------- |
| `results/representations/`                                                 | Three original Parquet matrices with provenance.                      |
| `results/eda/`                                                             | Exploratory statistics, missingness and profiling outputs.            |
| `results/projections/`                                                     | Four PCA analyses, one t-SNE and one UMAP projection with provenance. |
| `results/comparisons/`                                                     | Three pairwise comparison directories and corresponding provenance.   |
| `results/selection/roxy_esm2__roxy_ph_descriptors.selection.csv`           | Per-feature selection decisions and reasons.                          |
| `results/selection/roxy_esm2__roxy_ph_descriptors.selected.parquet`        | Selected 182-feature descriptor matrix.                               |
| `results/compositions/roxy_esm2.parquet`                                   | Integrated 502-feature matrix with block metadata and provenance.     |
| `results/figures/roxy_ph_descriptors.png`                                  | PCA visualization of Roxy descriptors.                                |
| `results/figures/sylphy_kmer_2.png`                                        | t-SNE visualization of dipeptide TF-IDF.                              |
| `results/figures/esm2_8m.png`                                              | UMAP visualization of ESM2 embeddings.                                |
| `results/figures/comp__roxy_esm2.png`                                      | PCA visualization of the composition.                                 |
| `results/report/report.html`                                               | Integrated report for interactive inspection.                         |
| `results/report/report.md` and `results/report/summary.json`               | Text and machine-readable summaries.                                  |
| `results/pipeline_info/execution_report.html`, `nextflow.log`, `trace.tsv` | Nextflow execution records.                                           |
