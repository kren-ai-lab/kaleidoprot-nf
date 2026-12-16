# DeepSTARR — Large-scale analysis of DNA sequence representations

This KaleidoProt-NF use case demonstrates the integration of externally generated molecular representations into a unified workflow for large-scale exploratory analysis. Using a dataset of 484,030 DNA sequences, it illustrates the ability of KaleidoProt-NF to orchestrate statistical characterization and dimensionality reduction through Ruddy, while automating representation import, identifier alignment, visualization, provenance tracking and reporting using CPU resources.

Three nucleotide representations are considered: position-specific one-hot encoding, dinucleotide frequencies and trinucleotide frequencies. These representations capture different aspects of DNA sequence composition and organization and are analyzed in the context of experimentally measured enhancer activity associated with a developmental core promoter. The analysis includes the entire curated dataset, without subsampling or supervised model training.

---

## Table of contents

- [Dataset](#dataset)
- [Repository structure and data availability](#repository-structure-and-data-availability)
  - [Restore the complete case structure](#restore-the-complete-case-structure)
- [Software environment](#software-environment)
- [Reproduce the workflow](#reproduce-the-workflow)
  - [1. Acquire the DeepSTARR dataset](#1-acquire-the-deepstarr-dataset)
  - [2. Prepare the dataset](#2-prepare-the-dataset)
  - [3. Generate the external nucleotide representations](#3-generate-the-external-nucleotide-representations)
  - [4. Run KaleidoProt-NF](#4-run-kaleidoprot-nf)
- [Reference results](#reference-results)
  - [Representations](#representations)
  - [Dimensionality reduction and descriptive comparison](#dimensionality-reduction-and-descriptive-comparison)
  - [Computational performance](#computational-performance)
  - [Main outputs](#main-outputs)

---

## Dataset

The source is [DeepSTARR manuscript data](https://zenodo.org/records/5502060) ([dataset DOI](https://doi.org/10.5281/zenodo.5502060), [associated publication](https://doi.org/10.1038/s41588-022-01048-5), 2022). The dataset contains nucleotide DNA sequences from _Drosophila melanogaster_ with enhancer activity measurements obtained using UMI-STARR-seq in developmental (Dev) and housekeeping (Hk) core promoter contexts.

All three original partitions are pooled for descriptive analysis, not model evaluation. The response is `Dev_log2_enrichment`, expressed as log2 RNA/DNA enrichment (dimensionless). The Hk measurements and the scaled and quantile-normalized variants of both activities remain available in the original source tables. No additional response transformation is applied.

| Original partition | Source records | Noncanonical exclusions | Consolidated duplicates | Retained sequences |
| ------------------ | -------------: | ----------------------: | ----------------------: | -----------------: |
| Train              |        402,296 |                      18 |                       4 |            402,274 |
| Validation         |         40,570 |                       0 |                       0 |             40,570 |
| Test               |         41,186 |                       0 |                       0 |             41,186 |
| **Total**          |    **484,052** |                  **18** |                   **4** |        **484,030** |

The retained dataset contains 484,030 unique canonical DNA sequences (99.9955% of source records), including 242,015 reverse-complement pairs. Both orientations are retained because positional encodings distinguish sequence orientation. These records should not be interpreted as independent genomic regions. No subsampling, balancing or homology reduction is applied.

| Response statistic | Dev log2 enrichment |
| ------------------ | ------------------: |
| Minimum            |           -4.464020 |
| First quartile     |           -0.677424 |
| Median             |            0.199266 |
| Mean               |            0.347005 |
| Third quartile     |            1.217971 |
| Maximum            |            8.564692 |
| Standard deviation |            1.521056 |

The prepared file, `data/processed_data/sequences.csv`, contains three columns: `id` (stable sequence-derived identifier), `sequence` (DNA sequence), and `label` (Dev log2 enrichment). Exact duplicate sequences with differing measurements are represented by their median Dev activity.

## Repository structure and data availability

The GitHub repository contains the README, scripts, and workflow configuration files. The raw and processed data, numerical representations and computational results are intended to be distributed through Zenodo rather than committed to GitHub. The original DeepSTARR dataset is distributed under CC BY 4.0; retain attribution to the original authors and identify the processing applied in this case.

**Zenodo release DOI:** PENDING

The complete operational structure, after restoring the archived files, is:

```text
examples/use_cases/dna_regulatory_activity/
├── README.md
├── config/                         # GitHub
│   └── deepstarr.yaml
├── notebooks_and_scripts/          # GitHub
│   ├── 01_prepare_sequences.py
│   └── 02_generate_dna_representations.py
├── data/                           # Zenodo
│   ├── raw_dataset/
│   │   ├── DeepSTARR/
│   │   │   ├── Sequences_Train.fa
│   │   │   ├── Sequences_activity_Train.txt
│   │   │   ├── Sequences_Val.fa
│   │   │   ├── Sequences_activity_Val.txt
│   │   │   ├── Sequences_Test.fa
│   │   │   └── Sequences_activity_Test.txt
│   │   └── raw_data_description.xlsx
│   └── processed_data/
│       ├── sequences.csv
│       └── metadata_deepstarr.json
├── results/                        # Zenodo
│   ├── representations/
│   ├── eda/
│   ├── projections/
│   ├── figures/
│   ├── report/
│   └── pipeline_info/
├── nextflow.log                    # Zenodo
└── trace.tsv                       # Zenodo
```

### Restore the complete case structure

Once the Zenodo release is available, download the proposed `dna_regulatory_activity.zip` archive from its record. It should contain a `dna_regulatory_activity/` directory with `data/`, `results/`, `nextflow.log` and `trace.tsv`, preserving their relative paths.

From the root of a fresh KaleidoProt-NF checkout containing this use case, save the downloaded ZIP in `downloads/` and run:

```bash
CASE=examples/use_cases/dna_regulatory_activity
mkdir -p downloads/deepstarr_release
unzip downloads/dna_regulatory_activity.zip -d downloads/deepstarr_release

RELEASE=downloads/deepstarr_release/dna_regulatory_activity
cp -R "$RELEASE/data" "$RELEASE/results" "$CASE/"
cp "$RELEASE/nextflow.log" "$RELEASE/trace.tsv" "$CASE/"
```

Verify the restored files:

```bash
test -f "$CASE/data/processed_data/sequences.csv" &&
test -f "$CASE/data/processed_data/metadata_deepstarr.json" &&
test -f "$CASE/results/representations/one_hot_input.parquet" &&
test -f "$CASE/results/representations/kmer_2_input.parquet" &&
test -f "$CASE/results/representations/kmer_3_input.parquet" &&
test -f "$CASE/results/report/report.html" &&
echo "Reference data and report available"
```

The restored results can be inspected without running the pipeline. Use a separate checkout for reproduction to avoid overwriting the archived outputs. The original DeepSTARR dataset DOI is distinct from the proposed Zenodo release of this demonstration.

## Software environment

Follow the [main KaleidoProt-NF installation instructions](../../../README.md) and activate an environment containing KPNF, Ruddy and the dependencies of the preparation scripts. Reproduction requires both the workflow revision and the case-specific scripts and configuration files. The reference execution completed on 13 December 2026 (Chile local date) on Ubuntu 24.04.5 LTS.

| Component                      | Reference version                          |
| ------------------------------ | ------------------------------------------ |
| KaleidoProt-NF release         | `v0.3.0`                                   |
| KaleidoProt-NF workflow commit | `55183d7bf814c1e40b7bd24ece0ff472322b0e65` |
| KPNF                           | `0.3.0`                                    |
| Ruddy                          | `0.2.2`                                    |
| Python                         | `3.13.18`                                  |
| Java (OpenJDK)                 | `21.0.13.1-condaforge`                     |
| Nextflow                       | `26.10.7` (build 15252)                    |
| NumPy                          | `2.5.5`                                    |
| pandas                         | `3.1.1`                                    |
| Polars                         | `2.2.0`                                    |
| PyArrow                        | `26.0.1`                                   |
| Biopython                      | `1.88`                                     |
| SciPy                          | `1.18.1`                                   |
| scikit-learn                   | `1.9.1`                                    |
| statsmodels                    | `0.15.0`                                   |
| Matplotlib                     | `3.11.2`                                   |
| Pillow                         | `13.0.0`                                   |
| PyYAML                         | `6.0.4`                                    |
| Jinja2                         | `3.1.6`                                    |

The table lists reference components rather than a complete environment lockfile. The reference environment passed `pip check` without broken requirements.

From the repository root, install the local KPNF package and any missing case-specific dependencies in the configured environment:

```bash
python -m pip install -e ./python
python -m pip install biopython==1.88 pyarrow==26.0.1
kpnf --version
ruddy --version
python -m pip check
```

The reference environment was named `kaleidoprot_nf_gpu`, but this case uses CPU execution exclusively. The host reported 32 logical CPUs and 31 GiB of RAM. The reference run used a local executor with eight CPUs and 20 GB of memory in total; both `process_single` and `process_medium` tasks requested eight CPUs and 16 GB, with OpenMP, OpenBLAS and MKL set to eight threads, so the main tasks ran sequentially to limit concurrent memory demand. On smaller machines, cap requests with `process.resourceLimits` as described in the [main README](../../../README.md#run). No GPU or pretrained model weights are required.

## Reproduce the workflow

Run all commands from the KaleidoProt-NF repository root with the software environment activated. Restore the original data from the case archive or obtain the six source files directly from the original DeepSTARR Zenodo record.

### 1. Acquire the DeepSTARR dataset

```bash
CASE=examples/use_cases/dna_regulatory_activity
RAW="$CASE/data/raw_dataset/DeepSTARR"
BASE_URL="https://zenodo.org/records/5502060/files"
mkdir -p "$RAW"

for SPLIT in Train Val Test; do
    curl --fail --location --retry 3 \
        "$BASE_URL/Sequences_${SPLIT}.fa?download=1" \
        -o "$RAW/Sequences_${SPLIT}.fa" || break
    curl --fail --location --retry 3 \
        "$BASE_URL/Sequences_activity_${SPLIT}.txt?download=1" \
        -o "$RAW/Sequences_activity_${SPLIT}.txt" || break
done
```

Verify the downloaded files against the source MD5 checksums:

```bash
(
    cd "$RAW" || exit 1
    md5sum -c <<'CHECKSUMS'
fe474a31c23db2daf7dc4d1fc49a8e5a  Sequences_Train.fa
4e65afa021fd426c74dbf24c31b8bbf9  Sequences_activity_Train.txt
9d1a0e5c9228aa033378af93074109e6  Sequences_Val.fa
5f30e863b2239e4f9ade6e7b81b3ff3c  Sequences_activity_Val.txt
c2d831a6e2cfb9345fa5e52de76bb453  Sequences_Test.fa
011690ca80cf967d56fefd0c1386419f  Sequences_activity_Test.txt
CHECKSUMS
)
```

All six reference downloads matched these checksums. The FASTA records and activity rows correspond by their original order within each partition. The workbook `raw_data_description.xlsx` is a supplementary source description retained in the case archive, not an additional input required by the preparation script.

### 2. Prepare the dataset

```bash
CASE=examples/use_cases/dna_regulatory_activity
python "$CASE/notebooks_and_scripts/01_prepare_sequences.py"
```

The script verifies sequence/activity record counts, source ID uniqueness and finite response values. It normalizes sequences to uppercase, retains sequences of length 249 containing only A, C, G and T, and consolidates exact duplicates using the median response. No exact sequence overlaps were observed between the original partitions. The original partition order is retained, and reverse complements are audited without collapsing them.

IDs use the `seq_` prefix followed by the first 16 hexadecimal characters of the sequence SHA-256 digest. The outputs are `sequences.csv` and `metadata_deepstarr.json` in `data/processed_data/`.

The reference `sequences.csv` SHA-256 is `dd03d3fb53f93f95f06d610f3ffbcad1dd00d118055c64d239ce6990c0df8e88`.

### 3. Generate the external nucleotide representations

```bash
python "$CASE/notebooks_and_scripts/02_generate_dna_representations.py"
```

Sylphy and Roxy are oriented towards protein sequences. Although one-hot encoding and k-mer statistics are general mathematical techniques, their protein-oriented implementations use amino acid alphabets or amino acid-specific properties. This case therefore generates nucleotide encodings externally, using the explicit DNA alphabet `ACGT`.

| Representation | Configuration                                                                     | Features |
| -------------- | --------------------------------------------------------------------------------- | -------: |
| `one_hot`      | Four binary indicators for each of 249 positions                                  |      996 |
| `kmer_2`       | Relative frequencies of all overlapping dinucleotides (248 windows per sequence)  |       16 |
| `kmer_3`       | Relative frequencies of all overlapping trinucleotides (247 windows per sequence) |       64 |

One-hot features use unsigned 8-bit integers; k-mer frequencies use 32-bit floating-point values. K-mers are enumerated in `ACGT` order, with each frequency calculated by dividing its count by the number of overlapping windows. The script processes batches of up to 8,192 sequences and writes Zstandard-compressed Parquet files using PyArrow. Batching reduces memory demand without sampling observations.

The files `one_hot_input.parquet`, `kmer_2_input.parquet` and `kmer_3_input.parquet` are written to `results/representations/`. All contain the original sequence IDs and numerical features, without the response column. The `_input.parquet` suffix distinguishes external input matrices from matrices published by KPNF.

### 4. Run KaleidoProt-NF

```bash
nextflow -log "$CASE/nextflow.log" run . \
    -params-file "$CASE/config/deepstarr.yaml" \
    -work-dir work_deepstarr \
    -with-trace "$CASE/trace.tsv"
```

The YAML defines the following workflow:

| Stage            | Configuration                                                              |
| ---------------- | -------------------------------------------------------------------------- |
| Representation   | Import three external nucleotide matrices using `id` as the alignment key. |
| Characterization | Ruddy exploratory data analysis and PCA for each representation.           |
| Visualization    | Two-dimensional PCA plots configured with continuous Dev activity labels.  |
| Reporting        | Export imported matrices, statistics, PCA results, figures and provenance. |

The workflow uses strict alignment, seed 42, standard projection scaling and five PCA components (`comparison_components: 5`), with two components for visualization. Feature selection and composition are disabled. Nonlinear projections and pairwise representation similarity tests are outside the scope of this execution.

## Reference results

### Representations

| Representation          |    Rows | Numerical features | External input size (MiB) |
| ----------------------- | ------: | -----------------: | ------------------------: |
| One-hot                 | 484,030 |                996 |                     73.65 |
| Dinucleotide frequency  | 484,030 |                 16 |                     10.13 |
| Trinucleotide frequency | 484,030 |                 64 |                     20.06 |

All three imported matrices preserve the original sequence ID set and order. A blockwise audit confirmed exact numerical equality between the external and imported matrices, with no missing or infinite values. Each PCA score table retains all 484,030 IDs and five finite principal components.

### Dimensionality reduction and descriptive comparison

| Representation          |    PC1 |    PC2 | First two PCs | First five PCs | Reported median redundancy |
| ----------------------- | -----: | -----: | ------------: | -------------: | -------------------------: |
| One-hot                 |  0.91% |  0.61% |         1.52% |          2.58% |                     0.3734 |
| Dinucleotide frequency  | 27.63% | 18.74% |        46.37% |         72.64% |                     0.5543 |
| Trinucleotide frequency | 14.76% |  8.83% |        23.59% |         37.05% |                     0.4458 |

The compositional representations concentrate more variance in the first principal components than the higher-dimensional positional encoding. In particular, a two-dimensional one-hot PCA plot summarizes only a small proportion of total standardized feature variance. Neither explained variance nor redundancy establishes predictive performance for enhancer activity.

Pairwise representation similarity metrics (CKA, CCA, Mantel, distance similarity and Procrustes) are not computed. A dense float64 distance matrix for 484,030 observations would require approximately 1.87 TB, or 937 GB in condensed form, before intermediate allocations. The comparison stage is intentionally disabled to avoid this potential quadratic memory cost while retaining the complete dataset. This is a scope decision, not an observed failure of Ruddy.

### Computational performance

The reference Nextflow execution completed all 13 tasks in 2 min 5 s (0.3 CPU hours as reported by Nextflow), with no failed steps. This duration excludes data acquisition, dataset preparation and external encoding.

| Process     | Tasks | Largest reported task duration | Largest reported peak RSS |
| ----------- | ----: | -----------------------------: | ------------------------: |
| KPNF_IMPORT |     3 |                          4.2 s |                    7.4 GB |
| RUDDY_EDA   |     3 |                         31.0 s |                    2.9 GB |
| RUDDY_PCA   |     3 |                         33.4 s |                   11.6 GB |
| KPNF_PLOT   |     3 |                          4.4 s |                  666.9 MB |
| KPNF_REPORT |     1 |                         27.0 s |                   11.9 GB |

Values are task-level measurements from `trace.tsv`, not total host memory peaks or guaranteed resource requirements. The final audit passed, including PNG file integrity, matrix equality and report completeness. The reference run demonstrates full-dataset characterization at this scale; it does not benchmark all optional workflow operations.

### Main outputs

Paths are relative to the case directory:

| Path                                                                       | Contents                                                                         |
| -------------------------------------------------------------------------- | -------------------------------------------------------------------------------- |
| `results/representations/`                                                 | Three external input and three imported Parquet matrices with import provenance. |
| `results/eda/`                                                             | Exploratory statistics, missingness and profiling outputs.                       |
| `results/projections/`                                                     | Three PCA analyses, including scores, loadings and explained variance.           |
| `results/figures/one_hot.png`                                              | PCA visualization of positional nucleotide encoding.                             |
| `results/figures/kmer_2.png`                                               | PCA visualization of dinucleotide frequencies.                                   |
| `results/figures/kmer_3.png`                                               | PCA visualization of trinucleotide frequencies.                                  |
| `results/report/report.html`                                               | Integrated report for interactive inspection.                                    |
| `results/report/report.md` and `results/report/summary.json`               | Text and machine-readable summaries.                                             |
| `results/pipeline_info/execution_report.html`, `nextflow.log`, `trace.tsv` | Nextflow execution records.                                                      |
