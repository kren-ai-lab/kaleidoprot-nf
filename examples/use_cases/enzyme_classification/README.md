# Human enzymes — Multiclass functional characterization and representation composition

This KaleidoProt-NF use case demonstrates the acquisition, characterization, comparison and composition of protein sequence representations for a potential multiclass enzyme classification task.

The response variable is the first-level Enzyme Commission (EC) class. The workflow uses SilkRoute for acquisition, Roxy for descriptors, Sylphy for amino acid frequencies and protein language model embeddings, Ruddy for exploratory analysis and representation comparison, and KaleidoProt-NF for orchestration, selection, composition and reporting.

---

## Table of contents

- [Dataset](#dataset)
- [Repository structure and data availability](#repository-structure-and-data-availability)
  - [Restore the complete case structure](#restore-the-complete-case-structure)
- [Software environment](#software-environment)
- [Reproduce the workflow](#reproduce-the-workflow)
  - [1. Acquire the human enzyme dataset](#1-acquire-the-human-enzyme-dataset)
  - [2. Prepare the dataset](#2-prepare-the-dataset)
  - [3. Run KaleidoProt-NF](#3-run-kaleidoprot-nf)
- [Reference results](#reference-results)
  - [Representations and feature selection](#representations-and-feature-selection)
  - [Dimensionality reduction and representation comparisons](#dimensionality-reduction-and-representation-comparisons)
  - [Main outputs](#main-outputs)

---

## Dataset

The source is [UniProtKB/Swiss-Prot](https://www.uniprot.org/), restricted to reviewed human proteins (_Homo sapiens_, taxonomy ID `9606`) with enzyme classification annotations. The human scope is relevant to biomedical research, without implying that all included enzymes are therapeutic targets.

SilkRoute retrieved 4,028 entries on 11 December 2026. The acquisition excludes entries annotated as fragments, does not request additional isoforms, and restricts sequence length to 50–1022 amino acids. The upper bound accommodates ESM2’s configured limit of 1024 tokens, including two special tokens.

| Dataset preparation                        |   Records |
| ------------------------------------------ | --------: |
| Source entries                             |     4,028 |
| Multiple first-level EC classes (excluded) |       146 |
| Noncanonical sequences (excluded)          |        16 |
| Exact duplicate records (consolidated)     |         5 |
| **Unique retained sequences**              | **3,861** |

All 3,861 unique sequences contain canonical amino acids and range from 98 to 1022 residues. The annotation table retains 3,866 accessions.

| Label     | EC class        |  Proteins | Percentage | Median length (aa) |
| --------- | --------------- | --------: | ---------: | -----------------: |
| 1         | Oxidoreductases |       473 |     12.25% |                421 |
| 2         | Transferases    |     1,525 |     39.50% |                465 |
| 3         | Hydrolases      |     1,488 |     38.54% |              444.5 |
| 4         | Lyases          |       107 |      2.77% |                364 |
| 5         | Isomerases      |       122 |      3.16% |                377 |
| 6         | Ligases         |       101 |      2.62% |                589 |
| 7         | Translocases    |        45 |      1.17% |                513 |
| **Total** |                 | **3,861** |   **100%** |            **453** |

The prepared file, `data/processed_data/sequences.csv`, contains `id` (stable sequence-derived identifier), `sequence` (amino acid sequence), and `label` (categorical EC class, 1–7). `sequence_annotations.csv` preserves the original EC annotations and source accessions.

## Repository structure and data availability

The GitHub repository contains the README, preparation script, and workflow configuration files. The raw and processed data, numerical representations, and computational results are intended to be distributed through Zenodo rather than committed to GitHub, subject to applicable source-data terms.

**Zenodo release DOI:** PENDING

The complete operational structure, after restoring the archived files, is:

```text
examples/use_cases/enzyme_classification/
├── README.md
├── config/                         # GitHub
│   ├── silkroute_human_enzymes.yaml
│   └── human_enzymes.yaml
├── notebooks_and_scripts/          # GitHub
│   └── 01_prepare_sequences.py
├── data/                           # Zenodo
│   ├── raw_dataset/
│   │   ├── uniprot/
│   │   │   ├── uniprot_results.csv
│   │   │   ├── metadata.json
│   │   │   └── run_summary.yml
│   │   └── uniprot.provenance.json
│   └── processed_data/
│       ├── sequences.csv
│       ├── sequence_annotations.csv
│       └── metadata_human_enzymes.json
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

Once the Zenodo release is available, download the proposed `enzyme_classification.zip` archive from its record. It should contain an `enzyme_classification/` directory with `data/`, `results/`, `nextflow.log`, and `trace.tsv`, preserving their relative paths.

From the root of a fresh KaleidoProt-NF checkout containing this use case, save the downloaded ZIP in `downloads/` and run:

```bash
CASE=examples/use_cases/enzyme_classification
mkdir -p downloads/human_enzymes_release
unzip downloads/enzyme_classification.zip -d downloads/human_enzymes_release

RELEASE=downloads/human_enzymes_release/enzyme_classification
cp -R "$RELEASE/data" "$RELEASE/results" "$CASE/"
cp "$RELEASE/nextflow.log" "$RELEASE/trace.tsv" "$CASE/"
```

Verify the restored files:

```bash
test -f "$CASE/data/raw_dataset/uniprot/uniprot_results.csv" &&
test -f "$CASE/data/raw_dataset/uniprot/metadata.json" &&
test -f "$CASE/data/processed_data/sequences.csv" &&
test -f "$CASE/data/processed_data/sequence_annotations.csv" &&
test -f "$CASE/data/processed_data/metadata_human_enzymes.json" &&
test -f "$CASE/results/report/report.html" &&
echo "Reference data and report available"
```

Inspect restored results without running the pipeline. Use a separate checkout for reproduction and retain the original source metadata and provenance. Use the archived source snapshot to reproduce the exact reference dataset.

## Software environment

Follow the [main KaleidoProt-NF installation instructions](../../../README.md) and activate an environment containing KPNF, Roxy, Sylphy and Ruddy. SilkRoute is additionally required for data acquisition and the preparation script's software metadata. Reproduction requires both the tagged workflow and the case-specific script and configuration files provided in this directory. The reference execution completed on 12 December 2026 (Chile local date) using the following core software versions:

| Component              | Reference version                  |
| ---------------------- | ---------------------------------- |
| KaleidoProt-NF release | `v0.3.0`                           |
| KPNF                   | `0.3.0`                            |
| SilkRoute              | `0.2.0`                            |
| Roxy                   | `0.4.0`                            |
| Sylphy                 | `1.2.2`                            |
| Ruddy                  | `0.2.2`                            |
| Python                 | `3.13.18`                          |
| Java (OpenJDK)         | `21.0.13.1-condaforge`             |
| Nextflow               | `26.10.7`                          |
| PyTorch                | `2.11.0+cu130`                     |
| pandas                 | `3.1.1`                            |
| GPU                    | NVIDIA GeForce RTX 5070 Laptop GPU |
| CUDA build             | `13.0`                             |

Use the numerical and plotting dependencies declared by the workflow. The table is not a complete environment lockfile.

From the repository root, install the local KPNF package and the case-specific acquisition dependency in the configured environment:

```bash
python -m pip install -e ./python
python -m pip install silkroute==0.2.0
silkroute --version
kpnf --version
python -m pip check
python -c "import torch; print(torch.cuda.is_available())"
```

The environment was named `kaleidoprot_nf_gpu`. The reference run used a local executor with 24 CPU cores and 20 GB of system memory; ESM2 requested four cores and 20 GB, with one concurrent embedding process. On smaller machines, cap requests with `process.resourceLimits` as described in the [main README](../../../README.md#run). Model weights must be accessible or cached locally. On CPU-only systems, adapt `device` and `precision` to `cpu` and `fp32`. Hardware, precision and software versions may affect numerical reproducibility.

## Reproduce the workflow

Run all commands from the KaleidoProt-NF repository root with the software environment activated. Use the archived raw data and start at step 2 to regenerate the reference dataset, or start at step 1 to obtain a new snapshot of UniProtKB. A live query can return different entries as the database is updated.

### 1. Acquire the human enzyme dataset

The SilkRoute descriptor `config/silkroute_human_enzymes.yaml` uses schema `workflow-v1`, protein modality, and `query_first` mode with UniProt as the primary source. The query is:

```text
(reviewed:true) AND (organism_id:9606) AND (fragment:false)
AND (length:[50 TO 1022]) AND (ec:*)
```

```bash
CASE=examples/use_cases/enzyme_classification

silkroute workflow validate-config "$CASE/config/silkroute_human_enzymes.yaml"
silkroute workflow run --config "$CASE/config/silkroute_human_enzymes.yaml"
```

The descriptor exports sequences, accession and functional annotations as CSV with metadata, summary and provenance. Enrichment and additional isoforms are disabled. The reference retrieval returned 4,028 records over nine pages (HTTP 200; 23.78 s). The exported `fragment` field is empty; exclusion is based on the query filter.

### 2. Prepare the dataset

```bash
CASE=examples/use_cases/enzyme_classification
python "$CASE/notebooks_and_scripts/01_prepare_sequences.py"
```

The script validates source accessions, taxonomy, review status, sequence alphabet and length. It parses JSON-serialized EC annotations, accepting partial and preliminary EC numbers with an unambiguous first-level class. Sequences associated with multiple first-level classes are excluded; exact duplicates with consistent labels are consolidated.

IDs use the `seq_` prefix followed by the first 16 hexadecimal characters of the SHA-256 digest of the canonical sequence. The outputs are `sequences.csv`, `sequence_annotations.csv` and `metadata_human_enzymes.json` in `data/processed_data/`. The script also accepts `--input` and `--output-dir`. Metadata record the acquisition descriptor and input checksums, preparation criteria, exclusions, class and length distributions, and output checksums.

### 3. Run KaleidoProt-NF

```bash
nextflow -log "$CASE/nextflow.log" run . \
    -params-file "$CASE/config/human_enzymes.yaml" \
    -work-dir work_human_enzymes \
    -with-trace "$CASE/trace.tsv"
```

The YAML defines the following workflow:

| Stage                   | Configuration                                                                                                                                                                                       |
| ----------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Representation — Roxy   | AAindex scales `ANDN920101` and `KYTJ820101` with terminal window 5; entropy/complexity with window 5 and threshold 1.5; pseudo-AAC with `lam: 3`, `w: 0.05` and default properties.                |
| Representation — Sylphy | Amino acid frequency encoding (20 features) and `facebook/esm2_t6_8M_UR50D` embeddings (320 features; last layer, mean layer aggregation and pooling, CUDA FP16, batch size 4, `max_length: 1024`). |
| Characterization        | Ruddy exploratory data analysis (EDA) and PCA statistics for all three original representations; two-dimensional PCA, t-SNE and UMAP visualizations.                                                |
| Comparison              | All three pairs of original representations; linear CKA, CCA, Mantel correlation, distance similarity and Procrustes; `comparison_components: 5`, 99 Mantel permutations.                           |
| Feature selection       | Unsupervised filtering of Roxy in both compositions: maximum missing fraction 0.0, near-constant threshold 0.99, absolute Spearman correlation threshold 0.90, no feature-count cap.                |
| Composition             | Selected Roxy + amino acid frequencies, and selected Roxy + ESM2; strict ID alignment and block scaling.                                                                                            |
| Reporting               | Export matrices, statistics, figures, comparison results, selection decisions, block metadata and provenance in a unified report.                                                                   |

The workflow uses seed 42, categorical labels, two-dimensional projections and standard projection scaling. The original matrices are retained for individual characterization and comparison. Block scaling balances blocks of different dimensionality.

## Reference results

### Representations and feature selection

| Representation                         |  Rows | Numerical features |
| -------------------------------------- | ----: | -----------------: |
| Roxy physicochemical descriptors       | 3,861 |                 58 |
| Sylphy amino acid frequency            | 3,861 |                 20 |
| ESM2-8M                                | 3,861 |                320 |
| Selected Roxy (in each composition)    | 3,861 |                 46 |
| Integrated Roxy + amino acid frequency | 3,861 |                 66 |
| Integrated Roxy + ESM2                 | 3,861 |                366 |

All seven feature matrices (three original, two selected and two composed) preserve the complete set and order of sequence IDs, contain no response column, and have no missing or infinite feature values. Both compositions retain all 3,861 proteins with no dropped IDs.

Selection retains 46 of 58 Roxy columns, excluding two constant AAindex minima, two near-constant maxima and eight redundant features. `valid_residue_count` is redundant with `length` (absolute Spearman correlation 1.0). The retained `pseaac_feature_sum` has negligible numerical variance (approximately 2.57e-33), illustrating that numerical integrity alone does not establish feature informativeness.

### Dimensionality reduction and representation comparisons

| Representation              | Main visualization | Variance explained by PC1 + PC2 |
| --------------------------- | ------------------ | ------------------------------: |
| Roxy                        | PCA                |                          30.25% |
| Amino acid frequency        | t-SNE              |                          28.71% |
| ESM2-8M                     | UMAP               |                          19.19% |
| Roxy + amino acid frequency | PCA                |                          25.22% |
| Roxy + ESM2                 | UMAP               |                          18.37% |

Percentages refer to PCA statistics, not explained variance of t-SNE or UMAP. The figures use categorical EC labels.

| Representation pair            | Linear CKA | CCA r1 | Mantel r | Mantel p | Distance rho | Procrustes |
| ------------------------------ | ---------: | -----: | -------: | -------: | -----------: | ---------: |
| Roxy / ESM2-8M                 |      0.337 |  0.885 |    0.314 |    0.010 |        0.342 |      0.252 |
| Roxy / amino acid frequency    |      0.598 |  0.969 |    0.682 |    0.010 |        0.657 |      0.517 |
| Amino acid frequency / ESM2-8M |      0.495 |  0.940 |    0.468 |    0.010 |        0.470 |      0.407 |

All comparisons use 3,861 aligned proteins. Roxy and amino acid frequency show the highest linear CKA. Similarity metrics do not measure classification performance or establish complementarity. Mantel p-values reflect the 99-permutation resolution.

The reference execution completed all 30 tasks in 2 min 11 s, generated five figures and passed all 12 integrity checks. Class imbalance, length variation and homology may influence the exploratory results. For supervised prediction, use independent partitions and fit preprocessing on training data only.

### Main outputs

Paths are relative to the case directory:

| Path                                                                       | Contents                                                                                                            |
| -------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `results/representations/`                                                 | Three original Parquet matrices with their provenance.                                                              |
| `results/eda/`                                                             | Exploratory statistics and missingness summaries.                                                                   |
| `results/projections/`                                                     | Five PCA analyses, one t-SNE projection and two UMAP projections with numerical outputs and provenance.             |
| `results/comparisons/`                                                     | Three pairwise comparison directories with CKA, CCA, Mantel, distance similarity, Procrustes and alignment records. |
| `results/selection/`                                                       | Two selected Roxy matrices and corresponding `*.selection.csv` reports with per-feature decisions and reasons.      |
| `results/compositions/roxy_aa_frequency.parquet`                           | Integrated 66-feature matrix with block metadata.                                                                   |
| `results/compositions/roxy_esm2.parquet`                                   | Integrated 366-feature matrix with block metadata.                                                                  |
| `results/figures/`                                                         | Five categorical plots: two PCA, one t-SNE and two UMAP.                                                            |
| `results/report/report.html`                                               | Integrated report for interactive inspection.                                                                       |
| `results/report/report.md` and `summary.json`                              | Text and machine-readable summaries (both under `results/report/`).                                                 |
| `results/pipeline_info/execution_report.html`, `nextflow.log`, `trace.tsv` | Nextflow execution records.                                                                                         |
