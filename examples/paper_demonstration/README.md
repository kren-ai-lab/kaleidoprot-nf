# KaleidoProt-NF — Antibacterial Peptide Demonstrative Case

This directory contains the **PTPAMP antibacterial peptide classification demonstrative case** for KaleidoProt-NF (KPNF). It illustrates an integrated workflow for generating and characterizing molecular representations, constructing a homology-aware benchmark, and comparing sequence-based machine learning (ML) with structure-based geometric deep learning (GDL) on the same held-out peptides.

KaleidoProt-NF orchestrates Roxy, Sylphy, Eris and Ruddy through Nextflow. Standalone Python scripts handle dataset preparation, ESMFold structure prediction, complementary Eris analysis, homology reduction, model training and the final predictive comparison. Step 03 is orchestrated by Nextflow.

- **Dataset:** PTPAMP.
- **Task:** binary antibacterial peptide classification (`1` = antibacterial; `0` = non-antibacterial).
- **Input dataset:** 891 unique peptides (297 positive, 594 negative) and 891 ESMFold-predicted structures.
- **Representations:** one Roxy descriptor set, four Sylphy PLM embeddings and ten Eris structural representations.
- **Characterization:** exploratory data analysis (EDA), PCA statistics for nine feature tables and four UMAP projections for PLM embeddings, using Ruddy through KPNF, plus twelve complementary Eris analysis figures.
- **Homology control:** MMseqs2; 618 representative peptides, shared train/validation/test assignments.
- **Predictive benchmark:** 20 sequence-based ML candidates and 19 structure-based GDL candidates.

## Table of contents

- [Directory layout and data availability](#directory-layout-and-data-availability)
  - [Restore the complete case structure](#restore-the-complete-case-structure)
- [Installation and environment setup](#installation-and-environment-setup)
- [Workflow and execution order](#workflow-and-execution-order)
- [Data preparation](#data-preparation)
- [Representation generation and characterization with KaleidoProt-NF](#representation-generation-and-characterization-with-kaleidoprot-nf)
- [Homology reduction and fixed partitions](#homology-reduction-and-fixed-partitions)
- [Sequence-based ML benchmark](#sequence-based-ml-benchmark)
- [Structure-based GDL benchmark](#structure-based-gdl-benchmark)
- [ML versus GDL comparison](#ml-versus-gdl-comparison)
- [Reference results](#reference-results)

## Directory layout and data availability

Unless otherwise indicated, paths in this guide are relative to **`examples/paper_demonstration/`**, not the KaleidoProt-NF repository root. Nextflow commands are explicitly run from the repository root.

The GitHub repository is intended to contain this README, the workflow configuration, and the Python scripts with their helper modules. The raw and processed data, predicted structures, numerical representations, native structural artifacts, figures, reports, trained models, checkpoints and execution records are intended to be distributed through Zenodo instead of being committed to GitHub.

**Zenodo release DOI:** PENDING

The complete operational layout after restoring the archived files is shown below.

```text
paper_demonstration/
├── README.md                         # GitHub
├── config/                           # GitHub
│   └── ptpamp_gpu.yaml               # Inputs, representation and analysis configuration
├── data/                             # Zenodo
│   ├── raw_dataset/
│   │   ├── PTPAMP/                   # Original positive/negative FASTA files
│   │   └── raw_data_description.xlsx
│   └── processed_data/
│       ├── antibacterial_sequences/
│       │   ├── sequences.csv         # id, sequence, label
│       │   └── metadata_PTPAMP.json
│       └── antibacterial_structures/
│           ├── manifest.csv          # id, path (PDB paths relative to manifest directory)
│           ├── metadata_esmfold.json
│           ├── structure_summary.csv
│           └── structures/           # <sequence_id>.pdb
├── notebooks_and_scripts/            # GitHub
│   ├── 01_prepare_sequences.py
│   ├── 02_generate_structures_esmfold.py
│   ├── 04_representation_analysis_eris.py
│   ├── 05_homology_reduction_and_split.py
│   ├── 06_train_homology_aware_classifier_ml.py
│   ├── 07_train_homology_aware_classifier_gdl.py
│   ├── 08_comparison_classifiers.py
│   ├── commons_functions/            # Processing and benchmark implementations
│   └── utils/                        # Shared parsing and utility functions
├── results_gpu/                      # Zenodo
│   ├── representations/              # Feature tables and native Eris artifacts
│   ├── eda/                          # Exploratory statistics and provenance
│   ├── projections/                  # PCA statistics and UMAP coordinates
│   ├── figures/                      # KPNF plots and complementary Eris analysis PNGs
│   ├── report/                       # Self-contained HTML, Markdown, figures and summary JSON
│   ├── pipeline_info/                # Nextflow execution report
│   ├── homology/                     # MMseqs2 clusters and fixed partitions
│   ├── training/
│   │   ├── ml/                       # ML metrics, models and predictions
│   │   └── gdl/                      # GDL metrics, checkpoints and predictions
│   └── comparison_ml_vs_gdl/          # Paired comparison and diagnostic figures
├── nextflow_gpu.log                  # Zenodo: Nextflow run log
└── trace_gpu.tsv                     # Zenodo: task-level execution trace
```

Keep `commons_functions/` and `utils/` with the scripts, as they contain the implementations required by the workflow. Step 03 is the Nextflow execution defined by the two files in `config/`; it does not require a separate Python entry point. All other steps use standalone Python scripts in `notebooks_and_scripts/`.

### Restore the complete case structure

Once the Zenodo release is available, download the proposed `paper_demonstration.zip` archive from its record. The archive is intended to contain a top-level `paper_demonstration/` directory with `data/`, `results_gpu/`, `nextflow_gpu.log` and `trace_gpu.tsv`. Retain the original relative paths.

From the repository root, in a checkout containing the case README, scripts and configuration, save the downloaded ZIP under `downloads/` and run:

```bash
CASE=examples/paper_demonstration
mkdir -p downloads/ptpamp_release
unzip downloads/paper_demonstration.zip -d downloads/ptpamp_release

RELEASE=downloads/ptpamp_release/paper_demonstration
cp -R "$RELEASE/data" "$RELEASE/results_gpu" "$CASE/"
cp "$RELEASE/nextflow_gpu.log" "$RELEASE/trace_gpu.tsv" "$CASE/"
```

Verify the restored files:

```bash
test -f "$CASE/data/processed_data/antibacterial_sequences/sequences.csv" &&
test -f "$CASE/data/processed_data/antibacterial_structures/manifest.csv" &&
test -f "$CASE/results_gpu/report/report.html" &&
test -f "$CASE/results_gpu/homology/splits/benchmark_assignments.csv" &&
test -f "$CASE/results_gpu/training/ml/training_metadata.json" &&
test -f "$CASE/results_gpu/training/gdl/training_metadata.json" &&
test -f "$CASE/results_gpu/comparison_ml_vs_gdl/comparison_manifest.json" &&
echo "Reference data and results available"
```

The restored reports and results can be inspected without running any computation. For an independent reproduction, use a separate copy of the case with the original source inputs or prepared data and an initially empty `results_gpu/`. Do not overwrite archived reference results.

## Installation and environment setup

The main repository provides the Nextflow pipeline and its installation requirements. Follow the [main KaleidoProt-NF README](../../README.md) and dependency declarations (`envs/requirements.txt` and the Python package under `python/`). The reference workflow uses release `v0.3.0`, commit `55183d7bf814c1e40b7bd24ece0ff472322b0e65`. Reproduction requires both the tagged workflow and the case-specific scripts and configuration provided in this directory.

The downstream benchmark also requires NumPy, pandas, PyArrow, scikit-learn, SciPy, Matplotlib, Biopython, openpyxl, PyTorch, PyTorch Geometric, and MMseqs2.

### Reference environment

| Component              | Reference version or setting                                  |
| ---------------------- | ------------------------------------------------------------- |
| Operating system       | Linux x86_64                                                  |
| Python                 | 3.13.18                                                       |
| Java (OpenJDK)         | 21.0.13.1-condaforge                                          |
| Nextflow               | 26.10.7 (build 15252)                                         |
| KaleidoProt-NF release | `v0.3.0`                                                      |
| KPNF Python CLI        | 0.3.0                                                         |
| Roxy                   | 0.4.0                                                         |
| Sylphy                 | 1.2.2                                                         |
| Eris                   | 0.3.2                                                         |
| Ruddy                  | 0.2.2                                                         |
| NumPy                  | 2.5.5                                                         |
| pandas                 | 3.1.1                                                         |
| Polars                 | 2.2.0                                                         |
| PyArrow                | 26.0.1                                                        |
| SciPy                  | 1.18.1                                                        |
| scikit-learn           | 1.9.1                                                         |
| Matplotlib             | 3.11.2                                                        |
| Biopython              | 1.88                                                          |
| openpyxl               | 3.1.5                                                         |
| joblib                 | 1.6.0                                                         |
| Accelerate             | 1.16.0                                                        |
| Transformers           | 4.57.6                                                        |
| ESM                    | 3.4.2                                                         |
| PyTorch                | 2.11.0+cu130                                                  |
| PyTorch Geometric      | 2.8.1                                                         |
| MMseqs2                | 15-6f452+ds-2                                                 |
| GPU                    | NVIDIA GeForce RTX 5070 Laptop GPU (approximately 8 GiB VRAM) |
| CUDA build             | 13.0                                                          |
| NVIDIA driver          | 580.196.07                                                    |
| statsmodels            | 0.15.0                                                        |
| UMAP-learn             | 0.6.0                                                         |
| Numba                  | 0.68.1                                                        |
| llvmlite               | 0.50.0                                                        |
| PyNNDescent            | 0.8.0                                                         |
| Jinja2                 | 3.1.6                                                         |
| MarkupSafe             | 3.0.4                                                         |
| PyYAML                 | 6.0.4                                                         |
| NetworkX               | 3.7                                                           |
| einops                 | 0.8.2                                                         |

The reference environment passed `python -m pip check`. The optional `torch-scatter` and `torch-sparse` packages were not installed in the reference environment; the reported benchmark completed with PyTorch Geometric 2.8.1.

### Additional dependencies

From the repository root, after activating the corresponding Python environment, ensure that the additional packages required for data preparation, pretrained model execution, and GDL training are installed:

```bash
python -m pip install -e ./python
python -m pip install accelerate==1.16.0 openpyxl==3.1.5 biopython==1.88 torch-geometric==2.8.1 umap-learn==0.6.0
```

MMseqs2 is an external command-line dependency required for homology clustering in step 05. It must be available on `PATH` and can be installed using Conda:

```bash
conda install -c conda-forge -c bioconda mmseqs2
```

The MMseqs2 version used in the reference execution is recorded in `results_gpu/homology/homology_metadata.json`. The commands above are dependency installation examples, not a complete environment lockfile; use the reference versions when reproducing the benchmark.

### Verify the installation

Activate the environment used for the workflow (`kaleidoprot_nf_gpu` in the reference execution) and verify the command-line tools and Python dependency compatibility:

```bash
conda activate kaleidoprot_nf_gpu

java -version
nextflow -version
mmseqs version
python -m pip check
```

Verify the installed packages and GPU availability in the same environment. Record the Git revision with `git rev-parse HEAD` from the repository root.

```bash
python - <<'PY'
import sys
from importlib.metadata import version
import torch

print("Python:", sys.version.split()[0])
for package in (
    "kpnf", "roxylib", "sylphy", "erislib", "ruddy",
    "numpy", "pandas", "polars", "pyarrow", "scipy", "scikit-learn",
    "matplotlib", "biopython", "openpyxl", "joblib", "accelerate",
    "transformers", "esm", "torch", "torch-geometric",
):
    print(f"{package}: {version(package)}")

print("CUDA build:", torch.version.cuda)
print("GPU available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY
```

### Computational requirements

GPU availability requires compatible NVIDIA hardware and drivers, not just a CUDA-enabled PyTorch build.

The reference execution uses CUDA for ESM2, ESM-C, and ProtBERT embeddings and GDL training, while ProtT5 embeddings and classical ML run on CPU. Changes in hardware, computational device, numerical precision, or package versions may affect numerical reproducibility.

Pretrained model weights must be available locally or downloaded by the corresponding tools. Structure prediction with ESMFold is a separate step ([Data preparation](#data-preparation)).

### Running the scripts

Activate the Python environment before executing any step. Jupyter and IPython are not required. Commands for Python scripts in this guide are run from `examples/paper_demonstration/`; Nextflow commands are run from the repository root. The scripts resolve default paths relative to their own location and expose configurable paths through `--help`.

```bash
python notebooks_and_scripts/05_homology_reduction_and_split.py --help
```

Use a new or empty output directory for independent homology, training and comparison experiments. For a complete reproduction, use an isolated repository/case copy with the same directory layout, the reference revision, the prepared inputs and an initially empty `results_gpu/`. This keeps the default paths consistent, including those consumed by the comparison helper.

## Workflow and execution order

```text
01 Prepare PTPAMP sequences
             │
02 Predict structures with ESMFold
             │
03 Run KaleidoProt-NF (Nextflow)
   Roxy · Sylphy · Eris · Ruddy
   Representations + EDA + PCA/UMAP + report
             │
04 Complementary Eris representation analysis
             │
05 Reduce homology and create fixed partitions
             │
     ┌───────┴────────┐
     │                │
06 Train ML       07 Train GDL
   (Roxy/Sylphy)     (Eris artifacts)
     │                │
     └───────┬────────┘
             │
08 Compare ML vs. GDL
```

| Step | Entry point                                 | Main output                                               |
| ---- | ------------------------------------------- | --------------------------------------------------------- |
| 01   | `01_prepare_sequences.py`                   | Curated sequences and dataset metadata                    |
| 02   | `02_generate_structures_esmfold.py`         | Predicted structures, structure summary and metadata      |
| 03   | `config/ptpamp_gpu.yaml` + Nextflow         | Representations, characterization, provenance and report  |
| 04   | `04_representation_analysis_eris.py`        | Structural checks and twelve supplementary PNG figures    |
| 05   | `05_homology_reduction_and_split.py`        | Homology-reduced dataset and shared benchmark assignments |
| 06   | `06_train_homology_aware_classifier_ml.py`  | Validation-selected ML models and locked test results     |
| 07   | `07_train_homology_aware_classifier_gdl.py` | Validation-selected GDL models and locked test results    |
| 08   | `08_comparison_classifiers.py`              | Audited paired comparison of saved ML/GDL results         |

The prepared inputs are included in the proposed Zenodo archive (see [Data availability](#directory-layout-and-data-availability)). To reproduce the KPNF-based analysis with those files, begin with step 03 ([Representation generation](#representation-generation-and-characterization-with-kaleidoprot-nf)). Steps 04 and 05 do not regenerate representations. Step 04 is a complementary diagnostic analysis, not a prerequisite for training. Step 05 can be run independently once the curated sequence dataset is available. Both training scripts must use the same resulting assignments. Step 08 requires completed outputs from steps 06 and 07. No computation is required to inspect completed results.

## Data preparation

### 01 — Prepare the PTPAMP sequence dataset

The source is [PTPAMP](http://14.139.61.8/PTPAMP/download.php) ([associated publication](https://link.springer.com/article/10.1007/s00726-022-03190-0), 2022). The preparation script uses the positive and negative FASTA files under `data/raw_dataset/PTPAMP/` and the source description spreadsheet. It parses sequences, handles duplicate sequences and label conflicts, and records dataset metadata.

```bash
python notebooks_and_scripts/01_prepare_sequences.py
```

Use `--output-dir` for a separate reproduction without replacing the prepared inputs.

The definitive KPNF input is `data/processed_data/antibacterial_sequences/sequences.csv` with columns `id`, `sequence` and `label`. Identifiers use the stable convention `seq_` followed by the first 16 hexadecimal characters of the SHA-256 digest of the canonical sequence. They must agree with the structural manifest and the downstream homology pipeline. The reference contains 891 unique canonical sequences with binary labels (297 positive, 594 negative), ranging from 5 to 255 residues.

### 02 — Predict peptide structures with ESMFold

The structure prediction script generates PDBs, checks structure validity and records the prediction status and confidence summary. `structure_summary.csv` retains sequence identifiers, labels and ESMFold confidence for the downstream analysis.

From the **case directory**, the preparation interface provides:

```bash
python notebooks_and_scripts/02_generate_structures_esmfold.py --help
python notebooks_and_scripts/02_generate_structures_esmfold.py --dry-run
```

The normal prediction command is `python notebooks_and_scripts/02_generate_structures_esmfold.py`. The script also supports `--metadata-only` for metadata regeneration without re-predicting structures.

For the integrated workflow, `data/processed_data/antibacterial_structures/manifest.csv` maps each `id` to its PDB file through the `path` column (relative to the manifest directory, e.g. `structures/seq_0013746d5263043d.pdb`). The sequence and manifest identifiers must be unique and agree exactly.

The following read-only check validates the input contract from the case directory:

```bash
python - <<'PY'
from pathlib import Path
import pandas as pd
import hashlib

seq = pd.read_csv('data/processed_data/antibacterial_sequences/sequences.csv')
manifest = Path('data/processed_data/antibacterial_structures/manifest.csv')
st = pd.read_csv(manifest)
assert {'id', 'sequence', 'label'} <= set(seq.columns)
assert {'id', 'path'} <= set(st.columns)
assert len(seq) == len(st) == 891
assert seq.id.is_unique and seq.sequence.is_unique and st.id.is_unique
assert set(seq.id) == set(st.id)
assert seq.label.isin([0, 1]).all()
assert seq.sequence.str.fullmatch('[ACDEFGHIKLMNPQRSTVWY]+').all()
expected = seq.sequence.map(lambda s: 'seq_' + hashlib.sha256(s.encode('ascii')).hexdigest()[:16])
assert seq.id.eq(expected).all()
assert all((manifest.parent / p).is_file() for p in st.path)
print('Inputs consistent:', len(seq), 'peptides and PDBs')
print(seq.label.value_counts().sort_index())
PY
```

## Representation generation and characterization with KaleidoProt-NF

### Configuration

`config/ptpamp_gpu.yaml` is the case-specific parameter file and the authoritative definition of the 15 representations and requested analyses. Resources come from the pipeline defaults; on smaller hardware, cap them with `process.resourceLimits` as described in the [main README](../../README.md#run).

| Representation group | Configuration and outputs                                                                                                                                   |
| -------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Roxy                 | `roxy_ptpamp.parquet`; AAC, AAindex, autocorrelation, charge, classic CTD, entropy/complexity, functional residue content, normalized groups and pseudo-AAC |
| Sylphy               | Four PLM embedding matrices (`.parquet`); settings below                                                                                                    |
| Eris                 | Ten native structural representation families; four also produce per-structure feature tables                                                               |
| Ruddy                | EDA and PCA statistics for nine feature tables; PCA figures for Roxy and four Eris feature tables, and UMAP figures for all four Sylphy embeddings          |

The reference uses `label_column: label` and `label_type: categorical`. All main plots are colored by the binary response. UMAP is the common visualization method for all four PLM embeddings; PCA statistics are still generated internally for these matrices. No t-SNE projections are requested in this case.

#### Sylphy embeddings

All four models use the last layer, mean layer aggregation, mean pooling and `max_length: 257` in the reference configuration.

| Representation | Model                         | Dimensions | Device | Precision | Batch size |
| -------------- | ----------------------------- | ---------: | ------ | --------- | ---------: |
| `esm2_8m`      | `facebook/esm2_t6_8M_UR50D`   |        320 | CUDA   | FP16      |         16 |
| `esmc_300m`    | `esmc_300m`                   |        960 | CUDA   | FP16      |          4 |
| `prot_bert`    | `Rostlab/prot_bert`           |       1024 | CUDA   | FP16      |          8 |
| `prot_t5`      | `Rostlab/prot_t5_xl_uniref50` |       1024 | CPU    | FP32      |          2 |

#### Eris representations

| Representation             | Main structural parameters | Feature table in this case |
| -------------------------- | -------------------------- | -------------------------- |
| `atom_knn_graph`           | `k=8`                      | Yes, graph attributes      |
| `residue_knn_graph`        | `k=8`                      | Yes, graph attributes      |
| `residue_contact_graph`    | `cutoff=8.0`               | Yes, graph attributes      |
| `residue_point_cloud`      | Default encoding           | Yes, mean/std pooling      |
| `atom_point_cloud`         | Default encoding           | No                         |
| `residue_distogram`        | Default encoding           | No                         |
| `residue_distogram_bins`   | Default encoding           | No                         |
| `residue_contact_map`      | `cutoff=8.0`               | No                         |
| `residue_contact_map_bins` | Default encoding           | No                         |
| `residue_voxel_grid`       | Default encoding           | No                         |

Native structural artifacts are used by step 07 regardless of whether a feature table is available. The YAML contains the full options, including feature-source and pooling settings. In this demonstrative case, representation comparison, feature selection and feature composition within KPNF are not configured; the predictive comparison in step 08 is a separate downstream analysis.

### Execute the pipeline

Run from the **KaleidoProt-NF repository root**, with the environment activated and release `v0.3.0` checked out, together with the case files. Run the following command in a clean case or an isolated repository copy, so downstream scripts can use the standard paths:

```bash
conda activate kaleidoprot_nf_gpu
CASE=examples/paper_demonstration
nextflow -log "$CASE/nextflow_gpu.log" run . \
    -params-file "$CASE/config/ptpamp_gpu.yaml" \
    -work-dir work_ptpamp_gpu \
    -with-trace "$CASE/trace_gpu.tsv"
```

Use a clean case and unused work, log and trace paths for each independent reproduction. If `--outdir` is changed, coordinate the input and output paths of the downstream scripts; the comparison helper expects the standard case layout.

The reference run on 11 December 2026 used release `v0.3.0` (run name `silly_euclid`), without `-resume`, and completed all 63 Nextflow tasks successfully in 9 min 2 s (0.6 CPU hours), finishing at 21:55:06 local time (Chile). The integrated report was generated directly by Nextflow in the same execution as the representations and characterization.

Do not overwrite the reference results used by the benchmark. `-resume` can reuse valid cached tasks when the relevant cache and work paths are retained; it is not required for a fresh execution.

### Reference outputs

- `representations/`: nine feature tables (five sequence-based Parquet files and four structural CSV files), ten native Eris artifact collections, and associated provenance JSON files.
- `eda/eda_<name>/`: column summaries, missingness, numerical/categorical statistics and profiling provenance.
- `projections/pca_<name>/`: nine PCA analyses with `pca_scores.csv`, `pca_loadings.csv`, `pca_variance.csv` and provenance.
- `projections/umap_<name>/`: four PLM UMAP projections with `projection_coordinates.csv` and provenance.
- `figures/`: five PCA and four UMAP KPNF plots and their provenance, plus twelve supplementary `analysis_*.png` files from step 04.
- `report/report.html`: self-contained HTML summary with a run overview diagram, representation and analysis tables, embedded figures and a light/dark theme selector. This report covers step 03, not the downstream analysis and benchmark.
- `report/report.md` and `report/summary.json`: Markdown and machine-readable summaries, distinguishing representations without a feature table from failed steps.
- `pipeline_info/execution_report.html`, `../trace_gpu.tsv` and `../nextflow_gpu.log` (paths relative to `results_gpu/`): Nextflow execution information.

The native Eris layout is:

```text
results_gpu/representations/<representation>_artifacts/
├── index.csv
├── batch_results.csv
├── index.csv.provenance.json
└── <sequence_id>/
    └── <representation>/
        ├── data.npz
        └── meta.json
```

The index records representation metadata; each `data.npz` contains the native numerical arrays, with a companion `meta.json`. Do not substitute the pooled CSV files for these native inputs in GDL.

**Check both the execution trace and the KPNF summary.** The reference run generated 15 representation families: nine feature tables and six additional artifact-only representations. All ten Eris representation families have native structural artifacts. Representations without a per-structure vector are not included in the tabular EDA or PCA in this configuration, but their native artifacts remain available for GDL.

With Eris 0.3.2, `atom_point_cloud` is correctly listed under **Representations without a feature table**, together with the two distograms, two contact maps and voxel grid. In the HTML overview, these six representations are marked `artifacts only`; the nine tabular representations continue through EDA, PCA and figure generation. The integrated report distinguishes all 15 requested representation families: nine analyzed feature tables and six artifact-only representations. The execution completed all 63 tasks successfully.

### 04 — Complementary Eris representation analysis

The script `04_representation_analysis_eris.py` reads existing PDB structures and native Eris NPZ artifacts from step 03. It does not regenerate representations or modify the inputs. It compares point-cloud and graph coordinates, reconstructs example distance and contact matrices from PDB coordinates, and visualizes structural graphs and voxel grids. All visualizations are static Matplotlib figures.

```bash
python notebooks_and_scripts/04_representation_analysis_eris.py
```

The default figure directory is `results_gpu/figures/`. To change the output location or resolution:

```bash
python notebooks_and_scripts/04_representation_analysis_eris.py \
  --figures-dir /path/to/figures --dpi 600
```

The script defaults to 600 DPI and four deterministically selected sequence IDs. Use `--sequence-ids` with four IDs to select alternative examples, or `--help` to inspect the input-path and contact-cutoff options. Numerical summaries are printed to the terminal; no additional CSV files are written to the figure directory.

| PNG filename (prefix `analysis_`)        | Analysis                                    |
| ---------------------------------------- | ------------------------------------------- |
| `atom_pointcloud_vs_graph.png`           | Atomic point cloud and KNN graph            |
| `residue_pointcloud_vs_graph.png`        | Residue point cloud and KNN graph           |
| `pdb_trace_vs_residue_contact_graph.png` | PDB C-alpha trace and residue contact graph |
| `pdb_atoms_vs_atom_knn_graph.png`        | PDB atoms and atomic KNN graph              |
| `pdb_atoms_vs_residue_contact_graph.png` | PDB atoms and residue contact graph         |
| `pdb_vs_residue_distogram.png`           | PDB-derived and stored distances            |
| `pdb_vs_residue_distogram_bins.png`      | Discretized distances                       |
| `pdb_vs_residue_contact_map.png`         | Binary residue contact map                  |
| `pdb_vs_residue_contact_map_bins.png`    | Discretized residue contact map             |
| `pdb_trace_vs_residue_voxel_grid.png`    | PDB trace and occupied voxels               |
| `pdb_atoms_vs_residue_voxel_grid.png`    | PDB atoms and occupied voxels               |
| `pdb_graph_pointcloud_voxels.png`        | Combined structural representation overlay  |

The reference analysis found all 891 structures in each of the ten artifact collections (8,910 NPZ files). Both point-cloud/KNN-graph comparisons agreed for all 891 peptides, with a maximum coordinate difference of zero. For the selected 58-residue example, the reconstructed distogram agreed within numerical tolerance (maximum absolute difference approximately `4.14e-6` Å). The discretized distogram and both contact-map representations agreed entry by entry. These example matrix checks do not constitute dataset-wide validation of distances and contacts. The script generated all twelve supplementary PNGs. The final file count confirmed 21 PNG figures in `results_gpu/figures/`.

## Homology reduction and fixed partitions

Run step 05:

```bash
python notebooks_and_scripts/05_homology_reduction_and_split.py
```

The script uses `commons_functions/homology_pipeline.py` to cluster the source sequences with MMseqs2, select one representative per cluster and define a single benchmark shared by ML and GDL. The default run prints a compact terminal summary and saves the detailed MMseqs2 output in `results_gpu/homology/mmseqs.log`. Use `--verbose` for direct MMseqs2 output, `--threads` to configure resources, or `--data-path` and `--output-dir` to change paths.

| Setting                          | Value                    |
| -------------------------------- | ------------------------ |
| Minimum sequence identity        | 0.70                     |
| Minimum coverage                 | 0.80                     |
| Cluster mode                     | 1 (connected components) |
| Coverage mode / alignment mode   | 0 / 3                    |
| E-value / sensitivity            | 1 / 7.5                  |
| Threads                          | 4                        |
| Seed / split candidates          | 42 / 400                 |
| Target train / validation / test | 70% / 10% / 20%          |

Actual proportions may differ from targets. The reference run retained 618 representatives (145 positive, 473 negative) from 891 peptides, with ten mixed-label clusters and no detected cluster overlap between partitions.

| Partition  | Negative | Positive | Total |
| ---------- | -------: | -------: | ----: |
| Train      |      327 |      105 |   432 |
| Validation |       49 |       13 |    62 |
| Test       |       97 |       27 |   124 |
| Total      |      473 |      145 |   618 |

Cluster membership must not cross partitions. This procedure controls overlap between detected clusters; it does not establish the absence of all possible homologous relationships.

```text
results_gpu/homology/
├── all_sequences.fasta
├── homology_metadata.json
├── mmseqs.log
├── reduced_dataset_70.csv
├── split_summary.csv
├── mmseqs_clusters/                   # Cluster assignments, FASTA/TSV and command record
└── splits/
    ├── all_assignments.csv
    ├── benchmark_assignments.csv      # Authoritative shared benchmark
    ├── train.csv
    ├── validation.csv
    └── test.csv
```

Do not edit or regenerate `benchmark_assignments.csv` between the two training stages. Align representations and labels using stable sequence identifiers, never row positions. Check source and assignment hashes against `homology_metadata.json`. The reference input dataset SHA-256 and the shared assignment-file SHA-256 are:

```text
sequences.csv
980ab1cc922fad8677e45c80b7a5a60681c86071ec2d40d005db88a4d45ab32b

benchmark_assignments.csv
d75973fa1a6d328efee0f8646dd86d96494e8fc3b6ac2baf96281d3122e410f5
```

Retain the final MMseqs2 cluster files, command record, log, metadata and split files. MMseqs2 temporary work files under `mmseqs_clusters/tmp_*` are not required for the downstream benchmark or the distributed results.

## Sequence-based ML benchmark

Run step 06 after the KPNF run and step 05:

```bash
python notebooks_and_scripts/06_train_homology_aware_classifier_ml.py
```

The five sequence-based input tables are `roxy_ptpamp.parquet`, `esm2_8m.parquet`, `esmc_300m.parquet`, `prot_bert.parquet` and `prot_t5.parquet`, all under `results_gpu/representations/`.

Four algorithms (Logistic Regression, Random Forest, SVM-RBF and KNN) are evaluated for each representation: 20 candidates. The helper `ml_training_pipeline.py` aligns features by identifier, fits preprocessing and classifiers using train, evaluates validation, and selects one model per representation by validation MCC, Macro-F1 and AUROC (algorithm-name tie-break). Only the selected pipelines are evaluated on the fixed test set. The global ML winner is also defined by validation.

The reference uses seed 42 and a fixed positive-class threshold of 0.50. The ML preflight uses 335 Roxy predictors, whereas the original Roxy table contains 336 non-ID columns. The helper excludes metadata fields (including `length`) and converts infinite values to missing values before fitting median imputation on training data only. The matrix audit confirms that `length` is present in the original table and that the raw matrix contains 5,575 NaN values and no infinities. The original descriptor matrix is retained without imputation or modification. Training metadata record the actual selected feature columns and preprocessing. Exploratory Ruddy analyses are not the training preprocessing or supervised feature-selection stage.

```text
results_gpu/training/ml/
├── validation_metrics.csv
├── selected_models.csv
├── test_metrics_selected.csv
├── benchmark_metrics.csv
├── training_metadata.json
├── models/                           # Trained classifiers
├── metrics/                          # Candidate-level metrics
└── predictions/                      # Sequence-level predictions
```

The script accepts `--data-path`, `--homology-dir`, `--representations-dir` and `--output-dir`. Use a fresh output directory for an independent experiment; do not bypass the safeguards against overwriting evaluated experiments.

## Structure-based GDL benchmark

Run step 07 after the KPNF run and step 05:

```bash
python notebooks_and_scripts/07_train_homology_aware_classifier_gdl.py
```

The script uses all ten native Eris representation families, including non-tabular outputs. The default `--representations-dir` is `results_gpu/representations/`, and `--device cuda` is the reference training configuration. The script accepts `--source-path`, `--homology-dir` and `--output-dir`; CPU execution is available through `--device cpu`.

| Family                      | Architectures                | Candidate runs |
| --------------------------- | ---------------------------- | -------------: |
| Three graph representations | GCN, GIN, GINE, GAT for each |             12 |
| Two point clouds            | PointNet                     |              2 |
| Four 2D matrices            | CNN2D                        |              4 |
| One voxel grid              | CNN3D                        |              1 |
| **Total**                   | **Ten representations**      |         **19** |

The pipeline validates the structural inputs and shared partitions, trains each candidate using train and selects checkpoints by validation with early stopping. One architecture per representation and one global GDL winner are selected using validation only. The ten selected checkpoints are then evaluated on test.

| Training setting                 | Reference value |
| -------------------------------- | --------------- |
| Seed / classification threshold  | 42 / 0.50       |
| Maximum epochs / patience        | 150 / 25        |
| Learning rate / weight decay     | 0.001 / 0.0001  |
| Hidden size                      | 64              |
| Graph / dense / voxel batch size | 32 / 16 / 2     |
| Maximum points / matrix size     | 2048 / 128      |

```text
results_gpu/training/gdl/
├── validation_metrics.csv
├── selected_models.csv
├── test_metrics_selected.csv
├── benchmark_metrics.csv
├── training_metadata.json
├── models/                           # PyTorch checkpoints
├── metrics/                          # Candidate-level metrics
├── predictions/                      # Sequence-level predictions
└── history/                          # Training and validation curves
```

The local helper `gdl_training_pipeline.py` loads the KPNF artifact layout shown in the representation generation section. Use a new, empty output directory for an independent training experiment. A zero-valued class-sensitive metric is not necessarily an execution error; inspect predictions and confusion matrices.

## ML versus GDL comparison

Run step 08 only after steps 06 and 07 have completed. It uses `commons_functions/comparison_pipeline.py` and reads saved training results only. It does not retrain models, tune hyperparameters or change the selected checkpoints.

```bash
python notebooks_and_scripts/08_comparison_classifiers.py
```

The default output directory is `results_gpu/comparison_ml_vs_gdl/`. Use `--verbose` for detailed tables, `--output-dir` for a new output location, or `--project-root` for an alternative case root with the expected input layout.

The helper expects `results_gpu/training/ml/`, `results_gpu/training/gdl/`, the shared homology files and the curated `sequences.csv` under the case root. It audits source and assignment hashes, labels, model-selection state and per-peptide predictions before comparison.

The primary comparison is between the two global validation-selected winners. All 15 selected pipelines are reported descriptively on the same test set. The analysis includes paired label-stratified bootstrap intervals (1,000 replicates, seed 42), error overlap, calibration, structure confidence and exploratory subgroup summaries.

| Output                                 | Contents                                                                   |
| -------------------------------------- | -------------------------------------------------------------------------- |
| `audit.csv`                            | Candidate and selected model counts, locked-test state and assignment hash |
| `all_selected_models_test.csv`         | Test metrics for all 15 selected pipelines                                 |
| `selected_models_full.csv`             | Selected model summary across benchmark stages                             |
| `global_winners.csv`                   | Global validation-selected ML and GDL winners and metrics                  |
| `global_winner_bootstrap_ci.csv`       | Paired bootstrap uncertainty estimates                                     |
| `global_winner_predictions_paired.csv` | Predictions aligned by held-out peptide                                    |
| `paired_error_overlap.csv`             | Agreement and overlap of prediction errors                                 |
| `structure_quality.csv`                | ESMFold confidence diagnostics                                             |
| `subgroup_descriptive.csv`             | Exploratory subgroup results                                               |
| `comparison_manifest.json`             | Analysis configuration and reproducibility record                          |

The comparison protocol exports nine PNG figures when the required structural confidence data are available in `results_gpu/comparison_ml_vs_gdl/`: validation versus test MCC, selected-model test heatmap, global-winner confusion matrices, ROC/PR curves, probability agreement, structure quality, paired bootstrap deltas, calibration and error overlap. The reference comparison produced all nine CSV reports, nine PNG figures and the comparison manifest.

## Reference results

The following results correspond to the reference execution with KaleidoProt-NF `v0.3.0` on 11 December 2026. Numerical dimensions below were confirmed directly by the matrix audit; the original feature tables and native structural arrays are retained without replacing them with projection coordinates.

### Representation and characterization summary

| Representation          | Rows | Non-ID columns | Main figure |
| ----------------------- | ---: | -------------: | ----------- |
| `roxy_ptpamp`           |  891 |            336 | PCA         |
| `esm2_8m`               |  891 |            320 | UMAP        |
| `esmc_300m`             |  891 |            960 | UMAP        |
| `prot_bert`             |  891 |           1024 | UMAP        |
| `prot_t5`               |  891 |           1024 | UMAP        |
| `atom_knn_graph`        |  891 |             13 | PCA         |
| `residue_knn_graph`     |  891 |             13 | PCA         |
| `residue_contact_graph` |  891 |             13 | PCA         |
| `residue_point_cloud`   |  891 |             74 | PCA         |

There are 15 representation families, nine tabular matrices, nine EDA analyses, nine internal PCA analyses, four UMAP projections and ten native Eris collections (891 artifacts each). The five PCA figures, four UMAP figures, twelve complementary Eris figures and nine predictive-comparison figures account for 30 distinct PNG outputs, excluding copies in the HTML report folder. The projections are exploratory; visual class separation does not constitute predictive evaluation.

### Validation-selected ML models: fixed test set

| Representation | Algorithm     | Validation MCC | Test accuracy | Test Macro-F1 | Test MCC | Test AUROC |
| -------------- | ------------- | -------------: | ------------: | ------------: | -------: | ---------: |
| Roxy           | Random Forest |         0.8053 |        0.8629 |        0.7838 |   0.5734 |     0.9154 |
| ESM2-8M        | SVM-RBF       |         0.7979 |        0.8306 |        0.7480 |   0.4963 |     0.8935 |
| ProtT5         | SVM-RBF       |         0.7979 |        0.8790 |        0.8093 |   0.6245 |     0.9065 |
| ProtBERT       | SVM-RBF       |         0.7505 |        0.8548 |        0.7513 |   0.5283 |     0.8832 |
| ESM-C 300M     | SVM-RBF       |         0.6359 |        0.8629 |        0.7769 |   0.5656 |     0.8580 |

### Validation-selected GDL models: fixed test set

| Representation           | Algorithm | Validation MCC | Test accuracy | Test Macro-F1 | Test MCC | Test AUROC |
| ------------------------ | --------- | -------------: | ------------: | ------------: | -------: | ---------: |
| Residue contact graph    | GAT       |         0.8734 |        0.8145 |        0.7240 |   0.4483 |     0.7342 |
| Atom KNN graph           | GINE      |         0.8000 |        0.8226 |        0.7158 |   0.4391 |     0.8114 |
| Residue KNN graph        | GAT       |         0.7642 |        0.7903 |        0.6922 |   0.3845 |     0.7827 |
| Residue contact map bins | CNN2D     |         0.7505 |        0.7258 |        0.6344 |   0.2769 |     0.7533 |
| Residue distogram bins   | CNN2D     |         0.7080 |        0.6855 |        0.6012 |   0.2211 |     0.7621 |
| Atom point cloud         | PointNet  |         0.6695 |        0.7661 |        0.6421 |   0.2856 |     0.7171 |
| Residue contact map      | CNN2D     |         0.6307 |        0.7419 |        0.6815 |   0.3957 |     0.8049 |
| Residue distogram        | CNN2D     |         0.5668 |        0.6129 |        0.5853 |   0.3070 |     0.7797 |
| Residue point cloud      | PointNet  |         0.4492 |        0.7661 |        0.6775 |   0.3587 |     0.6945 |
| Residue voxel grid       | CNN3D     |         0.0000 |        0.7823 |        0.4389 |   0.0000 |     0.5514 |

### Primary paired comparison

The global winners were fixed using validation: Roxy + Random Forest (ML) and residue contact graph + GAT (GDL). Both were evaluated on the same 124 test peptides (27 positive).

| Metric |     ML |    GDL | ML − GDL | Paired 95% bootstrap CI |
| ------ | -----: | -----: | -------: | ----------------------- |
| MCC    | 0.5734 | 0.4483 |   +0.125 | [-0.081, +0.339]        |
| AUROC  | 0.9154 | 0.7342 |   +0.181 | [+0.086, +0.290]        |

ML alone correctly classified 12 peptides, GDL alone correctly classified six, and both misclassified 11. The MCC interval includes zero; the AUROC interval favors ML in this fixed benchmark. ProtT5 + SVM-RBF has the highest observed test MCC (0.6245), but this descriptive observation does not replace the validation-selected winner. Results compare complete pipelines, not isolated effects of sequence versus structural information. Limitations include one fixed split and seed, a small held-out positive class, predicted structures, and inspection of multiple selected pipelines.
