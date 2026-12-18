<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo-dark.svg">
    <img alt="kaleidoprot-nf" src="docs/logo-light.svg" width="400">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/kren-ai-lab/kaleidoprot-nf/releases"><img alt="Release" src="https://img.shields.io/github/v/release/kren-ai-lab/kaleidoprot-nf?style=flat-square"></a>
  <a href="https://www.nextflow.io/"><img alt="Nextflow" src="https://img.shields.io/badge/nextflow-%E2%89%A526.10.0-23aa62?style=flat-square"></a>
  <a href="https://github.com/kren-ai-lab/kaleidoprot-nf/actions/workflows/pipeline.yml"><img alt="Pipeline" src="https://img.shields.io/github/actions/workflow/status/kren-ai-lab/kaleidoprot-nf/pipeline.yml?label=pipeline&style=flat-square"></a>
  <a href="https://github.com/kren-ai-lab/kaleidoprot-nf/actions/workflows/kpnf-tests.yml"><img alt="kpnf tests" src="https://img.shields.io/github/actions/workflow/status/kren-ai-lab/kaleidoprot-nf/kpnf-tests.yml?label=kpnf%20tests&style=flat-square"></a>
  <img alt="License" src="https://img.shields.io/github/license/kren-ai-lab/kaleidoprot-nf?style=flat-square">
  <a href="https://doi.org/10.5281/zenodo.25248296"><img alt="DOI" src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25248296-blue?style=flat-square"></a>
</p>

kaleidoprot-nf is a Nextflow pipeline for numerical protein representations. From a set of sequences (and optionally structures), it builds several feature tables, from simple encodings to language-model embeddings and structure graphs, then tells you how they behave and how they relate: which features are redundant, how similar two representation spaces are, and what you get by combining them. Everything ends up in a single interactive report.

## Tools

Each step runs one of these tools:

- [Sylphy](https://github.com/kren-ai-lab/sylphy): sequence encodings (e.g. amino acid frequencies) and protein language model embeddings (e.g. ESM-2).
- [Roxy](https://github.com/kren-ai-lab/roxy): physicochemical and compositional sequence descriptors.
- [Eris](https://github.com/kren-ai-lab/eris): structure-based representations, such as residue contact graphs, from protein structure files.
- [Ruddy](https://github.com/kren-ai-lab/ruddy): analysis of the resulting tables: exploratory analysis, projections, feature selection, dimensionality reduction and pairwise comparison of representations.

## How it works

![kaleidoprot-nf data flow: inputs are validated, each representation is generated in parallel, then characterized, composed and summarized in the report](docs/pipeline.svg)

- **VALIDATE** checks all tool configs before generating representations.
- **REPRESENT** generates features in parallel or imports existing feature tables.
- **CHARACTERIZE** runs exploratory analysis, projections and pairwise comparisons (CCA, CKA, Procrustes, Mantel and distance similarity) with Ruddy.
- **COMPOSE** combines raw, PCA-reduced or selected feature blocks, then projects the result.
- **REPORT** summarizes redundancy, feature selection, compositions and similarity, with interactive projections.

Rows align by `id`; compositions reject missing values and prefix columns with the block name (e.g. `esm2_t6__p_0`). Outputs include `provenance/1` sidecars.

## Run

Requires Nextflow ≥26.10.0 and Docker or Apptainer. The test set runs from the repository root; for your own data, Nextflow can fetch the pipeline from GitHub without cloning it (add `-r <tag>` to pin a release):

```bash
# small public test set: 16 PDB entries, 4 families
python examples/test/fetch_test_data.py examples/test/data
nextflow run . -profile docker,test -params-file examples/test/params.yaml

# own data
nextflow run kren-ai-lab/kaleidoprot-nf -profile docker -params-file my_params.yaml \
    --input sequences.csv --structures manifest.csv --label_column family --outdir results
```

Use `-profile apptainer` for Apptainer, or combine profiles as needed (e.g. `-profile docker,gpu` or `-profile apptainer,slurm`). For GPU embeddings, also set `device: cuda` in the Sylphy config.

Default requests go up to 32 GB of memory (embeddings). On a smaller machine, cap them with a config passed with `-c`; Nextflow lowers each request to the limit:

```groovy
process.resourceLimits = [cpus: 8, memory: 16.GB]
```

Tool images come from `ghcr.io/kren-ai-lab`, with versions pinned in `modules/`; kpnf uses the pipeline release tag (`main` for development versions).

## Inputs

| Parameter | Description |
| --- | --- |
| `input` | CSV/TSV/Parquet with `id` and `sequence` columns; override the latter with `seq_column`. Extra columns may hold labels. |
| `structures` | Required for Eris: CSV manifest `id,path[,chain,model]`. Relative paths resolve against the manifest. |
| `label_column` | Input column used to colour figures. |
| `label_type` | `categorical`, `continuous` or `auto` (default: decimals continuous, integer codes categorical). |
| `alignment` | `strict` (default: matching ids) or `partial` (intersection; dropped ids reported). |
| `projection` | `pca` (default), `tsne` or `umap`; overridable per representation/composition. Comparisons and reduced blocks always use PCA. |
| `comparisons` | Pairs of representation names: `[[x, y]]`. Unset compares all pairs; `[]` disables comparisons. |
| `comparison_components` | PCA components for comparisons (default 5, standardized by default). CCA needs many more samples than components. |
| `eda_max_columns` | EDA column limit (default 5000); raise it for wider representations. |
| `selection` | Filtering defaults: `max_missing: 0`, `near_constant: 0.99`, `abs_rho: 0.90`, `method: spearman`, `max_features: null`. |

Define the workflow in your parameter YAML:

- **`representations`**: entries with `name`, `tool` (`sylphy-encode`, `sylphy-embed`, `roxy` or `eris`) and `config` (inline options or a config file path). For precomputed features, use `tool: external` and `path`: a CSV/TSV/Parquet with numeric features and an id column (`id_column`, default `id`).
- **`compositions`**: entries with `name` and `blocks`. Each block names a `representation`, optionally with `reduce: N` for PCA or `select: true` for feature filtering. Set `scaling` to `none`, `standard` or `block` (default: standardize, then equalize total variance per block), and `n_components` for the final PCA.

See the [complete example](examples/test/params.yaml) and [parameter schema](nextflow_schema.json), or run `nextflow run . --help`.

## Outputs

Open `results/report/report.html` for the self-contained interactive report. Markdown and JSON summaries are also available; PNG figures can be used in slides and papers.

```text
results/
  representations/   Feature tables and Eris artifacts
  eda/               Exploratory analysis per representation
  projections/       PCA scores and optional t-SNE/UMAP projections
  comparisons/       Pairwise similarity results
  selection/         Features kept/dropped and reasons
  compositions/      Combined matrices and block metadata
  figures/           PNG projections
  report/            report.html, report.md, summary.json
  pipeline_info/     Nextflow execution report
```

The test profile writes to `results_test/`; use `--outdir` to choose another directory.

## Layout

```text
main.nf                   Parameters, checks and published outputs
workflows/kaleidoprot.nf   Pipeline orchestration
utils.nf                  Parameter and input helpers
modules/                  Processes grouped by tool
subworkflows/             Validate, represent, characterize, compose
python/                   kpnf helper package
conf/                     Resources and test profile
examples/test/            Example parameters and test data fetcher
```

## Citation

If you use kaleidoprot-nf in your research, please cite:

> Álvarez Saravia, D.; García-Vinuesa, J.; Fernández, D.; Soto-García, N.; Rojas, J.; Soto-García, M.; Davari, M. D.; Cadet, F.; Medina-Ortiz, D.
> *KaleidoProt: A Modular Framework for Generating, Characterizing, Comparing, and Composing Numerical Protein Representations*.
> Version 0.3.2, 2026. Zenodo.
> https://doi.org/10.5281/zenodo.25248296

```bibtex
@software{kaleidoprot2026,
  author    = {Álvarez Saravia, Diego and García-Vinuesa, Julián and Fernández, Diego and Soto-García, Nicole and Rojas, Jorge and Soto-García, Michelle and Davari, Mehdi D. and Cadet, Frederic and Medina-Ortiz, David},
  title     = {{KaleidoProt}: A Modular Framework for Generating, Characterizing, Comparing, and Composing Numerical Protein Representations},
  year      = {2026},
  version   = {0.3.2},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25248296},
  url       = {https://doi.org/10.5281/zenodo.25248296}
}
```

The DOI above always points to the latest version. To cite a specific release, use its version DOI from the [Zenodo record](https://doi.org/10.5281/zenodo.25248296).
Machine-readable metadata lives in [CITATION.cff](https://github.com/kren-ai-lab/kaleidoprot-nf/blob/main/CITATION.cff).
