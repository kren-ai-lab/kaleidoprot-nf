# kaleidoprot-nf

Nextflow pipeline that connects [Sylphy](https://github.com/kren-ai-lab/sylphy), [Roxy](https://github.com/kren-ai-lab/roxy), [Eris](https://github.com/kren-ai-lab/eris) and [Ruddy](https://github.com/kren-ai-lab/ruddy): it generates protein representations, characterizes them, compares representation spaces and composes them into joint feature matrices.

## How it works

![kaleidoprot-nf pipeline: params.yaml, VALIDATE, REPRESENT, CHARACTERIZE, COMPOSE, report](docs/pipeline.svg)

- **VALIDATE** checks every representation's `--config` with `<tool> validate-config`. No representation starts until every config passed, so a typo fails in seconds instead of after the embeddings.
- **REPRESENT** fans out over `representations`. Each entry names a tool and its config: the tool's options inline, or the path to its `--config` file. A representation computed elsewhere comes in with `tool: external` and the `path` to a CSV, TSV or Parquet table with an id column and numeric features; `kpnf import` checks it and writes it with provenance.
- **CHARACTERIZE** runs `ruddy inspect univariate` (EDA) and `ruddy project pca` (standardized, `comparison_components` components) on every representation, plots PC1 and PC2 (or a 2D t-SNE or UMAP with `projection`) coloured by `label_column`, and runs `ruddy analyze representation` (CCA, CKA, Procrustes, Mantel, distance similarity) on the PCA scores of the requested pairs, so both spaces are scaled alike and have the same width.
- **COMPOSE** builds each composition from blocks that are used raw, reduced with a Ruddy PCA (`reduce: N`) or filtered from their Ruddy EDA (`select: true`).  `kpnf concat` aligns blocks by id, prefixes columns with the block name and scales them; the result goes through a final Ruddy PCA and a figure (on `projection`).
- **Report**: `report/report.html` (self-contained, open it in a browser), `report/report.md` and `report/summary.json` summarize everything above. The HTML adds an overview of the run and four charts: each representation's feature redundancy (largest |rho| of each feature), the features kept and dropped by selection, the make-up of each composition and the similarity (linear CKA) between representations. Its projection figures are drawn from the scores (id and label on hover); the PNGs in `figures/` are for slides and papers.

Across the pipeline, rows are aligned by `id`, never by position; nothing is zero-filled or imputed (a block with missing values stops the composition); column names carry the block prefix (`esm2_t6__p_0`); projections come only from Ruddy; every output has a `provenance/1` sidecar.

## Run

```bash
# small public test set: 16 PDB entries, 4 families
python examples/test/fetch_test_data.py examples/test/data
nextflow run . -profile docker,test -params-file examples/test/params.yaml

# own data
nextflow run . -profile docker -params-file my_params.yaml \
    --input sequences.csv --structures manifest.csv --label_column family --outdir results
```

Add `-profile gpu` (GPU tasks get `accelerator = 1`) or `slurm` as needed; set `device: cuda` in the Sylphy embed config.

### Containers (docker and apptainer profiles)

With `-profile docker` or `-profile apptainer`, each process runs the released image of its tool from `ghcr.io/kren-ai-lab` (versions pinned in `modules/`), so only the engine is needed.
`SYLPHY_EMBED` uses the `-full` Sylphy image (about 6 GB); the other images are 0.6 to 1 GB.
kpnf runs the image of the pipeline release, or `kpnf:main` on a dev version.

```bash
nextflow run kren-ai-lab/kaleidoprot-nf -profile docker,test -params-file examples/test/params.yaml
```

## Inputs

| Parameter               | Description                                                                                                                                                                                                                                                                                                                                                                                                                 |
| ----------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `input`                 | CSV/TSV/Parquet with an `id` column and a sequence column (`seq_column`, default `sequence`). Extra columns are allowed, e.g. labels.                                                                                                                                                                                                                                                                                       |
| `structures`            | Eris manifest `id,path[,chain,model]`. Relative paths resolve against the manifest. Required only for `tool: eris`. Ids must match `input` (or use `alignment: partial`).                                                                                                                                                                                                                                                   |
| `label_column`          | Column of `input` used to colour the figures.                                                                                                                                                                                                                                                                                                                                                                               |
| `label_type`            | `categorical` (one colour per value), `continuous` (viridis scale) or `auto` (default: continuous when the column holds decimals; integer codes stay categorical).                                                                                                                                                                                                                                                          |
| `projection`            | Default method of the 2D figures: `pca` (default), `tsne` or `umap`; a representation or composition can set its own `projection`. Comparisons and `reduce: N` blocks always use PCA.                                                                                                                                                                                                                                       |
| `representations`       | List of `{name, tool, config[, features_source, projection]}`; `tool` is `sylphy-encode`, `sylphy-embed`, `roxy` or `eris`. With `tool: external`, `{name, tool, path[, id_column, projection]}` instead: a table with an id column (`id_column`, default `id`) and numeric features, whose ids must match `input` under `alignment: strict`. `config` holds the tool's options inline, or the path to its `--config` file. |
| `comparisons`           | List of `[x, y]` pairs; unset compares every pair, `[]` none.                                                                                                                                                                                                                                                                                                                                                               |
| `comparison_components` | PCA components per representation (default 5); pairs are compared on these scores. CCA needs many more samples than components to be informative.                                                                                                                                                                                                                                                                           |
| `eda_max_columns`       | Maximum columns of a representation for the EDA's pairwise completeness (default 5000); a wider representation fails its EDA, so raise it.                                                                                                                                                                                                                                                                                  |
| `compositions`          | List of `{name, blocks, scaling, n_components, projection}`; each block is `{representation, reduce: N}` or `{representation, select: true}` or just `{representation}`. `scaling`: `none`, `standard`, `block` (standardize, then equal total variance per block).                                                                                                                                                         |
| `alignment`             | `strict` (default; same ids everywhere or fail) or `partial` (intersection, dropped ids are reported).                                                                                                                                                                                                                                                                                                                      |
| `selection`             | `max_missing` (0), `near_constant` (0.99), `abs_rho` (0.90), `method` (spearman), `max_features` (none).                                                                                                                                                                                                                                                                                                                    |

See [examples/test/params.yaml](examples/test/params.yaml) for a complete example.

## Outputs

```
results/
  representations/   <rep>.parquet|csv + provenance (Eris artifacts in <rep>_artifacts/)
  eda/               eda_<rep>/ (ruddy inspect univariate)
  projections/       pca_<rep>/, pca_block__<comp>__<rep>/, pca_comp__<comp>/ (and <tsne|umap>_<rep>/, <tsne|umap>_comp__<comp>/)
  comparisons/       cmp_<x>__<y>/ (ruddy analyze representation)
  selection/         <comp>__<rep>.selection.csv (kept/dropped and reason per feature)
  compositions/      <comp>.parquet + <comp>.blocks.json
  figures/           <id>.png
  report/            report.html, report.md, summary.json, figures/
  pipeline_info/     Nextflow timeline, report and trace
```

## Layout

```
main.nf                    entry workflow
utils.nf                   parameter checks and comparison pairs
modules/<tool>.nf          one file per tool (sylphy, roxy, eris, ruddy, kpnf)
subworkflows/              validate, represent, characterize, compose
python/                    kpnf package (select, concat, plot, report, stage-manifest)
conf/                      resources and test profile
examples/test/             params (with inline tool configs), test data fetcher
```
