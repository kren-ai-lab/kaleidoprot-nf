# Changelog

## 0.3.3

- Citation metadata includes the affiliations of all authors.

## 0.3.2

- Worked examples under `examples/`: the paper demonstration and six use cases.
- The README introduces the pipeline and what each tool (Sylphy, Roxy, Eris, Ruddy) does, with an updated data-flow diagram.
- Citation metadata lists all authors.

## 0.3.1

- `CITATION.cff` with the citation metadata; releases are archived on Zenodo with a DOI.
- Analyses that could not be run are listed in a warning at the end of the run, not only in the report.

## 0.3.0

- `label_type: auto | categorical | continuous` colours the figures by a numeric `label_column` with a colour scale (viridis, colour bar in the PNG and the report). `auto`, the default, treats decimal columns as continuous; integer codes stay categorical.

## 0.2.0

- The HTML report draws the projection figures as SVG from the scores, coloured by `label_column` with the id and label of each point on hover. The PNGs are still published in `figures/` and stand in for figures above 5000 points.
- The HTML report adds four charts, each in its section: the feature redundancy of each representation (largest |rho| of each feature, against the selection's `abs_rho`), the features kept and dropped by reason in each selected block, the features each block brings to its composition, and a heatmap of linear CKA between representations.
- `tool: external` brings in a representation computed elsewhere: a CSV, TSV or Parquet table (`path`) with an id column (`id_column`, default `id`) and numeric features, checked and written with provenance by `kpnf import`, then analysed, composed and reported like the others.
- `projection: pca | tsne | umap` chooses the method of the 2D figures (PCA by default), globally or per representation or composition: t-SNE and UMAP run with Ruddy's `-full` image and are published under `projections/`; comparisons and `reduce: N` blocks stay on PCA.

## 0.1.2

- The HTML report counts every requested representation, including those without a feature table or that could not be generated, next to how many were analysed.
- The HTML report carries the Kren-AI Lab and PEACCEL logos, with variants for light and dark mode.

## 0.1.1

- The HTML report opens with an overview of the run: a metro-style diagram with a line per representation through its steps (failed steps and representations without a feature table marked) and the blocks of each composition.
- `report/report.html`: a self-contained HTML report (figures embedded) with a section index, totals, failed steps and representations without a feature table highlighted, and a light/dark selector. `report.md` and `summary.json` are still written.
- Eris 0.3.2: `atom_point_cloud` is listed under "Representations without a feature table" instead of "Failed steps", and the message no longer names a structure.

## 0.1.0

- A representation that Eris cannot tabulate is a warning, not a failed step: the report lists it under "Representations without a feature table", Nextflow logs a warning, and a run with only such representations still succeeds.
- Eris artifacts are published even when the representation has no feature table (distograms, contact maps, voxel grids, atom point clouds), so they can still be used for models.
- Eris 0.3.1: the report shows the dimensions of Eris representations.
- `kpnf select` rejects an EDA computed on a different matrix, using the matrix hash in Ruddy's `<eda>.provenance.json` when it is next to the EDA.
- `kpnf report` skips non-table sidecars in `representations/` (Eris artifacts) and records the files it read as inputs in its provenance.
- `comparisons` is a list of `[x, y]` pairs; leave it unset to compare every pair (`comparisons: all` is gone).
- Static typing (Nextflow 26.10 or later): typed params in `main.nf` (unknown params are rejected by Nextflow), typed processes and workflows passing records, and workflow outputs (`output` block) instead of `publishDir`. The output tree is unchanged; `--outdir` and `--publish_dir_mode` still set where and how results are published.
- Prototype pipeline: VALIDATE (`validate-config` of every config before anything runs), REPRESENT (Sylphy encode/embed, Roxy, Eris),
  CHARACTERIZE (Ruddy EDA, PCA, figures, pairwise representation comparison), COMPOSE (raw,
  PCA-reduced or selected blocks, concatenation, final PCA) and an aggregated report.
- `kpnf` package: `stage-manifest`, `select`, `concat`, `plot`, `report`, with `provenance/1` sidecars.
- Test profile on 16 public PDB entries (`examples/test`).
- CI lints the pipeline and runs the test profile with stub tasks (`-stub`).
- Representation pairs are compared on their standardized PCA scores (`comparison_components`, default 5) instead of the raw matrices, so Procrustes runs and large-magnitude columns no longer dominate CKA and Mantel.
- A representation's `config` can hold the tool's options inline in `params.yaml`, or the path to its `--config` file. The test example uses inline configs.
- `docker` and `apptainer` profiles: each process runs the released image of its tool from `ghcr.io/kren-ai-lab`. `stage-manifest` runs in its own task (`KPNF_STAGE_MANIFEST`), so Eris needs only its own image.
- kpnf image on `ghcr.io/kren-ai-lab/kpnf`: `<version>` and `latest` on release tags, `main` on pushes to main.
- A representation or analysis that the data does not allow (the tool exits 3) no longer stops the run: it is skipped, with its error under "Failed steps" in the report, and the steps that need it are not run. Other errors still stop the run.
- The run fails, listing the reasons, when no representation could be generated; an input table without rows is rejected before any task runs.
- Parameters are validated against `nextflow_schema.json` with nf-schema (types, enums, file paths and the structure of `representations` and `compositions`), and `--help` lists them. Unknown parameters (e.g. a misspelled `seq_column`) are rejected before any task runs.
- With `alignment: strict`, the structure manifest must have exactly the ids of `input`.
- `docker` and `apptainer` profiles: HOME points to the task directory, so tools can write their caches and logs (Nextflow runs apptainer with `--no-home`).
- `cache_dir`: persistent cache for the models `sylphy embed` downloads, mounted in the docker and apptainer profiles. Without it, each task downloads its own copy.
- PCA excludes features with non-finite values instead of rows (`--non-finite exclude_features`), so descriptors that are NaN by design (e.g. Roxy motif positions) no longer empty the projection.
- Eris representations take `pool` (`mean`, `mean_std`, `sum`, `max`) to tabulate point clouds by pooling their per-residue features.
- The local profile installs the released libraries from PyPI (Sylphy 1.2.2, Roxy 0.4.0, Eris 0.3.0, Ruddy 0.2.2).
