nextflow.enable.types = true

include { comparisonPairs ; projectionsOf ; configOf ; lastLine ; structureFiles } from '../utils'

include { VALIDATE     } from '../subworkflows/validate'
include { REPRESENT    } from '../subworkflows/represent'
include { CHARACTERIZE } from '../subworkflows/characterize'
include { COMPOSE      } from '../subworkflows/compose'
include { KPNF_REPORT  } from '../modules/kpnf'

workflow KALEIDOPROT {

    main:
    specs = channel.fromList(params.representations)
        .map { r ->
            record(
                name: r.name as String,
                tool: r.tool as String,
                config: configOf(r),
                path: r.path ? file(r.path as String, checkIfExists: true) : null,
                id_column: r.id_column as String,
                features_source: r.features_source as String,
                pool: r.pool as String,
            )
        }
    validated = VALIDATE(specs)
    all_reps = REPRESENT(
        validated,
        record(
            input: params.input,
            seq_column: params.seq_column,
            cache_dir: params.cache_dir,
            structures: params.structures,
            structure_files: params.structures ? structureFiles(params.structures) : [],
            strict: params.alignment == 'strict',
        ),
    )
    reps = all_reps.filter { r -> r.matrix != null }

    labels = params.label_column ? params.input as Path : null
    characterized = CHARACTERIZE(
        reps,
        comparisonPairs(params),
        record(
            comparison_components: params.comparison_components,
            projection_scaling: params.projection_scaling,
            projections: projectionsOf(params),
            eda_max_columns: params.eda_max_columns,
            mantel_permutations: params.mantel_permutations,
            alignment: params.alignment,
            seed: params.seed,
            labels: labels,
            label_column: params.label_column,
            label_type: params.label_type,
        ),
    )
    composed = COMPOSE(
        reps,
        characterized.eda,
        params.compositions,
        record(
            selection: params.selection,
            alignment: params.alignment,
            projection_components: params.projection_components,
            projection: params.projection,
            seed: params.seed,
            labels: labels,
            label_column: params.label_column,
            label_type: params.label_type,
        ),
    )

    // Fail the run when no representation was produced.
    all_reps
        .collect()
        .subscribe { rs ->
            if (rs.every { r -> r.matrix == null && r.no_table == null }) {
                def reasons = rs.collect { r -> "${r.name}: ${lastLine(r.failed)}" }
                error("No representation could be generated:\n  - " + reasons.join('\n  - '))
            }
            def untabulated = rs.findAll { r -> r.no_table != null }.collect { r -> r.name }
            if (untabulated) {
                log.warn("No feature table for ${untabulated.join(', ')}: Eris artifacts published, left out of the analyses")
            }
        }

    all_pca = characterized.pca.mix(composed.pca)
    all_projected = characterized.projected.mix(composed.projected)
    all_figures = characterized.figures.mix(composed.figures)

    // Eris artifacts are kept when only the feature table failed: some representations (distograms, voxel grids) have none.
    representations = all_reps
        .filter { r -> r.matrix != null || r.artifacts != null }
        .map { r -> record(matrix: r.matrix, provenance: r.provenance, artifacts: r.artifacts, artifacts_provenance: r.artifacts_provenance) }
    eda = characterized.eda
        .filter { e -> e.eda != null }
        .map { e -> record(eda: e.eda, provenance: e.provenance) }
    projections = all_pca
        .filter { p -> p.pca != null }
        .map { p -> record(pca: p.pca, provenance: p.provenance) }
        .mix(all_projected.filter { p -> p.projection != null }.map { p -> record(pca: p.projection, provenance: p.provenance) })
    comparisons = characterized.comparisons
        .filter { c -> c.comparison != null }
        .map { c -> record(comparison: c.comparison, provenance: c.provenance) }
    selection = composed.selection.map { s -> record(selected: s.selected, report: s.report, provenance: s.provenance) }
    compositions = composed.compositions.map { c -> record(matrix: c.matrix, blocks: c.blocks, provenance: c.provenance) }
    figures = all_figures
        .filter { f -> f.figure != null }
        .map { f -> record(figure: f.figure, provenance: f.provenance) }

    failed = all_reps
        .map { r -> r.failed }
        .mix(characterized.eda.map { e -> e.failed })
        .mix(characterized.comparisons.map { c -> c.failed })
        .mix(all_pca.map { p -> p.failed })
        .mix(all_projected.map { p -> p.failed })
        .mix(all_figures.map { f -> f.failed })
        .filter { f -> f != null }
    failed
        .collect()
        .subscribe { fs ->
            if (fs) {
                def reasons = fs.collect { f -> "${f.baseName}: ${lastLine(f)}" }
                log.warn("Some analyses could not be run (details in the report):\n  - " + reasons.join('\n  - '))
            }
        }

    report = KPNF_REPORT(
        reps.map { r -> r.provenance }.mix(reps.map { r -> r.matrix }).collect(), // matrices: redundancy profile
        projections.map { p -> p.pca }.collect(),
        comparisons.map { c -> c.comparison }.collect(),
        selection.map { s -> s.report }.mix(selection.map { s -> s.provenance }).collect(), // sidecars: abs_rho
        compositions.map { c -> c.blocks }.collect(),
        figures.map { f -> f.figure }.collect(),
        failed.collect(),
        all_reps.map { r -> r.no_table }.filter { f -> f != null }.collect(),
        labels,
        params.label_column,
        params.label_type,
    )

    emit:
    representations: Channel<Record> = representations
    eda: Channel<Record> = eda
    projections: Channel<Record> = projections
    comparisons: Channel<Record> = comparisons
    selection: Channel<Record> = selection
    compositions: Channel<Record> = compositions
    figures: Channel<Record> = figures
    report: Channel<Path> = report
}
