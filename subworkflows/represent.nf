nextflow.enable.types = true

// Generate every representation listed in params.representations; VALIDATE has already checked the configs.

include { SYLPHY_ENCODE       } from '../modules/sylphy'
include { SYLPHY_EMBED        } from '../modules/sylphy'
include { ROXY_COMPUTE        } from '../modules/roxy'
include { ERIS_ENCODE         } from '../modules/eris'
include { ERIS_TABULATE       } from '../modules/eris'
include { KPNF_STAGE_MANIFEST } from '../modules/kpnf'
include { KPNF_IMPORT         } from '../modules/kpnf'
include { Spec                } from './validate'

workflow REPRESENT {
    take:
    reps: Channel<Spec>
    opts: RepresentOptions

    main:
    encoded = SYLPHY_ENCODE(
        reps.filter { r -> r.tool == 'sylphy-encode' },
        opts.input,
        opts.seq_column,
    )
    embedded = SYLPHY_EMBED(
        reps.filter { r -> r.tool == 'sylphy-embed' },
        opts.input,
        opts.seq_column,
        opts.cache_dir,
    )
    computed = ROXY_COMPUTE(
        reps.filter { r -> r.tool == 'roxy' },
        opts.input,
        opts.seq_column,
    )
    imported = KPNF_IMPORT(
        reps.filter { r -> r.tool == 'external' }.map { r ->
            record(name: r.name, tool: r.tool, table: r.path, id_column: r.id_column ?: 'id')
        },
        opts.input,
        opts.strict,
    )
    all = encoded.mix(embedded).mix(computed).mix(imported)
    if (opts.structures) {
        staged = KPNF_STAGE_MANIFEST(opts.structures, opts.input, opts.strict)
        eris = ERIS_ENCODE(reps.filter { r -> r.tool == 'eris' }, staged, opts.structure_files)
        eris_failed = eris
            .filter { e -> e.failed != null }
            .map { e -> record(name: e.name, tool: e.tool, matrix: null, provenance: null, failed: e.failed) }
        eris_encoded = eris.filter { e -> e.failed == null }
        eris_tabulated = ERIS_TABULATE(eris_encoded)
            .join(
                eris_encoded.map { e -> record(name: e.name, tool: e.tool, artifacts: e.artifacts, artifacts_provenance: e.artifacts_provenance) },
                by: 'name'
            )
            .map { t ->
                // Distograms, contact maps and voxel grids have no feature table: keep the artifacts and report a warning.
                def untabulated = t.failed?.text?.contains('cannot be tabulated')
                record(
                    name: t.name,
                    tool: t.tool,
                    matrix: t.matrix,
                    provenance: t.provenance,
                    artifacts: t.artifacts,
                    artifacts_provenance: t.artifacts_provenance,
                    failed: untabulated ? null : t.failed,
                    no_table: untabulated ? t.failed : null,
                )
            }
        all = all.mix(eris_failed).mix(eris_tabulated)
    }

    emit:
    // Every representation, including the ones that failed (matrix null, failed set).
    reps: Channel<Representation> = all
}

record RepresentOptions {
    input: Path
    seq_column: String
    cache_dir: String?
    structures: Path?           // Eris manifest
    structure_files: List<Path> // files the manifest points to
    strict: Boolean             // the manifest and external tables must have exactly the ids of input
}

record Representation {
    name: String
    tool: String
    matrix: Path?
    provenance: Path?
    artifacts: Path?
    artifacts_provenance: Path?
    failed: Path?
    no_table: Path?             // Eris artifacts without a feature table
}
