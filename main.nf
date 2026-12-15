#!/usr/bin/env nextflow
/*
 * kaleidoprot-nf: integrates Sylphy, Roxy, Eris and Ruddy.
 *
 *   VALIDATE      check every representation's --config with its tool's validate-config
 *   REPRESENT     generate each representation (fan-out), once every config passed
 *   CHARACTERIZE  Ruddy EDA + PCA + figure per representation, pairwise space comparisons
 *   COMPOSE       one-level compositions: raw / PCA-reduced / selected blocks -> concat -> PCA -> figure
 *   KPNF_REPORT   report.md + summary.json
 */

nextflow.enable.types = true

include { paramsHelp ; validateParameters } from 'plugin/nf-schema'
include { checkParams        } from './utils'
include { KALEIDOPROT        } from './workflows/kaleidoprot'

// Described in nextflow_schema.json (see --help). outdir and publish_dir_mode only affect the config.
params {
    // Inputs
    input: Path?
    seq_column: String = 'sequence'
    label_column: String?
    label_type: String = 'auto'                                                                                     // auto | categorical | continuous
    structures: Path?

    // Workflow definition (normally given with -params-file, see examples/test/params.yaml)
    representations: List<Map> = []
    compositions: List<Map> = []
    comparisons: List<List<String>>?

    // Analysis options
    alignment: String = 'strict'
    projection_components: Integer = 2
    projection: String = 'pca'                                                                                      // method of the 2D figures: pca | tsne | umap; each representation or composition can override it
    comparison_components: Integer = 5
    projection_scaling: String = 'standard'
    mantel_permutations: Integer = 999
    eda_max_columns: Integer = 5000
    seed: Integer = 0
    selection: Map = [max_missing: 0.0, near_constant: 0.99, abs_rho: 0.90, method: 'spearman', max_features: null]

    // persistent cache for downloaded models. By default each task downloads its own
    cache_dir: String?
    help: Boolean
}

workflow {

    main:
    if (params.help) {
        log.info(
            paramsHelp(
                parameter: params.help.toString() in ['true', 'false'] ? null : params.help,
                command: 'nextflow run kren-ai-lab/kaleidoprot-nf -profile docker -params-file params.yaml',
            )
        )
        exit(0, '')
    }
    validateParameters()
    def errors = checkParams(params)
    if (errors) {
        error("Invalid parameters:\n  - " + errors.join('\n  - '))
    }
    if (params.cache_dir) {
        file(params.cache_dir).mkdirs() // a missing bind-mount source fails (apptainer) or is created by root (docker)
    }

    kp = KALEIDOPROT()

    publish:
    representations = kp.representations
    eda             = kp.eda
    projections     = kp.projections
    comparisons     = kp.comparisons
    selection       = kp.selection
    compositions    = kp.compositions
    figures         = kp.figures
    report          = kp.report
}

output {
    representations {
        path 'representations'
    }
    eda {
        path 'eda'
    }
    projections {
        path 'projections'
    }
    comparisons {
        path 'comparisons'
    }
    selection {
        path 'selection'
    }
    compositions {
        path 'compositions'
    }
    figures {
        path 'figures'
    }
    report {
        path '.'
    }
}
