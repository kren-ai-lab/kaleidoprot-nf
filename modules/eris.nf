nextflow.enable.types = true

// Eris: structure-based representations.

process ERIS_VALIDATE {
    tag name
    label 'process_single'
    container 'ghcr.io/kren-ai-lab/eris:0.3.2'

    input:
    record(name: String, config: Path)

    output:
    name

    script:
    """
    eris validate-config batch-encode ${config}
    """

    stub:
    """
    true
    """
}

process ERIS_ENCODE {
    tag name
    label 'process_medium'
    container 'ghcr.io/kren-ai-lab/eris:0.3.2'

    input:
    record(name: String, tool: String, config: Path, features_source: String?, pool: String?)
    manifest: Path // staged by KPNF_STAGE_MANIFEST: paths point under structures/
    structures: List<Path>

    stage:
    stageAs structures, 'structures/*'

    output:
    record(
        name: name,
        tool: tool,
        features_source: features_source,
        pool: pool,
        artifacts: file("${name}_artifacts", optional: true),
        artifacts_provenance: file("${name}_artifacts.provenance.json", optional: true),
        failed: file("rep_${name}.failed", optional: true)
    )

    script:
    """
    soft-fail rep_${name} eris batch encode ${manifest} --config ${config} --out ${name}_artifacts
    if [ ! -e rep_${name}.failed ]; then
        soft-fail rep_${name} eris pack ${name}_artifacts --out ${name}_artifacts/index.csv
    fi
    """

    stub:
    """
    mkdir -p ${name}_artifacts
    touch ${name}_artifacts.provenance.json
    """
}

process ERIS_TABULATE {
    tag name
    label 'process_medium'
    container 'ghcr.io/kren-ai-lab/eris:0.3.2'

    input:
    record(name: String, artifacts: Path, features_source: String?, pool: String?)

    output:
    record(
        name: name,
        matrix: file("${name}.csv", optional: true),
        provenance: file("${name}.csv.provenance.json", optional: true),
        failed: file("rep_${name}.failed", optional: true)
    )

    script:
    def source = features_source && features_source != 'auto' ? "--source ${features_source}" : ''
    def pooling = pool ? "--pool ${pool}" : ''
    """
    soft-fail rep_${name} eris features ${artifacts}/index.csv --out ${name}.csv ${source} ${pooling}
    """

    stub:
    """
    touch ${name}.csv
    touch ${name}.csv.provenance.json
    """
}
