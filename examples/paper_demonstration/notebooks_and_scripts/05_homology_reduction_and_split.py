#!/usr/bin/env python3
# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "numpy==2.5.5",
#     "pandas==3.1.1",
#     "scikit-learn==1.9.1",
# ]
# ///
# Also needs MMseqs2 on PATH (conda install -c conda-forge -c bioconda mmseqs2).
"""Reduce PTPAMP sequence redundancy and create a fixed homology-aware split.

Cluster the complete dataset with MMseqs2 at 70% sequence identity and
80% bidirectional coverage, retain one representative per cluster, and
assign clusters to training, validation, and test partitions. Detected
cluster connections do not establish the absence of all other homologous
relationships.

Both ML and GDL benchmarks must use the exported benchmark_assignments.csv.
The input dataset and existing KaleidoProt-NF representations are read-only
with respect to this workflow.

Usage:
    python 05_homology_reduction_and_split.py
    python 05_homology_reduction_and_split.py --threads 4 --output-dir /path/to/homology

Requires MMseqs2 on PATH, pandas, and commons_functions.homology_pipeline
from the case study.
"""

import argparse
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

CASE_ROOT = Path(__file__).resolve().parent.parent
IDENTITY = 0.70
COVERAGE = 0.80
CLUSTER_MODE = 1
COVERAGE_MODE = 0
ALIGNMENT_MODE = 3
EVALUE = 1.0
SENSITIVITY = 7.5
SEED = 42
N_CANDIDATES = 400
TARGET_FRACTIONS = {"train": 0.70, "validation": 0.10, "test": 0.20}
EXPECTED_LABEL_COUNTS = {0: 594, 1: 297}
EXPECTED_N_SEQUENCES = 891


def parse_args() -> argparse.Namespace:
    """Configure input and output paths and the MMseqs2 thread count."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--data-path",
        type=Path,
        default=CASE_ROOT / "data/processed_data/antibacterial_sequences/sequences.csv",
        help="Curated PTPAMP CSV containing id, sequence, and label.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=CASE_ROOT / "results_gpu/homology",
        help="New or empty directory for clustering, splits, and metadata.",
    )
    parser.add_argument("--threads", type=int, default=4, help="MMseqs2 threads (default: 4).")
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show MMseqs2 output in the terminal instead of writing it to mmseqs.log.",
    )
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be a positive integer.")
    return args


def load_validated_sequences(data_path: Path, pipeline) -> tuple[pd.DataFrame, str]:
    """Verify the stable ID contract and the expected PTPAMP dataset."""
    source = pd.read_csv(data_path, dtype={"id": "string"})
    if not {"id", "sequence", "label"}.issubset(source.columns):
        raise ValueError("The KaleidoProt-NF dataset must contain id, sequence and label.")
    if source["id"].isna().any() or source["id"].duplicated().any():
        raise ValueError("Missing or duplicate KaleidoProt-NF IDs.")
    if source["sequence"].isna().any() or source["sequence"].duplicated().any():
        raise ValueError("Expected one row per sequence without missing sequences.")

    df, dataset_sha256 = pipeline.load_sequences(data_path)
    expected_ids = source.set_index("sequence")["id"]
    observed_ids = df.set_index("sequence")["sequence_id"]
    if set(expected_ids.index) != set(observed_ids.index):
        raise ValueError("Input sequences differ from the helper's normalized sequences.")
    if not expected_ids.astype(str).sort_index().equals(observed_ids.astype(str).sort_index()):
        raise ValueError("KaleidoProt-NF id and generated sequence_id differ; do not continue.")
    if len(df) != EXPECTED_N_SEQUENCES or df["label"].value_counts().to_dict() != EXPECTED_LABEL_COUNTS:
        raise ValueError(
            "Dataset differs from the validated PTPAMP case (891 sequences, 297 positive, 594 negative)."
        )

    print(f"Sequences: {len(df):,}")
    print("Labels:", df["label"].value_counts().sort_index().to_dict())
    print(f"ID agreement: {len(df)}/{len(source)}")
    print("Dataset SHA-256:", dataset_sha256)
    return df, dataset_sha256


@contextmanager
def cluster_output(log_path: Path, verbose: bool):
    """Capture Python and subprocess output without changing MMseqs2 parameters."""
    if verbose:
        yield
        return

    sys.stdout.flush()
    sys.stderr.flush()
    with log_path.open("w", encoding="utf-8") as log:
        saved_stdout = os.dup(1)
        saved_stderr = os.dup(2)
        try:
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
            yield
        finally:
            try:
                sys.stdout.flush()
                sys.stderr.flush()
            finally:
                os.dup2(saved_stdout, 1)
                os.dup2(saved_stderr, 2)
                os.close(saved_stdout)
                os.close(saved_stderr)


def main() -> None:
    """Run clustering, representative selection, partitioning, and reporting."""
    args = parse_args()
    data_path = args.data_path.resolve()
    output_dir = args.output_dir.resolve()

    # Avoid mixing outputs from independent benchmark runs.
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(f"Output directory must be new or empty: {output_dir}")

    from commons_functions.homology_pipeline import HomologySplitPipeline

    mmseqs_version = HomologySplitPipeline.mmseqs_version()
    print("MMseqs2 version:", mmseqs_version)
    print("Input dataset:", data_path)
    print("Output directory:", output_dir)

    df, dataset_sha256 = load_validated_sequences(data_path, HomologySplitPipeline)
    output_dir.mkdir(parents=True, exist_ok=True)
    fasta_path = HomologySplitPipeline.write_fasta(df, output_dir)

    # Cluster all input peptides before selecting representatives or splits.
    log_path = output_dir / "mmseqs.log"
    print(f"Clustering: identity={IDENTITY:.0%}, coverage={COVERAGE:.0%}, threads={args.threads}", flush=True)
    if not args.verbose:
        print(f"MMseqs2 log: {log_path}", flush=True)
    try:
        with cluster_output(log_path, args.verbose):
            clusters, cluster_config = HomologySplitPipeline.cluster_sequences(
                df,
                fasta_path,
                output_dir,
                identity=IDENTITY,
                coverage=COVERAGE,
                cluster_mode=CLUSTER_MODE,
                coverage_mode=COVERAGE_MODE,
                alignment_mode=ALIGNMENT_MODE,
                evalue=EVALUE,
                sensitivity=SENSITIVITY,
                threads=args.threads,
                source_sha256=dataset_sha256,
                mmseqs_version=mmseqs_version,
            )
    except Exception:
        if not args.verbose:
            print(f"Clustering failed. See {log_path}", file=sys.stderr)
        raise
    print("Clusters:", clusters["cluster_id"].nunique())

    reduced, reduction_info = HomologySplitPipeline.select_representatives(clusters, output_dir)
    print(f"Retained: {len(reduced):,} / {len(df):,}")
    print("Mixed-label clusters:", reduction_info["n_mixed_label_clusters"])
    print("Retained class counts:", reduced["label"].value_counts().sort_index().to_dict())

    # Representatives inherit the partition of their complete cluster.
    full_assignments, benchmark_assignments, split_report = HomologySplitPipeline.generate_fixed_split(
        clusters,
        reduced,
        output_dir,
        seed=SEED,
        n_candidates=N_CANDIDATES,
        target_fractions=TARGET_FRACTIONS,
    )
    print("\nBenchmark class counts by partition:")
    counts = benchmark_assignments.groupby(["split", "label"]).size().unstack(fill_value=0)
    counts = counts.reindex(index=["train", "validation", "test"], columns=[0, 1], fill_value=0)
    counts.columns = ["Negative", "Positive"]
    counts["Total"] = counts.sum(axis=1)
    print(counts.to_string())
    leakage = int((full_assignments.groupby("cluster_id")["split"].nunique() > 1).sum())
    print("Cluster leakage:", leakage)
    if leakage:
        raise ValueError("Clusters overlap between partitions; do not use these splits.")

    HomologySplitPipeline.write_metadata(
        data_path,
        output_dir,
        mmseqs_version=mmseqs_version,
        cluster_config=cluster_config,
        reduction=reduction_info,
        split_report=split_report,
    )
    print("Shared split:", output_dir / "splits/benchmark_assignments.csv")
    print("Metadata:", output_dir / "homology_metadata.json")
    print("Homology reduction and dataset partitioning completed.")


if __name__ == "__main__":
    main()
