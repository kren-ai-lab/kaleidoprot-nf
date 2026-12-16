#!/usr/bin/env python3
# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "numpy==2.5.5",
#     "pandas==3.1.1",
#     "scikit-learn==1.9.1",
#     "torch==2.11.0",
#     "torch-geometric==2.8.1",
# ]
# ///
"""Train and evaluate structure-based GDL classifiers for the PTPAMP benchmark.

The benchmark uses ten existing Eris representations and nineteen candidate
architectures. GDLTrainingPipeline handles preprocessing, training, early
stopping, validation-only selection, test evaluation and final auditing.
All representations use the same homology-aware partitions as the ML benchmark.

Run after step 05. This script does not regenerate structures, representations
or splits. A repeated benchmark on the same test partition is not an independent
holdout; never use test performance for model selection or threshold tuning.
"""

import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_args():
    """Configure input and output paths and the training device."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--source-path",
        type=Path,
        default=PROJECT_ROOT / "data/processed_data/antibacterial_sequences/sequences.csv",
        help="Curated sequence dataset",
    )
    parser.add_argument(
        "--homology-dir",
        type=Path,
        default=PROJECT_ROOT / "results_gpu/homology",
        help="Homology metadata and shared split directory",
    )
    parser.add_argument(
        "--representations-dir",
        type=Path,
        default=PROJECT_ROOT / "results_gpu/representations",
        help="KaleidoProt-NF structural artifacts",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results_gpu/training/gdl",
        help="New or empty directory for GDL benchmark results",
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="Training device")
    return parser.parse_args()


def main():
    args = parse_args()
    from commons_functions.gdl_training_pipeline import (
        CANDIDATES,
        REPRESENTATIONS,
        GDLConfig,
        GDLTrainingPipeline,
    )

    homology_dir = args.homology_dir.resolve()
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(f"Output directory must be new or empty: {output_dir}")

    # Fixed experimental configuration from the original notebook.
    config = GDLConfig(
        project_root=PROJECT_ROOT,
        source_path=args.source_path.resolve(),
        splits_path=homology_dir / "splits/benchmark_assignments.csv",
        homology_metadata_path=homology_dir / "homology_metadata.json",
        eris_dir=args.representations_dir.resolve(),
        results_dir=output_dir,
        device=args.device,
        seed=42,
        prediction_threshold=0.50,
        epochs=150,
        patience=25,
        learning_rate=1e-3,
        weight_decay=1e-4,
        hidden=64,
        graph_batch_size=32,
        dense_batch_size=16,
        voxel_batch_size=2,
        max_points=2048,
        matrix_size=128,
    )
    pipeline = GDLTrainingPipeline(config)
    print("=== PTPAMP structure-based GDL benchmark ===", flush=True)
    print(f"Device: {pipeline.device}")
    print(f"Representations: {len(REPRESENTATIONS)} | Candidates: {len(CANDIDATES)}")
    print(f"Output directory: {output_dir}")

    print("\n[1/5] Input preflight", flush=True)
    split_summary = pipeline.preflight()
    print(split_summary.to_string())

    print("\n[2/5] Candidate training and validation", flush=True)
    pipeline.train_candidates()

    # Freeze one architecture per representation using validation scores only.
    print("\n[3/5] Validation-only model selection", flush=True)
    selected = pipeline.select_by_validation()
    columns = [
        "validation_rank",
        "representation",
        "algorithm",
        "modality",
        "validation_mcc",
        "validation_macro_f1",
        "validation_auroc",
        "is_global_gdl_winner",
    ]
    print(selected[columns].round(4).to_string(index=False))

    print("\n[4/5] Fixed test evaluation", flush=True)
    test_results = pipeline.evaluate_selected()

    print("\n[5/5] Final benchmark audit", flush=True)
    benchmark_summary = pipeline.audit_results()
    print(benchmark_summary.round(4).to_string(index=False))
    print(f"\nGDL benchmark completed. Selected test results: {len(test_results)}")
    print(f"Metrics, checkpoints, predictions and metadata: {output_dir}")


if __name__ == "__main__":
    main()
