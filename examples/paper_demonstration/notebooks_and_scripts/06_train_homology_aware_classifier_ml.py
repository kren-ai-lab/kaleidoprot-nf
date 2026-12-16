#!/usr/bin/env python3
# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "joblib==1.6.0",
#     "numpy==2.5.5",
#     "pandas==3.1.1",
#     "pyarrow==26.0.1",
#     "scikit-learn==1.9.1",
# ]
# ///
"""Train and evaluate sequence-based ML classifiers for the PTPAMP benchmark.

Five KaleidoProt-NF feature matrices are evaluated with four classifiers using
shared homology-aware partitions. Preprocessing and model fitting are delegated
to MLTrainingPipeline. Model selection uses validation MCC, macro-F1 and AUROC;
only the locked models are evaluated on the fixed test partition.

Run this script after homology reduction (step 05). Existing representations
and partitions are read, not regenerated. Repeated evaluation on the same test
partition is a reproduction of the benchmark, not an independent holdout.
"""

import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SEED = 42
PREDICTION_THRESHOLD = 0.50
ALGORITHMS = ("logistic_regression", "random_forest", "svm_rbf", "knn")
REPRESENTATION_FILES = {
    "roxy": "roxy_ptpamp.parquet",
    "esm2_8m": "esm2_8m.parquet",
    "esmc_300m": "esmc_300m.parquet",
    "prot_bert": "prot_bert.parquet",
    "prot_t5": "prot_t5.parquet",
}


def parse_args():
    """Resolve input and output paths independently of the working directory."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--data-path",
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
        help="KaleidoProt-NF feature matrices",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results_gpu/training/ml",
        help="New or empty directory for ML benchmark results",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    from commons_functions.ml_training_pipeline import MLTrainingPipeline

    data_path = args.data_path.resolve()
    homology_dir = args.homology_dir.resolve()
    output_dir = args.output_dir.resolve()
    representations = {
        name: args.representations_dir.resolve() / filename for name, filename in REPRESENTATION_FILES.items()
    }
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(f"Output directory must be new or empty: {output_dir}")

    print("=== PTPAMP sequence-based ML benchmark ===", flush=True)
    print(f"Output directory: {output_dir}")
    print(f"Representations: {len(representations)} | Candidates: {len(representations) * len(ALGORITHMS)}")
    print(f"Seed: {SEED} | Prediction threshold: {PREDICTION_THRESHOLD:.2f}")

    print("\n[1/4] Input preflight", flush=True)
    protocol = MLTrainingPipeline.load_protocol(data_path, homology_dir)
    balance = protocol["assignments"].groupby(["split", "label"]).size().unstack(fill_value=0)
    print(balance.to_string())
    inputs = MLTrainingPipeline.preflight_representations(protocol, representations)
    for name, item in inputs.items():
        print(f"{name}: {len(item['frame'])} sequences, {len(item['features'])} features")
    del inputs

    print("\n[2/4] Candidate training and validation", flush=True)
    validation_results, _ = MLTrainingPipeline.train_candidates(
        protocol,
        representations,
        output_dir,
        algorithms=ALGORITHMS,
        seed=SEED,
        threshold=PREDICTION_THRESHOLD,
    )

    # Lock validation-selected models before accessing test predictions.
    print("\n[3/4] Validation-only model selection", flush=True)
    selected = MLTrainingPipeline.select_by_validation(validation_results, output_dir)
    columns = [
        "validation_rank",
        "representation",
        "algorithm",
        "validation_mcc",
        "validation_macro_f1",
        "validation_auroc",
        "is_global_ml_winner",
    ]
    print(selected[columns].round(4).to_string(index=False))

    print("\n[4/4] Fixed test evaluation", flush=True)
    test_results, _ = MLTrainingPipeline.evaluate_selected(protocol, representations, output_dir)
    columns = ["representation", "algorithm", "n", "accuracy", "macro_f1", "mcc", "auroc"]
    print(test_results[columns].round(4).to_string(index=False))
    print(f"\nML benchmark completed. Selected test results: {len(test_results)}")
    print(f"Metrics, models, predictions and metadata: {output_dir}")


if __name__ == "__main__":
    main()
