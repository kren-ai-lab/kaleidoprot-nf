#!/usr/bin/env python3
# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "matplotlib==3.11.2",
#     "numpy==2.5.5",
#     "pandas==3.1.1",
#     "scikit-learn==1.9.1",
#     "scipy==1.18.1",
# ]
# ///
"""Compare sequence-based ML and structure-based GDL on the PTPAMP benchmark.

Run after steps 06 and 07 have completed. BenchmarkComparison audits the saved
training outputs, compares validation-selected models on the shared test set,
and exports the paired bootstrap, error and structure-confidence analyses.
No models are retrained, reselected on test, or modified.

The paired bootstrap describes uncertainty conditional on the fixed test set,
not variability across training seeds or homology splits. Subgroup analyses
are exploratory, and the comparison concerns complete pipelines rather than
an independent causal effect of structural information.
"""

import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BOOTSTRAP_REPLICATES = 1000
BOOTSTRAP_SEED = 42


def parse_args():
    """Configure paths independently of the working directory."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=PROJECT_ROOT,
        help="PTPAMP case directory containing data and results_gpu",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="New or empty output directory (default: results_gpu/comparison_ml_vs_gdl under project root)",
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Print detailed model, bootstrap and subgroup tables"
    )
    return parser.parse_args()


def print_table(title, frame, *, index=False, decimals=3):
    """Print a compact table without changing the underlying data."""
    print(f"\n{title}")
    print(frame.round(decimals).to_string(index=index))


def main():
    args = parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from commons_functions.comparison_pipeline import BenchmarkComparison

    project_root = args.project_root.resolve()
    output_dir = (args.output_dir or project_root / "results_gpu/comparison_ml_vs_gdl").resolve()
    training_root = (project_root / "results_gpu/training").resolve()
    if output_dir == training_root or training_root in output_dir.parents:
        raise ValueError("Comparison outputs must not be written to the training directory.")
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(f"Output directory must be new or empty: {output_dir}")

    comparison = BenchmarkComparison(project_root, output_dir)
    print("=== PTPAMP ML vs. GDL benchmark comparison ===", flush=True)
    print(f"Output directory: {output_dir}")
    print(f"Bootstrap: {BOOTSTRAP_REPLICATES} replicates | Seed: {BOOTSTRAP_SEED}")

    print("\n[1/5] Audit saved predictions and shared partitions", flush=True)
    audit = comparison.load_and_audit()
    print_table("Experimental audit:", audit.drop(columns="assignment_sha256"))
    balance = comparison.assignments.groupby(["split", "label"]).size().unstack(fill_value=0)
    balance = balance.rename(columns={0: "Negative", 1: "Positive"})
    balance["Total"] = balance.sum(axis=1)
    print_table("Shared benchmark partitions:", balance, index=True)
    print(f"Homology-aware benchmark size: {len(comparison.assignments)}")

    print("\n[2/5] Representation-level comparison", flush=True)
    selected_metrics = comparison.selected_table()
    if args.verbose:
        columns = [
            "family",
            "validation_rank",
            "representation_name",
            "algorithm",
            "validation_mcc",
            "test_mcc",
            "test_macro_f1",
            "test_auroc",
            "test_average_precision",
            "test_balanced_accuracy",
            "test_recall",
            "test_specificity",
            "global_winner",
        ]
        print_table("Selected pipelines (descriptive test results):", selected_metrics[columns])
    comparison.plot_selected_performance()
    comparison.plot_selected_metrics()
    plt.close("all")

    print("\n[3/5] Paired comparison of validation-selected family winners", flush=True)
    winner_metrics = comparison.winner_rows()
    bootstrap_ci, error_overlap = comparison.bootstrap_winners(
        n_boot=BOOTSTRAP_REPLICATES,
        seed=BOOTSTRAP_SEED,
    )
    columns = [
        "family",
        "representation_name",
        "algorithm",
        "validation_mcc",
        "test_mcc",
        "test_macro_f1",
        "test_auroc",
        "test_average_precision",
        "test_recall",
        "test_specificity",
    ]
    if args.verbose:
        print_table("Global validation-selected winners:", winner_metrics[columns])
        print_table(
            "Paired ML minus GDL bootstrap intervals:",
            bootstrap_ci[bootstrap_ci.estimand.eq("delta_ML_minus_GDL")],
        )
        print_table("Paired classification errors:", error_overlap)
    comparison.plot_bootstrap_delta(bootstrap_ci)
    comparison.plot_confusion_matrices()
    comparison.plot_roc_pr()
    comparison.plot_paired_probabilities()
    comparison.plot_calibration()
    plt.close("all")

    print("\n[4/5] Exploratory error and structure-quality analyses", flush=True)
    disagreements = comparison.disagreement_table()
    comparison.plot_error_overlap()
    quality = comparison.structure_quality_table()
    subgroups = comparison.subgroup_table()
    if not quality.empty:
        comparison.plot_structure_confidence()
    plt.close("all")

    if args.verbose:
        print_table(
            "Error types:",
            disagreements.error_type.value_counts().rename_axis("error_type").to_frame("n"),
            index=True,
        )
        interesting = disagreements[disagreements.error_type.ne("both_correct")]
        columns = [
            "sequence_id",
            "label",
            "ml_prediction",
            "gdl_prediction",
            "ml_probability",
            "gdl_probability",
            "error_type",
        ]
        print_table("Examples of paired errors:", interesting[columns].head(25))
        if not quality.empty:
            print_table("ESMFold confidence and peptide length:", quality, decimals=2)
        if not subgroups.empty:
            print_table("Exploratory subgroup metrics:", subgroups)

    # Family-level conclusions use validation-selected winners, not test rankings.
    print(f"\n{comparison.interpretation(bootstrap_ci, error_overlap)}")
    if args.verbose:
        by_family = comparison.models.groupby("family").agg(
            n_selected=("representation", "size"),
            median_validation_mcc=("validation_mcc", "median"),
            median_test_mcc=("test_mcc", "median"),
            mean_test_auroc=("test_auroc", "mean"),
        )
        print_table("Descriptive family-level metrics:", by_family, index=True)

    print("\n[5/5] Export comparison artifacts", flush=True)
    outputs = comparison.save_outputs(bootstrap_ci, error_overlap)
    print(f"CSV reports: {len(outputs)}")
    print(f"PNG figures: {len(list(output_dir.glob('*.png')))}")
    if args.verbose:
        for name, path in outputs.items():
            print(f"  {name}: {path.name}")
    print(f"Comparison reports and manifest: {output_dir}")
    print("ML vs. GDL comparison completed.")


if __name__ == "__main__":
    main()
