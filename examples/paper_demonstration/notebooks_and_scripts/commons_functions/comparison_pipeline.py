"""Read-only and reproducible ML vs structural GDL benchmark comparison.

This module does not train, retune, rerank using test, or modify either training directory.
All evaluation uses the SAME locked test examples and saved predictions.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

PREDICTION_FIELDS = [
    "sequence_id",
    "sequence",
    "label",
    "cluster_id",
    "split",
    "probability_positive",
    "predicted_label",
]
METRICS = [
    "mcc",
    "macro_f1",
    "auroc",
    "average_precision",
    "balanced_accuracy",
    "accuracy",
    "precision",
    "recall",
    "specificity",
    "brier",
]
FIGURE_SIZE = (10, 5)
FRIENDLY = {
    "roxy": "Roxy",
    "esm2_8m": "ESM2-8M",
    "esmc_300m": "ESM-C-300M",
    "prot_bert": "ProtBERT",
    "prot_t5": "ProtT5",
    "atom_knn_graph": "Atom kNN graph",
    "residue_knn_graph": "Residue kNN graph",
    "residue_contact_graph": "Residue contact graph",
    "atom_point_cloud": "Atom point cloud",
    "residue_point_cloud": "Residue point cloud",
    "residue_distogram": "Residue distogram",
    "residue_distogram_bins": "Binned distogram",
    "residue_contact_map": "Residue contact map",
    "residue_contact_map_bins": "Binned contact map",
    "residue_voxel_grid": "Residue voxel grid",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def score_frame(frame: pd.DataFrame) -> dict:
    y = frame["label"].to_numpy(dtype=int)
    p = frame["probability_positive"].to_numpy(dtype=float)
    pred = frame["predicted_label"].to_numpy(dtype=int)
    _assert(len(y) > 0 and np.isin(y, [0, 1]).all(), "Invalid labels in predictions")
    _assert(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), "Invalid model probabilities")
    _assert(np.array_equal(pred, (p >= 0.5).astype(int)), "Model labels must use threshold 0.50")
    _assert(np.isin(pred, [0, 1]).all(), "Invalid predicted labels")
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    both_classes = len(set(y)) == 2
    return {
        "n": len(y),
        "n_positive": int(y.sum()),
        "n_negative": int(len(y) - y.sum()),
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred) if both_classes else np.nan,
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "mcc": matthews_corrcoef(y, pred) if both_classes else np.nan,
        "auroc": roc_auc_score(y, p) if both_classes else np.nan,
        "average_precision": average_precision_score(y, p) if both_classes else np.nan,
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "specificity": tn / (tn + fp) if tn + fp else np.nan,
        "brier": brier_score_loss(y, p),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


class BenchmarkComparison:
    """Data audit, paired analyses, and plots for completed saved ML/GDL runs."""

    def __init__(self, project_root: str | Path, output_dir: str | Path | None = None):
        self.root = Path(project_root).resolve()
        self.output_dir = (
            Path(output_dir).resolve() if output_dir else self.root / "results_gpu/comparison_ml_vs_gdl"
        )
        self.training = {family: self.root / f"results_gpu/training/{family}" for family in ("ml", "gdl")}
        self.assignments = None
        self.models = None
        self.predictions = {}
        self.selected = {}
        self.metadata = {}
        self.structure = None
        self.audit = {}

    def load_and_audit(self) -> pd.DataFrame:
        """Fail closed on inconsistent benchmark, selection, labels or test predictions."""
        assn_path = self.root / "results_gpu/homology/splits/benchmark_assignments.csv"
        source_path = self.root / "data/processed_data/antibacterial_sequences/sequences.csv"
        homology_meta = _json(self.root / "results_gpu/homology/homology_metadata.json")
        _assert(homology_meta["source_sha256"] == sha256(source_path), "Homology source hash mismatch")
        _assert(
            homology_meta["files"]["benchmark_assignments"]["sha256"] == sha256(assn_path),
            "Benchmark assignments changed since homology generation",
        )
        a = pd.read_csv(assn_path)
        required = {"sequence_id", "sequence", "label", "cluster_id", "split"}
        _assert(required.issubset(a.columns), "Missing assignment columns")
        _assert(a.sequence_id.is_unique and a.sequence.is_unique, "Duplicate benchmark keys")
        _assert(not a[list(required)].isna().any().any(), "Missing assignment fields")
        _assert(set(a.split) == {"train", "validation", "test"}, "Expected fixed partitions")
        _assert(set(a.label) == {0, 1}, "Expected binary labels")
        _assert((a.groupby("cluster_id").split.nunique() == 1).all(), "Homology cluster leakage")
        self.assignments = a
        run_rows = []
        audit_lines = []
        for fam in ("ml", "gdl"):
            folder = self.training[fam]
            m = _json(folder / "training_metadata.json")
            self.metadata[fam] = m
            _assert(m.get("stage") == "test_evaluated_locked", f"{fam}: results are not test-locked")
            _assert(m.get("source_sha256") == sha256(source_path), f"{fam}: incorrect source")
            _assert(
                m.get("train_validation_test_assignment_sha256") == sha256(assn_path),
                f"{fam}: different benchmark assignments",
            )
            _assert(
                abs(float(m.get("classification_threshold", np.nan)) - 0.5) < 1e-12,
                f"{fam}: threshold inconsistent with ML",
            )
            _assert(m.get("primary_selection_metric") == "validation_mcc", f"{fam}: wrong selection metric")
            _assert(
                m.get("selection_tiebreakers")
                == ["validation_macro_f1", "validation_auroc", "algorithm_name"],
                f"{fam}: different tie breaking rule",
            )
            val = pd.read_csv(folder / "validation_metrics.csv")
            test = pd.read_csv(folder / "test_metrics_selected.csv")
            selected = pd.read_csv(folder / "selected_models.csv")
            self.selected[fam] = selected
            _assert(
                selected.representation.is_unique and len(selected) == (5 if fam == "ml" else 10),
                f"{fam}: incomplete or repeated selected representations",
            )
            _assert(
                len(val.query("split == 'validation'")) == int(m["n_candidate_models"]),
                f"{fam}: missing validation candidates",
            )
            _assert(set(val.split) == {"train", "validation"}, f"{fam}: candidate scores contain test")
            _assert(
                set(test.split) == {"test"} and len(test) == len(selected), f"{fam}: unexpected test results"
            )
            _assert(
                set(selected.representation) == set(m["representations"]),
                f"{fam}: selected representations inconsistent with metadata",
            )
            _assert(
                not val.duplicated(["representation", "algorithm", "split"]).any(),
                f"{fam}: duplicate validation combinations",
            )
            ranked = (
                val[val.split.eq("validation")]
                .sort_values(
                    ["representation", "mcc", "macro_f1", "auroc", "algorithm"],
                    ascending=[True, False, False, False, True],
                    kind="mergesort",
                )
                .drop_duplicates("representation")
            )
            actual = selected.set_index("representation")
            expected = ranked.set_index("representation")
            _assert(
                (actual.loc[expected.index, "algorithm"] == expected.algorithm).all(),
                f"{fam}: selected models do not match validation-only model selection",
            )
            glob = selected.sort_values("validation_rank").iloc[0]
            _assert(int(glob.validation_rank) == 1, f"{fam}: invalid global rank")
            winner_tag = "is_global_ml_winner" if fam == "ml" else "is_global_gdl_winner"
            _assert(
                bool(glob[winner_tag]) and selected[winner_tag].sum() == 1,
                f"{fam}: ambiguous global validation winner",
            )
            declared = m.get(f"global_{fam}_winner", {})
            _assert(
                declared.get("representation") == glob.representation
                and declared.get("algorithm") == glob.algorithm,
                f"{fam}: winner metadata mismatch",
            )
            expected_global = ranked.sort_values(
                ["mcc", "macro_f1", "auroc", "representation", "algorithm"],
                ascending=[False, False, False, True, True],
                kind="mergesort",
            ).iloc[0]
            _assert(
                (glob.representation, glob.algorithm)
                == (expected_global.representation, expected_global.algorithm),
                f"{fam}: global winner chosen inconsistently",
            )
            for item in selected.itertuples(index=False):
                run_id = f"{item.representation}__{item.algorithm}"
                trow = test[(test.representation == item.representation) & (test.algorithm == item.algorithm)]
                _assert(len(trow) == 1, f"{fam}: absent test score for {run_id}")
                pfile = folder / "predictions" / f"{run_id}.csv"
                p = pd.read_csv(pfile)
                _assert(set(PREDICTION_FIELDS).issubset(p.columns), f"{fam}: incorrect prediction schema")
                _assert(
                    p.sequence_id.is_unique and set(p.split) == {"train", "validation", "test"},
                    f"{fam}: duplicated/incomplete predictions {run_id}",
                )
                joined = p.merge(
                    a[list(required)],
                    on="sequence_id",
                    how="outer",
                    suffixes=("", "_expected"),
                    validate="one_to_one",
                    indicator=True,
                )
                _assert(
                    (joined._merge == "both").all(), f"{fam}: sequence coverage not identical in {run_id}"
                )
                for field in ("sequence", "label", "cluster_id", "split"):
                    _assert(
                        joined[field].astype(str).equals(joined[field + "_expected"].astype(str)),
                        f"{fam}: {field} mismatch in {run_id}",
                    )
                te = p.loc[p.split.eq("test")].copy().sort_values("sequence_id").reset_index(drop=True)
                _assert(len(te) == sum(a.split == "test"), f"{fam}: incomplete test predictions")
                recalc = score_frame(te)
                for metric in (
                    "accuracy",
                    "macro_f1",
                    "mcc",
                    "auroc",
                    "balanced_accuracy",
                    "average_precision",
                    "precision",
                    "recall",
                    "specificity",
                ):
                    _assert(
                        np.isclose(recalc[metric], float(trow.iloc[0][metric]), atol=1e-8),
                        f"{fam}: {metric} inconsistent with saved test predictions for {run_id}",
                    )
                te["family"] = fam.upper()
                te["representation"] = item.representation
                te["algorithm"] = item.algorithm
                te["run_id"] = run_id
                self.predictions[(fam, item.representation)] = te
                run_rows.append(
                    {
                        "family": fam.upper(),
                        "representation": item.representation,
                        "representation_name": FRIENDLY.get(item.representation, item.representation),
                        "algorithm": item.algorithm,
                        "run_id": run_id,
                        "validation_rank": int(item.validation_rank),
                        "global_winner": bool(getattr(item, winner_tag)),
                        "modality": getattr(item, "modality", "sequence"),
                        **{f"test_{k}": v for k, v in recalc.items()},
                        **{
                            f"validation_{k}": float(expected.loc[item.representation][k])
                            for k in (
                                "mcc",
                                "macro_f1",
                                "auroc",
                                "accuracy",
                                "balanced_accuracy",
                                "average_precision",
                            )
                        },
                        "train_mcc": float(
                            val[
                                (val.representation == item.representation)
                                & (val.algorithm == item.algorithm)
                                & (val.split == "train")
                            ].iloc[0]["mcc"]
                        ),
                    }
                )
            audit_lines.append(
                {
                    "family": fam.upper(),
                    "candidate_models": m["n_candidate_models"],
                    "selected_models": len(selected),
                    "test_ids": int(sum(a.split == "test")),
                    "global_winner": f"{glob.representation} × {glob.algorithm}",
                    "stage": m["stage"],
                    "assignment_sha256": sha256(assn_path),
                }
            )
        self.models = pd.DataFrame(run_rows).sort_values(["family", "validation_rank"]).reset_index(drop=True)
        self.audit = pd.DataFrame(audit_lines)
        _assert(
            set(self.predictions[("ml", self.selected["ml"].iloc[0].representation)].sequence_id)
            == set(self.predictions[("gdl", self.selected["gdl"].iloc[0].representation)].sequence_id),
            "ML and GDL have different test identifiers",
        )
        struct_file = self.root / "data/processed_data/antibacterial_structures/structure_summary.csv"
        if struct_file.is_file():
            st = pd.read_csv(struct_file)
            _assert(st.sequence_id.is_unique, "Duplicate structure IDs")
            matched = a.merge(
                st[["sequence_id", "sequence", "label", "mean_plddt", "status"]],
                on="sequence_id",
                how="left",
                validate="one_to_one",
                suffixes=("", "_structure"),
            )
            _assert(
                matched["mean_plddt"].notna().all() and matched["status"].eq("success").all(),
                "Some benchmark peptides lack ESMFold structures",
            )
            _assert(
                matched["sequence"].eq(matched["sequence_structure"]).all()
                and matched["label"].eq(matched["label_structure"]).all(),
                "Structural dataset inconsistent with benchmark labels",
            )
            self.structure = matched
        return self.audit

    def selected_table(self) -> pd.DataFrame:
        cols = [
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
        return self.models[cols].copy()

    def winner_rows(self) -> pd.DataFrame:
        return (
            self.models[self.models.global_winner]
            .sort_values("family", ascending=False)
            .reset_index(drop=True)
        )

    def winner_predictions(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        winner = self.winner_rows().set_index("family")
        ml = self.predictions[("ml", winner.loc["ML", "representation"])].copy()
        gdl = self.predictions[("gdl", winner.loc["GDL", "representation"])].copy()
        _assert(
            np.array_equal(ml.sequence_id, gdl.sequence_id) and np.array_equal(ml.label, gdl.label),
            "Paired winner predictions are not aligned",
        )
        return ml, gdl

    def bootstrap_winners(self, n_boot: int = 1000, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Paired, label-stratified bootstrap over held-out peptides. Delta is ML − GDL.

        The 124 test peptides are singleton homology clusters, so individual-level resampling
        also equals a simple cluster-level resampling here. This is an exploratory CI.
        """
        ml, gdl = self.winner_predictions()
        label = ml.label.to_numpy()
        groups = {k: np.flatnonzero(label == k) for k in (0, 1)}
        _assert(all(len(v) for v in groups.values()), "Bootstrap needs both labels")
        _assert(n_boot >= 100, "Bootstrap requires >= 100 resamples")
        rng = np.random.default_rng(seed)
        metrics = (
            "mcc",
            "macro_f1",
            "auroc",
            "average_precision",
            "balanced_accuracy",
            "accuracy",
            "recall",
            "specificity",
            "brier",
        )
        point_ml, point_gdl = score_frame(ml), score_frame(gdl)
        values = {
            k: {"ML": np.empty(n_boot), "GDL": np.empty(n_boot), "delta_ML_minus_GDL": np.empty(n_boot)}
            for k in metrics
        }
        for j in range(n_boot):
            index = np.concatenate(
                [rng.choice(indices, size=len(indices), replace=True) for indices in groups.values()]
            )
            sm, sg = score_frame(ml.iloc[index]), score_frame(gdl.iloc[index])
            for metric in metrics:
                values[metric]["ML"][j] = sm[metric]
                values[metric]["GDL"][j] = sg[metric]
                values[metric]["delta_ML_minus_GDL"][j] = sm[metric] - sg[metric]
        ci = []
        for metric in metrics:
            for group, point in (
                ("ML", point_ml[metric]),
                ("GDL", point_gdl[metric]),
                ("delta_ML_minus_GDL", point_ml[metric] - point_gdl[metric]),
            ):
                low, high = np.quantile(values[metric][group], [0.025, 0.975])
                ci.append(
                    {
                        "metric": metric,
                        "estimand": group,
                        "estimate": float(point),
                        "ci95_low": float(low),
                        "ci95_high": float(high),
                        "bootstrap_n": n_boot,
                        "seed": seed,
                    }
                )
        correctness_ml = ml.predicted_label.to_numpy() == label
        correctness_gdl = gdl.predicted_label.to_numpy() == label
        n_ml_only = int((correctness_ml & ~correctness_gdl).sum())
        n_gdl_only = int((~correctness_ml & correctness_gdl).sum())
        discordant = n_ml_only + n_gdl_only
        mcnemar_p = (
            float(binomtest(min(n_ml_only, n_gdl_only), discordant, p=0.5).pvalue) if discordant else 1.0
        )
        overlap = pd.DataFrame(
            [
                {
                    "both_correct": int((correctness_ml & correctness_gdl).sum()),
                    "ml_only_correct": n_ml_only,
                    "gdl_only_correct": n_gdl_only,
                    "both_wrong": int((~correctness_ml & ~correctness_gdl).sum()),
                    "discordant": discordant,
                    "mcnemar_exact_p_exploratory": mcnemar_p,
                }
            ]
        )
        return pd.DataFrame(ci), overlap

    def disagreement_table(self) -> pd.DataFrame:
        ml, gdl = self.winner_predictions()
        shared = ml[
            ["sequence_id", "sequence", "label", "cluster_id", "predicted_label", "probability_positive"]
        ].rename(columns={"predicted_label": "ml_prediction", "probability_positive": "ml_probability"})
        other = gdl[["sequence_id", "predicted_label", "probability_positive"]].rename(
            columns={"predicted_label": "gdl_prediction", "probability_positive": "gdl_probability"}
        )
        shared = shared.merge(other, on="sequence_id", validate="one_to_one")
        shared["ml_correct"] = shared.ml_prediction.eq(shared.label)
        shared["gdl_correct"] = shared.gdl_prediction.eq(shared.label)
        shared["error_type"] = np.select(
            [
                shared.ml_correct & shared.gdl_correct,
                shared.ml_correct & ~shared.gdl_correct,
                ~shared.ml_correct & shared.gdl_correct,
            ],
            ["both_correct", "ml_only_correct", "gdl_only_correct"],
            default="both_wrong",
        )
        if self.structure is not None:
            shared = shared.merge(
                self.structure[["sequence_id", "mean_plddt", "length"]],
                on="sequence_id",
                validate="one_to_one",
            )
        return shared.sort_values(["error_type", "label", "sequence_id"]).reset_index(drop=True)

    def subgroup_table(self) -> pd.DataFrame:
        """Descriptive predeclared bins; do NOT choose model or tune threshold on test subsets."""
        if self.structure is None:
            return pd.DataFrame()
        winners = self.winner_rows()
        rows = []
        structural = self.structure[["sequence_id", "length", "mean_plddt", "label"]]
        for item in winners.itertuples(index=False):
            p = self.predictions[(item.family.lower(), item.representation)].merge(
                structural[["sequence_id", "length", "mean_plddt"]], on="sequence_id", validate="one_to_one"
            )
            p["length_bin"] = pd.cut(
                p.length, bins=[-np.inf, 20, 40, np.inf], labels=["<=20 aa", "21-40 aa", ">40 aa"]
            )
            p["plddt_bin"] = pd.cut(
                p.mean_plddt,
                bins=[-np.inf, 50, 70, 90, np.inf],
                labels=["<50", "50-<70", "70-<90", ">=90"],
                right=False,
            )
            for field in ("length_bin", "plddt_bin"):
                for key, piece in p.groupby(field, observed=True):
                    metr = score_frame(piece)
                    rows.append(
                        {
                            "family": item.family,
                            "subgroup_variable": field,
                            "subgroup": str(key),
                            "n": len(piece),
                            "positive": int(piece.label.sum()),
                            "negative": int(len(piece) - piece.label.sum()),
                            "mcc": metr["mcc"],
                            "balanced_accuracy": metr["balanced_accuracy"],
                            "accuracy": metr["accuracy"],
                            "auroc": metr["auroc"],
                            "recall": metr["recall"],
                            "specificity": metr["specificity"],
                        }
                    )
        return pd.DataFrame(rows)

    def structure_quality_table(self) -> pd.DataFrame:
        if self.structure is None:
            return pd.DataFrame()
        return self.structure.groupby(["split", "label"], as_index=False).agg(
            n=("sequence_id", "count"),
            mean_length=("length", "mean"),
            mean_plddt=("mean_plddt", "mean"),
            median_plddt=("mean_plddt", "median"),
        )

    def save_outputs(self, ci: pd.DataFrame, overlap: pd.DataFrame) -> dict:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        output = {
            "audit": self.audit,
            "all_selected_models_test": self.selected_table(),
            "selected_models_full": self.models,
            "global_winners": self.winner_rows(),
            "global_winner_bootstrap_ci": ci,
            "paired_error_overlap": overlap,
            "global_winner_predictions_paired": self.disagreement_table(),
            "subgroup_descriptive": self.subgroup_table(),
            "structure_quality": self.structure_quality_table(),
        }
        for name, frame in output.items():
            if not frame.empty:
                frame.to_csv(self.output_dir / f"{name}.csv", index=False)
        with (self.output_dir / "comparison_manifest.json").open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "analysis": "readonly_fixed_holdout_ML_vs_GDL",
                    "cohort_n": int(len(self.assignments)),
                    "test_n": int((self.assignments.split == "test").sum()),
                    "assignment_sha256": sha256(
                        self.root / "results_gpu/homology/splits/benchmark_assignments.csv"
                    ),
                    "model_selection": "validation-only; one winner per family and one selected model per representation",
                    "primary_comparison": "global ML winner versus global GDL winner chosen before test",
                    "ci": "paired label-stratified percentile bootstrap, 95%, exploratory",
                    "limitation": "single 124-example holdout; 27 positives; 1 seed; ESMFold-predicted structures",
                    "paths": {name: f"{name}.csv" for name in output if not output[name].empty},
                },
                f,
                indent=2,
            )
        return {name: self.output_dir / f"{name}.csv" for name in output if not output[name].empty}

    def _savefig(self, name, fig):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(self.output_dir / f"{name}.png", dpi=180, bbox_inches="tight")
        plt.show()
        plt.close(fig)

    def plot_selected_performance(self):
        s = self.models.sort_values(["family", "validation_rank"]).copy()
        labels = [f"{r.family} | {r.representation_name} ({r.algorithm})" for r in s.itertuples()]
        y = np.arange(len(s))
        fig, ax = plt.subplots(figsize=(11, 7))
        ax.plot(s.validation_mcc.to_numpy(), y, "o", label="Validation MCC")
        ax.plot(s.test_mcc.to_numpy(), y, "s", label="Test MCC")
        for i, r in enumerate(s.itertuples()):
            ax.plot([r.validation_mcc, r.test_mcc], [i, i], lw=1, alpha=0.4)
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.set_xlabel("MCC")
        ax.set_title("Selected pipelines: validation versus held-out test")
        ax.axvline(0, lw=0.6, ls="--")
        ax.legend()
        self._savefig("01_validation_vs_test_mcc", fig)

    def plot_selected_metrics(self):
        s = self.models.sort_values(["family", "validation_rank"]).copy()
        metrics = [
            "test_mcc",
            "test_macro_f1",
            "test_auroc",
            "test_average_precision",
            "test_balanced_accuracy",
            "test_recall",
            "test_specificity",
        ]
        names = [
            "MCC",
            "Macro-F1",
            "AUROC",
            "Average precision",
            "Balanced accuracy",
            "Recall",
            "Specificity",
        ]
        matrix = s[metrics].to_numpy(float)
        fig, ax = plt.subplots(figsize=(11, 7.3))
        im = ax.imshow(matrix, vmin=0, vmax=1, aspect="auto", cmap="viridis")
        ax.set_xticks(np.arange(len(metrics)), names, rotation=25, ha="right")
        ax.set_yticks(np.arange(len(s)), [f"{r.family} | {r.representation_name}" for r in s.itertuples()])
        for i in range(len(s)):
            for j in range(len(metrics)):
                v = matrix[i, j]
                ax.text(
                    j,
                    i,
                    f"{v:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if v < 0.53 else "black",
                )
        ax.set_title("Held-out test metrics (validation-selected pipelines)")
        fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
        self._savefig("02_selected_models_test_heatmap", fig)

    def plot_confusion_matrices(self):
        ml, gdl = self.winner_predictions()
        fig, axs = plt.subplots(1, 2, figsize=(9, 4))
        for ax, (f, p) in zip(axs, [("ML", ml), ("GDL", gdl)]):
            cm = confusion_matrix(p.label, p.predicted_label, labels=[0, 1])
            ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
            for (i, j), val in np.ndenumerate(cm):
                ax.text(
                    j,
                    i,
                    str(val),
                    ha="center",
                    va="center",
                    fontsize=13,
                    color="white" if val >= cm.max() * 0.55 else "black",
                )
            ax.set_xticks([0, 1], ["Negative", "Positive"])
            ax.set_yticks([0, 1], ["Negative", "Positive"])
            ax.set_xlabel("Predicted label")
            ax.set_ylabel("True label")
            ax.set_title(f"{f} global validation winner")
        self._savefig("03_global_winners_confusion", fig)

    def plot_roc_pr(self):
        ml, gdl = self.winner_predictions()
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
        for name, frame in [("ML", ml), ("GDL", gdl)]:
            y = frame.label.to_numpy()
            p = frame.probability_positive.to_numpy()
            fpr, tpr, _ = roc_curve(y, p)
            prec, rec, _ = precision_recall_curve(y, p)
            ax1.plot(fpr, tpr, label=f"{name} (AUROC={roc_auc_score(y, p):.3f})")
            ax2.step(rec, prec, where="post", label=f"{name} (AP={average_precision_score(y, p):.3f})")
        ax1.plot([0, 1], [0, 1], ls="--", lw=1, color="gray")
        ax2.axhline(ml.label.mean(), ls="--", color="gray", lw=1, label="Test prevalence")
        ax1.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC: global winners")
        ax2.set(xlabel="Recall", ylabel="Precision", title="Precision–recall: global winners")
        ax1.legend(fontsize=8)
        ax2.legend(fontsize=8)
        self._savefig("04_global_winners_roc_pr", fig)

    def plot_paired_probabilities(self):
        ml, gdl = self.winner_predictions()
        fig, ax = plt.subplots(figsize=(6, 5.5))
        for label, name in [(0, "Negative"), (1, "Positive")]:
            sub = ml.label.to_numpy() == label
            ax.scatter(
                ml.probability_positive.to_numpy()[sub],
                gdl.probability_positive.to_numpy()[sub],
                alpha=0.72,
                label=f"{name} (n={sub.sum()})",
            )
        ax.axvline(0.5, ls="--", lw=0.8, color="gray")
        ax.axhline(0.5, ls="--", lw=0.8, color="gray")
        ax.plot([0, 1], [0, 1], lw=0.8, color="gray")
        ax.set(
            xlabel="ML probability of antibacterial activity",
            ylabel="GDL probability of antibacterial activity",
            title="Paired predictions for the same 124 test peptides",
        )
        ax.legend()
        self._savefig("05_global_winners_probability_agreement", fig)

    def plot_structure_confidence(self):
        if self.structure is None:
            return
        te = self.structure[self.structure.split.eq("test")]
        fig, axs = plt.subplots(1, 2, figsize=(10, 4.5))
        by_label = [te[te.label.eq(i)].mean_plddt.to_numpy() for i in (0, 1)]
        axs[0].boxplot(by_label, tick_labels=["Negative", "Positive"], showfliers=False)
        axs[0].set(ylabel="Mean Cα pLDDT", title="ESMFold confidence by class (test)")
        lengths = [te[te.label.eq(i)].length.to_numpy() for i in (0, 1)]
        axs[1].boxplot(lengths, tick_labels=["Negative", "Positive"], showfliers=False)
        axs[1].set(ylabel="Sequence length (aa)", title="Peptide length by class (test)")
        self._savefig("06_structure_quality_diagnostic", fig)

    def plot_bootstrap_delta(self, ci):
        cols = ["mcc", "macro_f1", "auroc", "average_precision", "balanced_accuracy", "recall", "specificity"]
        d = ci[ci.estimand.eq("delta_ML_minus_GDL")].set_index("metric").loc[cols]
        y = np.arange(len(d))
        fig, ax = plt.subplots(figsize=(9, 4.5))
        center = d.estimate.to_numpy()
        ax.errorbar(
            center,
            y,
            xerr=[center - d.ci95_low.to_numpy(), d.ci95_high.to_numpy() - center],
            fmt="o",
            capsize=4,
        )
        ax.axvline(0, ls="--", lw=1, color="gray")
        ax.set_yticks(
            y, ["MCC", "Macro-F1", "AUROC", "Average precision", "Balanced accuracy", "Recall", "Specificity"]
        )
        ax.invert_yaxis()
        ax.set_xlabel("ML − GDL on identical test examples (95% paired bootstrap CI)")
        ax.set_title("Preselected global winners: paired performance differences")
        self._savefig("07_paired_bootstrap_deltas", fig)

    def plot_calibration(self):
        """Descriptive reliability curves; small-bin counts prevent overinterpretation."""
        ml, gdl = self.winner_predictions()
        fig, ax = plt.subplots(figsize=(7, 5))
        bins = np.linspace(0, 1, 6)
        for name, data in (("ML", ml), ("GDL", gdl)):
            p = data.probability_positive.to_numpy()
            y = data.label.to_numpy()
            inds = np.clip(np.digitize(p, bins) - 1, 0, len(bins) - 2)
            pred, actual = [], []
            for idx in range(len(bins) - 1):
                take = inds == idx
                if take.any():
                    pred.append(float(np.mean(p[take])))
                    actual.append(float(np.mean(y[take])))
            ax.plot(pred, actual, marker="o", label=f"{name} (Brier={brier_score_loss(y, p):.3f})")
        ax.plot([0, 1], [0, 1], ls="--", color="gray", lw=1)
        ax.set(
            xlim=(0, 1),
            ylim=(0, 1),
            xlabel="Mean predicted probability",
            ylabel="Observed positive fraction",
            title="Descriptive reliability (5 bins; small test set)",
        )
        ax.legend()
        self._savefig("08_global_winners_calibration", fig)

    def plot_error_overlap(self):
        shared = self.disagreement_table()
        categories = ["both_correct", "ml_only_correct", "gdl_only_correct", "both_wrong"]
        counts = shared.error_type.value_counts().reindex(categories, fill_value=0)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(np.arange(4), counts.to_numpy())
        ax.set_xticks(np.arange(4), ["Both correct", "Only ML correct", "Only GDL correct", "Both wrong"])
        for i, v in enumerate(counts):
            ax.text(i, v + 0.5, str(v), ha="center")
        ax.set(
            ylabel="Test peptides",
            ylim=(0, max(counts) * 1.15),
            title="Paired correctness of validation-selected winners",
        )
        self._savefig("09_global_winners_error_overlap", fig)

    def plot_all(self, ci):
        self.plot_selected_performance()
        self.plot_selected_metrics()
        self.plot_confusion_matrices()
        self.plot_roc_pr()
        self.plot_paired_probabilities()
        self.plot_structure_confidence()
        self.plot_bootstrap_delta(ci)
        self.plot_calibration()
        self.plot_error_overlap()

    def interpretation(self, ci: pd.DataFrame, overlap: pd.DataFrame) -> str:
        win = self.winner_rows().set_index("family")
        c = ci[ci.estimand == "delta_ML_minus_GDL"].set_index("metric")
        mc = c.loc["mcc"]
        au = c.loc["auroc"]
        best = self.models.sort_values("test_mcc", ascending=False).iloc[0]
        ov = overlap.iloc[0]
        return "\n".join(
            [
                "PRIMARY COMPARISON (validation-selected family winners)",
                f"ML: {win.loc['ML', 'representation_name']} × {win.loc['ML', 'algorithm']}; MCC={win.loc['ML', 'test_mcc']:.3f}, AUROC={win.loc['ML', 'test_auroc']:.3f}.",
                f"GDL: {win.loc['GDL', 'representation_name']} × {win.loc['GDL', 'algorithm']}; MCC={win.loc['GDL', 'test_mcc']:.3f}, AUROC={win.loc['GDL', 'test_auroc']:.3f}.",
                f"Paired test MCC difference (ML−GDL)={mc.estimate:+.3f}, 95% bootstrap CI [{mc.ci95_low:+.3f}, {mc.ci95_high:+.3f}].",
                f"Paired test AUROC difference (ML−GDL)={au.estimate:+.3f}, 95% bootstrap CI [{au.ci95_low:+.3f}, {au.ci95_high:+.3f}].",
                f"Error overlap: ML alone correct={ov.ml_only_correct}, GDL alone correct={ov.gdl_only_correct}, both wrong={ov.both_wrong}.",
                f"Best observed TEST MCC (descriptive, NOT a substitute for validation-selected winner): {best.family} {best.representation_name} × {best.algorithm}, MCC={best.test_mcc:.3f}.",
                "Interpretation: compare pipelines, not isolated sequence versus structure information. Both involve different algorithms and searches.",
                "Cautions: 1 fixed split and seed, 124 test samples (27 positive); 15 inspected pipelines; ESMFold-predicted structures and potential class-associated confidence; no causal claims or post-test reselection.",
            ]
        )
