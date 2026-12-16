"""Fixed-split representation-by-classifier benchmark for sequence datasets."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


class MLTrainingPipeline:
    """Train and evaluate classifiers using fixed dataset partitions."""

    @staticmethod
    def sha256(path: str | Path) -> str:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    @staticmethod
    def load_protocol(data_path: str | Path, homology_dir: str | Path) -> dict:
        directory = Path(homology_dir)
        metadata_file = directory / "homology_metadata.json"
        metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
        source_hash = MLTrainingPipeline.sha256(data_path)
        if metadata["source_sha256"] != source_hash:
            raise ValueError("Homology metadata and source dataset differ.")
        assignment_path = directory / "splits/benchmark_assignments.csv"
        assignment_hash = MLTrainingPipeline.sha256(assignment_path)
        if assignment_hash != metadata["files"]["benchmark_assignments"]["sha256"]:
            raise ValueError("Benchmark assignments differ from homology metadata.")
        assignments = pd.read_csv(assignment_path)
        required = {"sequence_id", "sequence", "label", "cluster_id", "split"}
        if not required.issubset(assignments.columns):
            raise ValueError(f"Benchmark split is missing {required - set(assignments.columns)}")
        if assignments["sequence_id"].duplicated().any() or assignments["sequence"].duplicated().any():
            raise ValueError("Duplicate sequences or sequence IDs in fixed partitions.")
        if assignments.isna().any().any() or set(assignments["label"]) != {0, 1}:
            raise ValueError("Invalid labels or missing assignment data.")
        if set(assignments["split"]) != {"train", "validation", "test"}:
            raise ValueError("Expected fixed train/validation/test partitions.")
        if (assignments.groupby("cluster_id")["split"].nunique() > 1).any():
            raise ValueError("Homology-cluster leakage across splits!")
        source = pd.read_csv(data_path)
        source_id = (
            "id" if "id" in source.columns else ("sequence_id" if "sequence_id" in source.columns else None)
        )
        source = source[["sequence", "label"] + ([source_id] if source_id else [])].copy()
        if source_id:
            if source[source_id].isna().any() or source[source_id].duplicated().any():
                raise ValueError("Missing or duplicate IDs in source dataset.")
            source = source.rename(columns={source_id: "source_sequence_id"})
        source["sequence"] = source["sequence"].astype(str).str.strip().str.upper()
        joined = assignments.merge(source, on="sequence", validate="one_to_one", suffixes=("", "_source"))
        if len(joined) != len(assignments) or not joined["label"].eq(joined["label_source"]).all():
            raise ValueError("Assignments do not match the source dataset.")
        if source_id and not joined["sequence_id"].eq(joined["source_sequence_id"]).all():
            raise ValueError("Assignment IDs do not match the source dataset.")
        for name, group in assignments.groupby("split"):
            if set(group["label"]) != {0, 1}:
                raise ValueError(f"Partition {name} has only one label.")
        return {
            "assignments": assignments,
            "metadata": metadata,
            "source_sha256": source_hash,
            "assignment_sha256": assignment_hash,
            "assignment_path": assignment_path,
        }

    @staticmethod
    def load_representation(
        name: str, file_path: str | Path, protocol: dict
    ) -> tuple[pd.DataFrame, list[str]]:
        """Load numerical features and align them with the fixed split by sequence ID."""
        path = Path(file_path)
        if path.suffix.lower() == ".parquet":
            frame = pd.read_parquet(path)
        elif path.suffix.lower() == ".csv":
            frame = pd.read_csv(path, dtype={"id": str, "sequence_id": str})
        else:
            raise ValueError(f"{name}: unsupported representation format: {path.suffix}")

        if frame.columns.duplicated().any():
            raise ValueError(f"{name}: duplicate column names.")
        if "id" in frame.columns:
            if "sequence_id" in frame.columns:
                if not frame["id"].equals(frame["sequence_id"]):
                    raise ValueError(f"{name}: inconsistent identifier columns.")
                frame = frame.drop(columns="id")
            else:
                frame = frame.rename(columns={"id": "sequence_id"})
        if "sequence_id" not in frame.columns:
            raise ValueError(f"{name}: missing id or sequence_id column.")
        if frame["sequence_id"].isna().any() or frame["sequence_id"].duplicated().any():
            raise ValueError(f"{name}: missing or duplicate sequence IDs.")

        assignments = protocol["assignments"]
        excluded = set(assignments.columns) | {
            "id",
            "sequence_id",
            "sequence",
            "label",
            "length",
            "cluster_id",
            "split",
            "representation_label",
        }
        columns = [c for c in frame.columns if c not in excluded]
        if not columns:
            raise ValueError(f"{name}: no numerical representation features found.")
        if any(not pd.api.types.is_numeric_dtype(frame[c]) for c in columns):
            raise ValueError(f"{name}: nonnumeric descriptor features detected.")

        missing = set(assignments["sequence_id"]) - set(frame["sequence_id"])
        if missing:
            raise ValueError(f"{name}: missing representations for {len(missing)} assigned sequences.")

        aligned = frame.set_index("sequence_id").loc[assignments["sequence_id"]]
        for field in ("sequence", "label"):
            if field in aligned.columns:
                actual = aligned[field].reset_index(drop=True)
                expected = assignments[field].reset_index(drop=True)
                if actual.isna().any() or not actual.eq(expected).all():
                    raise ValueError(f"{name}: {field} mismatch with benchmark assignments.")

        joined = assignments.merge(
            frame[["sequence_id", *columns]],
            on="sequence_id",
            how="left",
            validate="one_to_one",
        )
        joined[columns] = joined[columns].replace([np.inf, -np.inf], np.nan)
        return joined, columns

    @staticmethod
    def algorithm(name: str, seed: int, n_train: int):
        if name == "logistic_regression":
            estimator = LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000, random_state=seed)
            scaled = True
        elif name == "random_forest":
            estimator = RandomForestClassifier(
                n_estimators=200, class_weight="balanced", random_state=seed, n_jobs=-1
            )
            scaled = False
        elif name == "svm_rbf":
            estimator = SVC(C=1.0, kernel="rbf", probability=True, class_weight="balanced", random_state=seed)
            scaled = True
        elif name == "knn":
            estimator = KNeighborsClassifier(n_neighbors=min(5, n_train))
            scaled = True
        else:
            raise KeyError(f"Unknown algorithm: {name}")
        steps = [SimpleImputer(strategy="median", keep_empty_features=True)]
        if scaled:
            steps.append(StandardScaler())
        steps.append(estimator)
        return make_pipeline(*steps)

    @staticmethod
    def metric_definitions() -> dict:
        return {
            "positive_label": 1,
            "threshold": "Predicted positive when p(y=1) >= 0.50; fixed, not tuned on validation or test",
            "accuracy": "accuracy_score(y_true, y_pred)",
            "macro_f1": "f1_score(y_true, y_pred, average='macro', zero_division=0)",
            "mcc": "matthews_corrcoef(y_true, y_pred)",
            "auroc": "roc_auc_score(y_true, p_positive)",
            "balanced_accuracy": "balanced_accuracy_score(y_true, y_pred)",
            "f1": "f1_score(y_true, y_pred, average='binary', zero_division=0)",
            "precision": "precision_score(y_true, y_pred, zero_division=0)",
            "recall": "recall_score(y_true, y_pred, zero_division=0)",
            "average_precision": "average_precision_score(y_true, p_positive); original PR-AUC convention",
            "pr_auc": "Same as average_precision, not trapezoidal integral",
            "pr_auc_trapezoidal": "auc(recall, precision) from precision_recall_curve",
            "roc_auc": "Same as auroc",
            "specificity": "TN/(TN+FP)",
            "npv": "TN/(TN+FN), zero division returns 0",
            "f1_weighted": "f1_score(y_true, y_pred, average='weighted', zero_division=0)",
            "tn_fp_fn_tp": "confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()",
        }

    @staticmethod
    def score(y_true, probabilities, *, threshold: float = 0.5) -> dict:
        y = np.asarray(y_true, dtype=int)
        scores = np.asarray(probabilities, dtype=float)
        if len(y) != len(scores) or set(y) != {0, 1}:
            raise ValueError("Each split must contain both binary labels.")
        if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
            raise ValueError("Invalid class probabilities.")
        pred = (scores >= threshold).astype(int)
        tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, pred, labels=[0, 1]).ravel())
        precision_curve, recall_curve, _ = precision_recall_curve(y, scores)
        ap = float(average_precision_score(y, scores))
        auroc = float(roc_auc_score(y, scores))
        return {
            "n": int(len(y)),
            "positives": int(y.sum()),
            "negative_examples": int(len(y) - y.sum()),
            "accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "mcc": float(matthews_corrcoef(y, pred)),
            "auroc": auroc,
            "roc_auc": auroc,
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "pr_auc": ap,
            "average_precision": ap,
            "pr_auc_trapezoidal": float(auc(recall_curve, precision_curve)),
            "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
            "npv": float(tn / (tn + fn)) if tn + fn else 0.0,
            "f1_weighted": float(f1_score(y, pred, average="weighted", zero_division=0)),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        }

    @staticmethod
    def _probability_positive(model, frame: pd.DataFrame, features: list[str]) -> np.ndarray:
        classes = np.asarray(model.classes_)
        if set(classes.tolist()) != {0, 1}:
            raise RuntimeError(f"Unexpected classifier classes: {classes}")
        pos_index = int(np.flatnonzero(classes == 1)[0])
        scores = model.predict_proba(frame[features].to_numpy(dtype=float))[:, pos_index]
        return np.asarray(scores, dtype=float)

    @staticmethod
    def _prediction_table(frame: pd.DataFrame, scores: np.ndarray, threshold: float) -> pd.DataFrame:
        output = frame[["sequence_id", "sequence", "label", "cluster_id", "split"]].copy()
        output["probability_positive"] = scores
        output["predicted_label"] = (scores >= threshold).astype(int)
        return output

    @staticmethod
    def _json_dump(path: Path, document: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
        )

    @staticmethod
    def preflight_representations(
        protocol: dict, representation_files: dict[str, str | Path]
    ) -> dict[str, dict]:
        """Validate ALL representation inputs before fitting any classifier."""
        if not representation_files:
            raise ValueError("No representation files were configured.")
        data = {}
        for name, file in representation_files.items():
            path = Path(file)
            if not path.is_file():
                raise FileNotFoundError(f"Missing representation {name}: {path}")
            frame, features = MLTrainingPipeline.load_representation(name, path, protocol)
            if (
                frame["split"].value_counts().to_dict()
                != protocol["assignments"]["split"].value_counts().to_dict()
            ):
                raise RuntimeError(f"{name}: unexpected split counts.")
            for split_name in ("train", "validation", "test"):
                current = frame.loc[frame["split"].eq(split_name)]
                expected = protocol["assignments"].loc[protocol["assignments"]["split"].eq(split_name)]
                if set(current["sequence_id"]) != set(expected["sequence_id"]):
                    raise RuntimeError(f"{name}: assignment mismatch for {split_name}.")
            data[name] = {
                "frame": frame,
                "features": features,
                "path": path,
                "sha256": MLTrainingPipeline.sha256(path),
            }
        return data

    @staticmethod
    def train_candidates(
        protocol: dict,
        representation_files: dict[str, str | Path],
        output_dir: str | Path,
        *,
        algorithms: tuple[str, ...] = ("logistic_regression", "random_forest", "svm_rbf", "knn"),
        seed: int = 42,
        threshold: float = 0.50,
    ) -> tuple[pd.DataFrame, dict]:
        """Fit on TRAIN, evaluate on TRAIN and VALIDATION only. Test labels/scores are not used."""
        if len(set(algorithms)) != len(algorithms) or not algorithms or not 0 <= threshold <= 1:
            raise ValueError("Invalid algorithm list or decision threshold.")
        output_dir = Path(output_dir)
        # A previously inspected holdout cannot be made unseen by rerunning training.
        existing = [
            name
            for name in (
                "training_metadata.json",
                "selected_models.csv",
                "test_metrics_selected.csv",
                "benchmark_metrics.csv",
            )
            if (output_dir / name).exists()
        ]
        if existing:
            raise FileExistsError(
                f"Experiment output already exists ({existing}). Reuse it or select a NEW output "
                "directory. Never overwrite an experiment after viewing the fixed test results."
            )
        for folder in ("models", "metrics", "predictions"):
            (output_dir / folder).mkdir(parents=True, exist_ok=True)
        representations = MLTrainingPipeline.preflight_representations(protocol, representation_files)
        records = []
        for representation, item in representations.items():
            frame, features = item["frame"], item["features"]
            train = frame.loc[frame["split"].eq("train")].copy()
            validation = frame.loc[frame["split"].eq("validation")].copy()
            print(
                f"{representation}: {len(features)} features, {len(train)} train, {len(validation)} validation"
            )
            for algorithm in algorithms:
                run_id = f"{representation}__{algorithm}"
                model = MLTrainingPipeline.algorithm(algorithm, seed, len(train))
                model.fit(train[features].to_numpy(dtype=float), train["label"].to_numpy(dtype=int))
                joblib.dump(model, output_dir / "models" / f"{run_id}.joblib")
                metrics = {}
                prediction_frames = []
                for split_name, piece in (("train", train), ("validation", validation)):
                    scores = MLTrainingPipeline._probability_positive(model, piece, features)
                    metrics[split_name] = MLTrainingPipeline.score(
                        piece["label"].to_numpy(dtype=int), scores, threshold=threshold
                    )
                    predictions = MLTrainingPipeline._prediction_table(piece, scores, threshold)
                    prediction_frames.append(predictions)
                    records.append(
                        {
                            "representation": representation,
                            "algorithm": algorithm,
                            "split": split_name,
                            **metrics[split_name],
                        }
                    )
                pd.concat(prediction_frames, ignore_index=True).to_csv(
                    output_dir / "predictions" / f"{run_id}.csv", index=False
                )
                MLTrainingPipeline._json_dump(
                    output_dir / "metrics" / f"{run_id}.json",
                    {
                        "representation": representation,
                        "algorithm": algorithm,
                        "n_features": len(features),
                        "seed": seed,
                        "threshold": threshold,
                        "source_sha256": protocol["source_sha256"],
                        "assignment_sha256": protocol["assignment_sha256"],
                        "representation_sha256": item["sha256"],
                        "metrics": metrics,
                        "metric_definitions": MLTrainingPipeline.metric_definitions(),
                        "test_evaluated": False,
                        "sklearn_version": sklearn.__version__,
                    },
                )
                print(
                    f"  {algorithm}: VALIDATION MCC={metrics['validation']['mcc']:.3f}, "
                    f"Macro-F1={metrics['validation']['macro_f1']:.3f}, "
                    f"AUROC={metrics['validation']['auroc']:.3f}"
                )
        all_scores = pd.DataFrame(records)
        for field, public in (
            ("accuracy", "Accuracy"),
            ("macro_f1", "Macro-F1"),
            ("mcc", "MCC"),
            ("auroc", "AUROC"),
        ):
            all_scores[public] = all_scores[field]
        all_scores.to_csv(output_dir / "validation_metrics.csv", index=False)
        metadata = {
            "protocol": "representation_by_algorithm_fixed_holdout_v2",
            "stage": "candidates_trained_and_validation_scored",
            "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source_sha256": protocol["source_sha256"],
            "train_validation_test_assignment_sha256": protocol["assignment_sha256"],
            "homology_metadata_sha256": MLTrainingPipeline.sha256(
                Path(protocol["assignment_path"]).parent.parent / "homology_metadata.json"
            ),
            "algorithms": list(algorithms),
            "representations": {
                k: {"path": str(item["path"]), "sha256": item["sha256"], "n_features": len(item["features"])}
                for k, item in representations.items()
            },
            "n_candidate_models": len(representations) * len(algorithms),
            "seed": seed,
            "classification_threshold": threshold,
            "primary_selection_metric": "validation_mcc",
            "selection_tiebreakers": ["validation_macro_f1", "validation_auroc", "algorithm_name"],
            "metric_definitions": MLTrainingPipeline.metric_definitions(),
            "model_selection": "Best algorithm selected independently for each representation using validation only; "
            "global ML winner also determined using validation only.",
            "test_policy": "No test metrics or probabilities are calculated until selection is persisted.",
            "comparison_policy": "ML and GDL must use the identical benchmark_assignments.csv. "
            "If structural coverage is incomplete, compare on the same held-out sequence IDs.",
            "split_file": str(protocol["assignment_path"]),
        }
        MLTrainingPipeline._json_dump(output_dir / "training_metadata.json", metadata)
        return all_scores, metadata

    @staticmethod
    def select_by_validation(scores: pd.DataFrame, output_dir: str | Path) -> pd.DataFrame:
        """Save one algorithm per representation, ranked solely by validation metrics."""
        path = Path(output_dir)
        if (path / "selected_models.csv").exists():
            raise FileExistsError(
                "Models were already selected. Do not change the selection after looking at test results."
            )
        state = json.loads((path / "training_metadata.json").read_text(encoding="utf-8"))
        if state.get("stage") != "candidates_trained_and_validation_scored":
            raise RuntimeError("Expected completed candidate training before validation selection.")
        val = scores.loc[scores["split"].eq("validation")].copy()
        if val.empty or val.duplicated(["representation", "algorithm"]).any():
            raise ValueError("Missing or duplicated validation runs.")
        if val[["mcc", "macro_f1", "auroc"]].isna().any().any():
            raise ValueError("Selection metrics contain missing values.")
        val = val.sort_values(
            ["representation", "mcc", "macro_f1", "auroc", "algorithm"],
            ascending=[True, False, False, False, True],
            kind="mergesort",
        )
        selected = val.drop_duplicates("representation", keep="first").copy()
        selected = selected.sort_values(
            ["mcc", "macro_f1", "auroc", "representation", "algorithm"],
            ascending=[False, False, False, True, True],
            kind="mergesort",
        ).reset_index(drop=True)
        selected.insert(0, "validation_rank", np.arange(1, len(selected) + 1))
        selected["is_global_ml_winner"] = selected["validation_rank"].eq(1)
        cols = [
            "validation_rank",
            "representation",
            "algorithm",
            "mcc",
            "macro_f1",
            "auroc",
            "accuracy",
            "balanced_accuracy",
            "average_precision",
            "is_global_ml_winner",
        ]
        result = selected[cols].rename(
            columns={
                "mcc": "validation_mcc",
                "macro_f1": "validation_macro_f1",
                "auroc": "validation_auroc",
                "accuracy": "validation_accuracy",
                "balanced_accuracy": "validation_balanced_accuracy",
                "average_precision": "validation_average_precision",
            }
        )
        result.to_csv(path / "selected_models.csv", index=False)
        metadata_path = path / "training_metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["stage"] = "selected_by_validation_no_test_used"
        metadata["selected_models_sha256"] = MLTrainingPipeline.sha256(path / "selected_models.csv")
        metadata["validation_metrics_sha256"] = MLTrainingPipeline.sha256(path / "validation_metrics.csv")
        metadata["selected_model_sha256"] = {
            f"{r.representation}__{r.algorithm}": MLTrainingPipeline.sha256(
                path / "models" / f"{r.representation}__{r.algorithm}.joblib"
            )
            for r in result.itertuples(index=False)
        }
        metadata["global_ml_winner"] = result.loc[0, ["representation", "algorithm"]].to_dict()
        MLTrainingPipeline._json_dump(metadata_path, metadata)
        return result

    @staticmethod
    def evaluate_selected(
        protocol: dict,
        representation_files: dict[str, str | Path],
        output_dir: str | Path,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Only after selection is persisted, evaluate each selected model once on TEST."""
        out = Path(output_dir)
        training_file = out / "training_metadata.json"
        metadata = json.loads(training_file.read_text(encoding="utf-8"))
        chosen_path = out / "selected_models.csv"
        if not chosen_path.is_file() or MLTrainingPipeline.sha256(chosen_path) != metadata.get(
            "selected_models_sha256"
        ):
            raise RuntimeError("Persist and verify validation-based selection before evaluating test.")
        if (out / "test_metrics_selected.csv").exists() or (out / "benchmark_metrics.csv").exists():
            raise RuntimeError("This output directory already contains test results; test is locked.")
        if MLTrainingPipeline.sha256(out / "validation_metrics.csv") != metadata.get(
            "validation_metrics_sha256"
        ):
            raise RuntimeError("Validation results changed after model selection.")
        if protocol["assignment_sha256"] != metadata["train_validation_test_assignment_sha256"]:
            raise RuntimeError("Shared partitions have changed since training.")
        if protocol["source_sha256"] != metadata["source_sha256"]:
            raise RuntimeError("Source dataset has changed since training.")
        if metadata.get("stage") not in ("selected_by_validation_no_test_used",):
            raise RuntimeError(
                "Test was already evaluated or selection stage is invalid; do not retune against test."
            )
        chosen = pd.read_csv(chosen_path)
        if chosen["representation"].duplicated().any() or chosen.empty:
            raise ValueError("Invalid per-representation selection.")
        configured = metadata["representations"]
        if set(chosen["representation"]) != set(configured):
            raise RuntimeError("Selection does not cover each representation exactly once.")
        if set(representation_files) != set(configured):
            raise RuntimeError("Representation set changed since selection.")
        all_scores = pd.read_csv(out / "validation_metrics.csv")
        for item in chosen.itertuples(index=False):
            run_id = f"{item.representation}__{item.algorithm}"
            model_path = out / "models" / f"{run_id}.joblib"
            if MLTrainingPipeline.sha256(model_path) != metadata["selected_model_sha256"].get(run_id):
                raise RuntimeError(f"Selected classifier changed after validation: {run_id}")
            existing_predictions = pd.read_csv(out / "predictions" / f"{run_id}.csv")
            if "test" in set(existing_predictions["split"]):
                raise RuntimeError("Some test predictions already exist; refuse repeated holdout evaluation.")
        # Evaluate the held-out partition only after validation-based selection.
        test_rows = []
        for row in chosen.itertuples(index=False):
            name, algo = row.representation, row.algorithm
            rep_path = Path(representation_files[name])
            if MLTrainingPipeline.sha256(rep_path) != configured[name]["sha256"]:
                raise RuntimeError(f"Representation file changed since training: {name}")
            frame, features = MLTrainingPipeline.load_representation(name, rep_path, protocol)
            if len(features) != configured[name]["n_features"]:
                raise RuntimeError("Representation feature count changed.")
            test = frame.loc[frame["split"].eq("test")].copy()
            model = joblib.load(out / "models" / f"{name}__{algo}.joblib")
            scores = MLTrainingPipeline._probability_positive(model, test, features)
            metric = MLTrainingPipeline.score(
                test["label"].to_numpy(dtype=int),
                scores,
                threshold=float(metadata["classification_threshold"]),
            )
            prediction_path = out / "predictions" / f"{name}__{algo}.csv"
            old_predictions = pd.read_csv(prediction_path)
            if "test" in set(old_predictions["split"]):
                raise RuntimeError("Test predictions already saved, refusing to overwrite.")
            current_predictions = MLTrainingPipeline._prediction_table(
                test, scores, float(metadata["classification_threshold"])
            )
            pd.concat([old_predictions, current_predictions], ignore_index=True).to_csv(
                prediction_path, index=False
            )
            metrics_path = out / "metrics" / f"{name}__{algo}.json"
            doc = json.loads(metrics_path.read_text(encoding="utf-8"))
            if doc["assignment_sha256"] != protocol["assignment_sha256"]:
                raise RuntimeError("Candidate metrics do not match benchmark assignments.")
            doc["metrics"]["test"] = metric
            doc["test_evaluated"] = True
            doc["selected_by_validation"] = True
            MLTrainingPipeline._json_dump(metrics_path, doc)
            test_rows.append({"representation": name, "algorithm": algo, "split": "test", **metric})
            print(
                f"TEST (selected): {name} × {algo}: MCC={metric['mcc']:.3f}, "
                f"Macro-F1={metric['macro_f1']:.3f}, AUROC={metric['auroc']:.3f}"
            )
        test_results = pd.DataFrame(test_rows)
        for field, public in (
            ("accuracy", "Accuracy"),
            ("macro_f1", "Macro-F1"),
            ("mcc", "MCC"),
            ("auroc", "AUROC"),
        ):
            test_results[public] = test_results[field]
        test_results.to_csv(out / "test_metrics_selected.csv", index=False)
        complete = pd.concat([all_scores, test_results], ignore_index=True)
        complete.to_csv(out / "benchmark_metrics.csv", index=False)
        metadata["stage"] = "test_evaluated_locked"
        metadata["test_evaluated_for"] = [
            {"representation": row.representation, "algorithm": row.algorithm}
            for row in chosen.itertuples(index=False)
        ]
        metadata["selection_was_based_on"] = "validation_metrics.csv only"
        metadata["locked_test_note"] = (
            "Test metrics must not be used to choose/tune models or ranking criteria."
        )
        MLTrainingPipeline._json_dump(training_file, metadata)
        return test_results, complete
