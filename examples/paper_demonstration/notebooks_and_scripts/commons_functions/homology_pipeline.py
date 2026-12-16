"""MMseqs2 clustering, redundancy reduction, and one shared fixed split."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


class HomologySplitPipeline:
    """Stateless helpers for notebook 09; assignments are reusable by ML and GDL."""

    @staticmethod
    def checksum(path: str | Path) -> str:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    @staticmethod
    def sequence_id(sequence: str) -> str:
        return "seq_" + hashlib.sha256(sequence.encode("ascii")).hexdigest()[:16]

    @staticmethod
    def mmseqs_version() -> str:
        if shutil.which("mmseqs") is None:
            raise RuntimeError("Install MMseqs2 and ensure that 'mmseqs' is in PATH.")
        completed = subprocess.run(["mmseqs", "version"], capture_output=True, text=True, check=True)
        return (completed.stdout or completed.stderr).strip()

    @staticmethod
    def load_sequences(data_path: str | Path) -> tuple[pd.DataFrame, str]:
        path = Path(data_path)
        df = pd.read_csv(path)
        if not {"sequence", "label"}.issubset(df.columns):
            raise ValueError("Input must contain sequence and label.")
        df["sequence"] = df["sequence"].astype("string").str.strip().str.upper()
        if (
            df["sequence"].isna().any()
            or not df["sequence"].str.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]+", na=False).all()
        ):
            raise ValueError("Missing or noncanonical sequences detected.")
        if df["sequence"].duplicated().any():
            raise ValueError("Duplicate peptide sequences detected.")
        if df["label"].isna().any() or not df["label"].isin([0, 1]).all():
            raise ValueError("Labels must be binary 0/1.")
        df["label"] = df["label"].astype(int)
        df["sequence_id"] = df["sequence"].map(HomologySplitPipeline.sequence_id)
        if df["sequence_id"].duplicated().any():
            raise ValueError("SHA-256 short ID collision detected.")
        df["length"] = df["sequence"].str.len().astype(int)
        return df[["sequence_id", "sequence", "label", "length"]].copy(), HomologySplitPipeline.checksum(path)

    @staticmethod
    def write_fasta(df: pd.DataFrame, output_dir: str | Path) -> Path:
        path = Path(output_dir) / "all_sequences.fasta"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for row in df.itertuples(index=False):
                handle.write(f">{row.sequence_id}\n{row.sequence}\n")
        return path

    @staticmethod
    def cluster_sequences(
        df: pd.DataFrame,
        fasta: str | Path,
        output_dir: str | Path,
        *,
        identity: float = 0.70,
        coverage: float = 0.80,
        cluster_mode: int = 1,
        coverage_mode: int = 0,
        alignment_mode: int = 3,
        evalue: float = 1.0,
        sensitivity: float = 7.5,
        threads: int = 4,
        source_sha256: str,
        mmseqs_version: str,
    ) -> tuple[pd.DataFrame, dict]:
        if not (0 < identity <= 1 and 0 < coverage <= 1):
            raise ValueError("Identity/coverage must be in (0, 1].")
        if cluster_mode != 1:
            raise ValueError("This fixed benchmark protocol requires connected components (cluster-mode 1).")
        output_dir = Path(output_dir)
        subdir = output_dir / "mmseqs_clusters"
        subdir.mkdir(parents=True, exist_ok=True)
        prefix = subdir / "id70_connected"
        tsv = Path(str(prefix) + "_cluster.tsv")
        config_file = subdir / "id70_connected_command.json"
        command = [
            "mmseqs",
            "easy-cluster",
            str(Path(fasta).resolve()),
            str(prefix.resolve()),
            str((subdir / "tmp_id70_connected").resolve()),
            "--min-seq-id",
            str(identity),
            "-c",
            str(coverage),
            "--cov-mode",
            str(coverage_mode),
            "--cluster-mode",
            str(cluster_mode),
            "--alignment-mode",
            str(alignment_mode),
            "-e",
            str(evalue),
            "-s",
            str(sensitivity),
            "--threads",
            str(threads),
        ]
        config = {
            "command": command,
            "source_sha256": source_sha256,
            "mmseqs_version": mmseqs_version,
            "identity": identity,
            "coverage": coverage,
            "cluster_mode": cluster_mode,
            "coverage_mode": coverage_mode,
            "alignment_mode": alignment_mode,
            "evalue": evalue,
            "sensitivity": sensitivity,
            "threads": threads,
        }
        if tsv.exists() and config_file.exists():
            if json.loads(config_file.read_text()) != config:
                raise RuntimeError(
                    "Existing MMseqs2 results differ in source/configuration; use a clean output directory."
                )
            print("Reusing verified MMseqs2 id70_connected clustering")
        else:
            if tsv.exists() or config_file.exists():
                raise RuntimeError("Incomplete clustering artifacts detected; inspect before rerunning.")
            subprocess.run(command, check=True)
            if not tsv.is_file():
                raise FileNotFoundError(f"MMseqs2 output not found: {tsv}")
            config_file.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

        assignments = pd.read_csv(
            tsv, sep="\t", header=None, dtype=str, names=["representative_id", "sequence_id"]
        )
        if assignments["sequence_id"].isna().any() or assignments["sequence_id"].duplicated().any():
            raise ValueError("Invalid MMseqs2 sequence assignments.")
        if set(assignments["sequence_id"]) != set(df["sequence_id"]):
            raise ValueError("MMseqs2 assignments are incomplete or include unknown sequences.")
        if not set(assignments["representative_id"]).issubset(set(df["sequence_id"])):
            raise ValueError("Unknown MMseqs2 cluster representative IDs.")
        if (assignments.groupby("representative_id")["sequence_id"].size() < 1).any():
            raise ValueError("Empty cluster.")
        cluster_table = df.merge(assignments, on="sequence_id", validate="one_to_one")
        cluster_table = cluster_table.rename(columns={"representative_id": "cluster_id"})
        if not set(cluster_table["cluster_id"]).issubset(set(cluster_table["sequence_id"])):
            raise ValueError("Representative must occur in its assignment table.")
        for cluster_id, rows in cluster_table.groupby("cluster_id"):
            if cluster_id not in set(rows["sequence_id"]):
                raise ValueError(f"Representative {cluster_id} not assigned to its own cluster.")
        cluster_table["is_representative"] = cluster_table["sequence_id"].eq(cluster_table["cluster_id"])
        cluster_table.to_csv(subdir / "id70_connected_assignments.csv", index=False)
        return cluster_table, config

    @staticmethod
    def select_representatives(
        cluster_table: pd.DataFrame, output_dir: str | Path
    ) -> tuple[pd.DataFrame, dict]:
        """One genuine MMseqs2 representative per cluster; document mixed-label clusters."""
        purity = cluster_table.groupby("cluster_id")["label"].nunique()
        mixed = set(purity[purity > 1].index)
        reduced = cluster_table.loc[cluster_table["is_representative"]].copy()
        if reduced["cluster_id"].duplicated().any() or len(reduced) != cluster_table["cluster_id"].nunique():
            raise RuntimeError("Expected exactly one representative per cluster.")
        reduced = reduced[["sequence_id", "sequence", "label", "length", "cluster_id"]]
        reduced.sort_values("sequence_id").to_csv(Path(output_dir) / "reduced_dataset_70.csv", index=False)
        info = {
            "policy": "one MMseqs2-selected representative per connected-component cluster",
            "n_original": int(len(cluster_table)),
            "n_representatives": int(len(reduced)),
            "n_removed": int(len(cluster_table) - len(reduced)),
            "n_mixed_label_clusters": int(len(mixed)),
            "mixed_label_cluster_ids": sorted(mixed),
            "label_counts_original": {
                str(k): int(v) for k, v in cluster_table["label"].value_counts().items()
            },
            "label_counts_representatives": {
                str(k): int(v) for k, v in reduced["label"].value_counts().items()
            },
        }
        return reduced.reset_index(drop=True), info

    @staticmethod
    def generate_fixed_split(
        cluster_table: pd.DataFrame,
        reduced: pd.DataFrame,
        output_dir: str | Path,
        *,
        seed: int = 42,
        n_candidates: int = 400,
        target_fractions: dict[str, float] | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
        """Split all groups, then map retained representatives to the same split."""
        target = target_fractions or {"train": 0.70, "validation": 0.10, "test": 0.20}
        if set(target) != {"train", "validation", "test"} or abs(sum(target.values()) - 1) > 1e-9:
            raise ValueError("Expected train/validation/test fractions summing to 1.")
        if n_candidates < 1:
            raise ValueError("n_candidates must be positive.")
        full = cluster_table.copy().reset_index(drop=True)
        all_groups = full["cluster_id"].to_numpy()
        labels = full["label"].to_numpy()
        if full["cluster_id"].nunique() < 3:
            raise ValueError("Not enough clusters for three disjoint partitions.")
        rep_mask = full["is_representative"].to_numpy()
        splits = ("train", "validation", "test")
        best = None
        best_score = float("inf")
        for iteration in range(n_candidates):
            try:
                outer = GroupShuffleSplit(n_splits=1, test_size=target["test"], random_state=seed + iteration)
                rest_idx, test_idx = next(outer.split(full, labels, all_groups))
                validation_fraction = target["validation"] / (target["train"] + target["validation"])
                inner = GroupShuffleSplit(
                    n_splits=1, test_size=validation_fraction, random_state=seed + n_candidates + iteration
                )
                train_relative, val_relative = next(
                    inner.split(full.iloc[rest_idx], labels[rest_idx], all_groups[rest_idx])
                )
            except ValueError:
                continue
            indices = {
                "train": rest_idx[train_relative],
                "validation": rest_idx[val_relative],
                "test": test_idx,
            }
            # Each split must contain both labels in the benchmark representatives.
            if any(len(idx) == 0 or set(labels[idx][rep_mask[idx]]) != {0, 1} for idx in indices.values()):
                continue
            nfull, nrep = len(full), int(rep_mask.sum())
            score = 0.0
            for name, idx in indices.items():
                subset = labels[idx]
                rep_subset = labels[idx][rep_mask[idx]]
                score += abs(len(idx) / nfull - target[name])
                score += abs(len(rep_subset) / nrep - target[name])
                score += 0.5 * abs(subset.mean() - labels.mean())
                score += 0.5 * abs(rep_subset.mean() - labels[rep_mask].mean())
            if score < best_score:
                best = indices
                best_score = score
        if best is None:
            raise RuntimeError(
                "No group-disjoint split with both classes in every benchmark partition; inspect clusters."
            )
        labels_split = np.empty(len(full), dtype=object)
        for name, idx in best.items():
            labels_split[idx] = name
        full["split"] = labels_split
        if full.groupby("cluster_id")["split"].nunique().max() != 1:
            raise RuntimeError("Detected homology-cluster leakage across partitions.")
        benchmark = full.loc[full["is_representative"]].copy()
        if set(benchmark["sequence_id"]) != set(reduced["sequence_id"]):
            raise RuntimeError("Benchmark and reduced set disagree.")
        full = full.sort_values("sequence_id").reset_index(drop=True)
        benchmark = benchmark.sort_values("sequence_id").reset_index(drop=True)
        fields = ["sequence_id", "sequence", "label", "length", "cluster_id", "split"]
        split_dir = Path(output_dir) / "splits"
        split_dir.mkdir(parents=True, exist_ok=True)
        full[fields].to_csv(split_dir / "all_assignments.csv", index=False)
        benchmark[fields].to_csv(split_dir / "benchmark_assignments.csv", index=False)
        summary = {
            "target_fractions": target,
            "seed": seed,
            "n_candidates": n_candidates,
            "selection_score": float(best_score),
            "partitions": {},
        }
        for name in splits:
            frame = benchmark.loc[benchmark["split"].eq(name), fields]
            frame.to_csv(split_dir / f"{name}.csv", index=False)
            summary["partitions"][name] = {
                "n_benchmark": int(len(frame)),
                "n_full": int(full["split"].eq(name).sum()),
                "n_positive": int(frame["label"].sum()),
                "n_negative": int(len(frame) - frame["label"].sum()),
                "n_clusters": int(frame["cluster_id"].nunique()),
                "fraction_benchmark": float(len(frame) / len(benchmark)),
            }
        pd.DataFrame([{"split": k, **v} for k, v in summary["partitions"].items()]).to_csv(
            Path(output_dir) / "split_summary.csv", index=False
        )
        return full[fields], benchmark[fields], summary

    @staticmethod
    def write_metadata(
        data_path: str | Path,
        output_dir: str | Path,
        *,
        mmseqs_version: str,
        cluster_config: dict,
        reduction: dict,
        split_report: dict,
    ) -> dict:
        output_dir = Path(output_dir)
        files = {
            "source": Path(data_path),
            "full_assignments": output_dir / "splits/all_assignments.csv",
            "benchmark_assignments": output_dir / "splits/benchmark_assignments.csv",
            "reduced_dataset": output_dir / "reduced_dataset_70.csv",
            "split_summary": output_dir / "split_summary.csv",
            "cluster_assignments": output_dir / "mmseqs_clusters/id70_connected_assignments.csv",
        }
        info = {
            "protocol": "fixed_homology_aware_holdout_v1",
            "source_sha256": HomologySplitPipeline.checksum(files["source"]),
            "mmseqs_version": mmseqs_version,
            "clustering": {
                **{
                    k: v
                    for k, v in cluster_config.items()
                    if k not in {"command", "source_sha256", "mmseqs_version"}
                },
                "command": cluster_config["command"],
                "algorithm": "connected_components",
                "limitation": "Clusters only reflect similarity edges detected with these MMseqs2 settings; no absolute guarantee of zero homologs.",
            },
            "reduction": reduction,
            "splitting": {
                **split_report,
                "method": "GroupShuffleSplit with multiple fixed-seed candidates; hold out intact clusters",
                "test_evaluation": "fixed held-out test; no cross-validation",
                "validation_usage": "model selection and diagnostics only, never fitting preprocessing on validation/test",
                "split_policy": "assign all original sequences to groups; retain the same assignments for one representative per cluster",
            },
            "files": {
                name: {
                    "path": os.path.relpath(path.resolve(), output_dir.resolve()),
                    "sha256": HomologySplitPipeline.checksum(path),
                }
                for name, path in files.items()
            },
            "reuse_instruction": "Both ML and GDL must load splits/benchmark_assignments.csv unchanged and join by sequence_id or sequence, never by row index.",
        }
        path = output_dir / "homology_metadata.json"
        path.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return info
