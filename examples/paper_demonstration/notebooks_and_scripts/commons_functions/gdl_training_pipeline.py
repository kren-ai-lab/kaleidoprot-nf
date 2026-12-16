"""Reproducible fixed-holdout benchmark for ERIS structural representations.

Notebook 11 orchestrates this module. ML and GDL reuse the same homology-aware
benchmark_assignments.csv; candidate checkpoints, selections, and test artifacts
are immutable within an experiment directory.
"""

from __future__ import annotations

import copy
import gc
import hashlib
import json
import random
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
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
from torch import nn
from torch.utils.data import DataLoader as TorchDataLoader
from torch.utils.data import Dataset
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader as PyGDataLoader
from torch_geometric.nn import (
    GATConv,
    GCNConv,
    GINConv,
    GINEConv,
    global_max_pool,
    global_mean_pool,
)

warnings.filterwarnings("ignore")

GRAPH_REPRESENTATIONS = (
    "atom_knn_graph",
    "residue_knn_graph",
    "residue_contact_graph",
)
POINT_REPRESENTATIONS = ("atom_point_cloud", "residue_point_cloud")
MATRIX_REPRESENTATIONS = (
    "residue_distogram",
    "residue_distogram_bins",
    "residue_contact_map",
    "residue_contact_map_bins",
)
VOXEL_REPRESENTATIONS = ("residue_voxel_grid",)
REPRESENTATIONS = (
    GRAPH_REPRESENTATIONS + POINT_REPRESENTATIONS + MATRIX_REPRESENTATIONS + VOXEL_REPRESENTATIONS
)
GRAPH_ARCHITECTURES = ("GCN", "GIN", "GINE", "GAT")
MATRIX_KEYS = {
    "residue_distogram": "dist",
    "residue_distogram_bins": "dist_bins",
    "residue_contact_map": "contact",
    "residue_contact_map_bins": "contact_bins",
}
CANDIDATES = tuple(
    {"representation": rep, "algorithm": arch.lower(), "modality": "graph"}
    for rep in GRAPH_REPRESENTATIONS
    for arch in GRAPH_ARCHITECTURES
) + tuple(
    {
        "representation": rep,
        "algorithm": "pointnet"
        if rep in POINT_REPRESENTATIONS
        else "cnn2d"
        if rep in MATRIX_REPRESENTATIONS
        else "cnn3d",
        "modality": "point_cloud"
        if rep in POINT_REPRESENTATIONS
        else "matrix_2d"
        if rep in MATRIX_REPRESENTATIONS
        else "voxel_3d",
    }
    for rep in POINT_REPRESENTATIONS + MATRIX_REPRESENTATIONS + VOXEL_REPRESENTATIONS
)
assert len(REPRESENTATIONS) == 10 and len(CANDIDATES) == 19


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # PyG scatter operations can still be nondeterministic on some CUDA devices.


def _score_key(metrics: dict) -> tuple[float, float, float]:
    return (float(metrics["mcc"]), float(metrics["macro_f1"]), float(metrics["auroc"]))


def _run_name(rep: str, algorithm: str) -> str:
    return f"{rep}__{algorithm.lower()}"


def _kind_for(rep: str) -> str:
    if rep in POINT_REPRESENTATIONS:
        return "pointnet"
    if rep in VOXEL_REPRESENTATIONS:
        return "cnn3d"
    if rep in MATRIX_REPRESENTATIONS:
        return "cnn2d"
    raise KeyError(f"Unknown structural representation: {rep}")


def _add_public_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    for internal, label in [
        ("accuracy", "Accuracy"),
        ("macro_f1", "Macro-F1"),
        ("mcc", "MCC"),
        ("auroc", "AUROC"),
    ]:
        frame[label] = frame[internal]
    return frame


def _metric_definitions() -> dict:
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


def _calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    if len(y_true) != len(y_prob) or set(y_true) != {0, 1}:
        raise ValueError("Both binary labels are required in each evaluation split")
    if not np.isfinite(y_prob).all() or np.any((y_prob < 0) | (y_prob > 1)):
        raise ValueError("Nonfinite or out-of-range predicted probabilities")
    tn, fp, fn, tp = (int(x) for x in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel())
    precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_prob)
    ap = float(average_precision_score(y_true, y_prob))
    auroc = float(roc_auc_score(y_true, y_prob))
    return {
        "n": int(len(y_true)),
        "positives": int(y_true.sum()),
        "negative_examples": int(len(y_true) - y_true.sum()),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "auroc": auroc,
        "roc_auc": auroc,
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "pr_auc": ap,
        "average_precision": ap,
        "pr_auc_trapezoidal": float(auc(recall_curve, precision_curve)),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "npv": float(tn / (tn + fn)) if tn + fn else 0.0,
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


@dataclass(frozen=True)
class GDLConfig:
    project_root: Path
    source_path: Path
    splits_path: Path
    homology_metadata_path: Path
    eris_dir: Path
    results_dir: Path
    seed: int = 42
    prediction_threshold: float = 0.50
    epochs: int = 150
    patience: int = 25
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    hidden: int = 64
    graph_batch_size: int = 32
    dense_batch_size: int = 16
    voxel_batch_size: int = 2
    max_points: int = 2048
    matrix_size: int = 128
    device: str | None = None

    def __post_init__(self):
        if not 0 < self.prediction_threshold < 1:
            raise ValueError("The classification threshold must be between zero and one")
        if (
            min(
                self.epochs,
                self.patience,
                self.hidden,
                self.graph_batch_size,
                self.dense_batch_size,
                self.voxel_batch_size,
                self.max_points,
                self.matrix_size,
            )
            < 1
        ):
            raise ValueError("Epochs, dimensions and batch sizes must be positive")


class GraphClassifier(nn.Module):
    """2-layer PyG graph classifier with mean/max graph pooling."""

    def __init__(self, kind: str, in_channels: int, edge_dim: int | None = None, hidden: int = 64):
        super().__init__()
        self.kind = kind
        self.uses_edges = kind in ("GINE", "GAT") and edge_dim is not None

        def gin_mlp(in_dim):
            return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden))

        if kind == "GCN":
            self.conv1 = GCNConv(in_channels, hidden)
            self.conv2 = GCNConv(hidden, hidden)
        elif kind == "GIN":
            self.conv1 = GINConv(gin_mlp(in_channels))
            self.conv2 = GINConv(gin_mlp(hidden))
        elif kind == "GINE":
            if edge_dim is None:
                raise ValueError("GINE requires edge_attr")
            self.conv1 = GINEConv(gin_mlp(in_channels), edge_dim=edge_dim)
            self.conv2 = GINEConv(gin_mlp(hidden), edge_dim=edge_dim)
        elif kind == "GAT":
            self.conv1 = GATConv(in_channels, hidden, heads=4, concat=False, edge_dim=edge_dim)
            self.conv2 = GATConv(hidden, hidden, heads=4, concat=False, edge_dim=edge_dim)
        else:
            raise ValueError(kind)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Dropout(0.25), nn.Linear(hidden, 2)
        )

    def forward(self, batch):
        ea = getattr(batch, "edge_attr", None) if self.uses_edges else None
        if self.kind in ("GINE", "GAT") and self.uses_edges:
            h = self.conv1(batch.x, batch.edge_index, ea).relu()
            h = self.conv2(h, batch.edge_index, ea).relu()
        else:
            h = self.conv1(batch.x, batch.edge_index).relu()
            h = self.conv2(h, batch.edge_index).relu()
        pooled = torch.cat([global_mean_pool(h, batch.batch), global_max_pool(h, batch.batch)], dim=1)
        return self.head(pooled)


class StructuralDataset(Dataset):
    def __init__(
        self,
        rep: str,
        frame: pd.DataFrame,
        reader: Callable[[str, str], torch.Tensor],
        npz_path: Callable[[str, str], Path],
        normalizer: float = 1.0,
    ):
        self.rep = rep
        self.frame = frame.reset_index(drop=True)
        self.reader = reader
        self.npz_path = npz_path
        self.normalizer = max(float(normalizer), 1.0)
        self.cache = (
            None if _kind_for(rep) == "cnn3d" else [reader(rep, sid) for sid in self.frame.sequence_id]
        )
        if _kind_for(rep) == "cnn2d":
            self.cache = [x / self.normalizer for x in self.cache]
        if self.cache is not None:
            shapes = {x.shape[-1] if _kind_for(rep) == "pointnet" else x.shape[0] for x in self.cache}
            if len(shapes) != 1:
                raise ValueError(f"{rep}: inconsistent feature dimensions: {shapes}")
        else:
            reference_shape = tuple(self.example().shape)
            for sid in self.frame.sequence_id:
                with np.load(self.npz_path(rep, sid), allow_pickle=False) as npz:
                    if tuple(npz["grid"].shape) != reference_shape:
                        raise ValueError(f"{rep}: voxel shape mismatch for {sid}")

    def example(self):
        return (
            self.cache[0] if self.cache is not None else self.reader(self.rep, self.frame.sequence_id.iloc[0])
        )

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, i):
        tensor = (
            self.cache[i] if self.cache is not None else self.reader(self.rep, self.frame.sequence_id.iloc[i])
        )
        return tensor, int(self.frame.iloc[i].label), i


def _collate_points(batch):
    n = max(x.shape[0] for x, _, _ in batch)
    features = batch[0][0].shape[1]
    tensor = torch.zeros(len(batch), n, features, dtype=torch.float32)
    mask = torch.zeros(len(batch), n, dtype=torch.bool)
    for i, (points, _, _) in enumerate(batch):
        if points.shape[1] != features:
            raise ValueError("Inconsistent point features")
        tensor[i, : len(points)] = points
        mask[i, : len(points)] = True
    return tensor, torch.tensor([y for _, y, _ in batch]), torch.tensor([i for _, _, i in batch]), mask


def _collate_dense(batch):
    return (
        torch.stack([x for x, _, _ in batch]),
        torch.tensor([y for _, y, _ in batch]),
        torch.tensor([i for _, _, i in batch]),
        None,
    )


class PointNetClassifier(nn.Module):
    def __init__(self, n_features: int, hidden: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden), nn.ReLU(), nn.Dropout(0.25), nn.Linear(hidden, 2)
        )

    def forward(self, x, mask=None):
        z = self.encoder(x)
        expanded = mask.unsqueeze(-1)
        average = (z * expanded).sum(dim=1) / expanded.sum(dim=1).clamp(min=1)
        maximum = z.masked_fill(~expanded, torch.finfo(z.dtype).min).max(dim=1).values
        return self.head(torch.cat([average, maximum], dim=1))


class CNN2DClassifier(nn.Module):
    def __init__(self, hidden: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, hidden, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(0.25), nn.Linear(hidden, 2)
        )

    def forward(self, x, mask=None):
        return self.head(self.encoder(x))


class CNN3DClassifier(nn.Module):
    def __init__(self, in_channels: int, hidden: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv3d(in_channels, 16, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv3d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv3d(32, hidden, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(0.25), nn.Linear(hidden, 2)
        )

    def forward(self, x, mask=None):
        return self.head(self.encoder(x))


class GDLTrainingPipeline:
    """Run all stages of a 19-candidate / 10-representation structural benchmark."""

    def __init__(self, config: GDLConfig):
        self.config = config
        self.device = torch.device(config.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.df: pd.DataFrame | None = None
        self.normalizers: dict[str, float] = {}
        self.source_hash: str | None = None
        self.assignment_hash: str | None = None
        self.representation_hashes: dict[str, str] = {}

    @property
    def models_dir(self) -> Path:
        return self.config.results_dir / "models"

    @property
    def metrics_dir(self) -> Path:
        return self.config.results_dir / "metrics"

    @property
    def predictions_dir(self) -> Path:
        return self.config.results_dir / "predictions"

    @property
    def history_dir(self) -> Path:
        return self.config.results_dir / "history"

    @property
    def metadata_path(self) -> Path:
        return self.config.results_dir / "training_metadata.json"

    def _ensure_preflight(self):
        if self.df is None or self.source_hash is None or not self.representation_hashes:
            raise RuntimeError("Run preflight() before training or test evaluation")

    def _check_output_empty(self):
        output = self.config.results_dir
        existing = sorted(p for p in output.rglob("*") if p.is_file()) if output.exists() else []
        if existing:
            raise FileExistsError(
                f"Existing experiment outputs in {output}; first files: {existing[:4]}. "
                "Use a new empty results_dir. Do not overwrite or repeat fixed-holdout results."
            )

    def _npz_path(self, rep: str, sid: str) -> Path:
        return self.config.eris_dir / f"{rep}_artifacts" / str(sid) / rep / "data.npz"

    def _representation_sha256(self, rep: str, frame: pd.DataFrame) -> str:
        digest = hashlib.sha256()
        for sid in sorted(frame["sequence_id"].astype(str)):
            digest.update(f"{sid}:{sha256_file(self._npz_path(rep, sid))}\n".encode("utf-8"))
        return digest.hexdigest()

    def _check_inputs_unchanged(self, metadata: dict | None = None) -> None:
        self._ensure_preflight()
        meta = (
            metadata if metadata is not None else json.loads(self.metadata_path.read_text(encoding="utf-8"))
        )
        if sha256_file(self.config.source_path) != meta["source_sha256"]:
            raise RuntimeError("Curated source dataset changed after training")
        if sha256_file(self.config.splits_path) != meta["train_validation_test_assignment_sha256"]:
            raise RuntimeError("Fixed benchmark assignments changed after training")
        if sha256_file(self.config.homology_metadata_path) != meta["homology_metadata_sha256"]:
            raise RuntimeError("Homology metadata changed after training")
        for rep in REPRESENTATIONS:
            if self._representation_sha256(rep, self.df) != meta["representations"][rep]["sha256"]:
                raise RuntimeError(f"ERIS representation artifacts changed after training: {rep}")

    def preflight(self) -> pd.DataFrame:
        """Verify provenance, fixed cohorts and ERIS schemas before writing outputs."""
        cfg = self.config
        self._check_output_empty()
        for path in (cfg.source_path, cfg.splits_path, cfg.homology_metadata_path, cfg.eris_dir):
            if not path.exists():
                raise FileNotFoundError(f"Missing project input: {path}")
        homology = json.loads(cfg.homology_metadata_path.read_text(encoding="utf-8"))
        source_hash = sha256_file(cfg.source_path)
        assignments_hash = sha256_file(cfg.splits_path)
        if homology.get("source_sha256") != source_hash:
            raise ValueError("Homology metadata source hash does not match curated dataset")
        if homology.get("files", {}).get("benchmark_assignments", {}).get("sha256") != assignments_hash:
            raise ValueError("Benchmark assignment hash does not match homology metadata")
        df = pd.read_csv(
            cfg.splits_path,
            dtype={
                "sequence_id": "string",
                "sequence": "string",
                "cluster_id": "string",
                "split": "string",
            },
        )
        required = {"sequence_id", "sequence", "label", "split", "cluster_id"}
        if not required.issubset(df.columns):
            raise ValueError(f"Missing benchmark assignment columns: {required - set(df.columns)}")
        if df[list(required)].isna().any().any():
            raise ValueError("Missing assignment ID, label, cluster, sequence, or split")
        if df["sequence_id"].duplicated().any() or df["sequence"].duplicated().any():
            raise ValueError("Duplicated sequence IDs or sequences in assignments")
        if set(df["split"]) != {"train", "validation", "test"}:
            raise ValueError("Expected fixed train/validation/test partitions")
        if set(df["label"]) != {0, 1}:
            raise ValueError("Assignments must contain both binary labels")
        if (df.groupby("cluster_id")["split"].nunique() > 1).any():
            raise ValueError("Homology leakage: clusters cross train/validation/test")
        for split, group in df.groupby("split"):
            if set(group["label"]) != {0, 1}:
                raise ValueError(f"{split} lacks both labels; AUROC cannot be computed")
        source = pd.read_csv(cfg.source_path)
        if not {"sequence", "label"}.issubset(source.columns):
            raise ValueError("Source dataset must contain sequence and label")
        if source["sequence"].isna().any() or source["sequence"].duplicated().any():
            raise ValueError("Missing or duplicated sequences in curated dataset")
        expected = df["sequence"].map(source.set_index("sequence")["label"])
        if expected.isna().any() or not np.array_equal(
            expected.to_numpy(dtype=int), df["label"].to_numpy(dtype=int)
        ):
            raise ValueError("Homology assignments do not match curated source sequences/labels")
        missing = [
            (rep, str(sid))
            for rep in REPRESENTATIONS
            for sid in df["sequence_id"]
            if not self._npz_path(rep, sid).is_file()
        ]
        if missing:
            raise FileNotFoundError(f"{len(missing)} ERIS artifacts missing; first 10: {missing[:10]}")
        self.df = df
        train_ids = df.loc[df["split"].eq("train"), "sequence_id"]
        for rep in GRAPH_REPRESENTATIONS:
            graph = self._load_graph(self._npz_path(rep, train_ids.iloc[0]), 0, "schema_probe")
            if getattr(graph, "edge_attr", None) is None:
                raise ValueError(f"{rep}: edge_attr required by GINE is missing")
            print(
                f"{rep}: {tuple(graph.x.shape)} node features; {graph.edge_index.shape[1]} edges; "
                f"{tuple(graph.edge_attr.shape)} edge_attr"
            )
        for rep in POINT_REPRESENTATIONS + MATRIX_REPRESENTATIONS + VOXEL_REPRESENTATIONS:
            sample = self._read_npz(rep, train_ids.iloc[0])
            if rep.endswith("_bins"):
                self.normalizers[rep] = max(
                    1.0, max(float(self._read_npz(rep, sid).max().item()) for sid in train_ids)
                )
            else:
                self.normalizers[rep] = 1.0
            print(f"{rep}: sample {tuple(sample.shape)}, train-only scale={self.normalizers[rep]:g}")
        self.source_hash = source_hash
        self.assignment_hash = assignments_hash
        self.representation_hashes = {rep: self._representation_sha256(rep, df) for rep in REPRESENTATIONS}
        # Preflight does not create output files until *all* checks above pass.
        for folder in (self.models_dir, self.predictions_dir, self.metrics_dir, self.history_dir):
            folder.mkdir(parents=True, exist_ok=True)
        print(
            f"Validated {len(df):,} benchmark sequences out of {len(source):,} curated; "
            f"{df.cluster_id.nunique():,} clusters, {len(REPRESENTATIONS)} representations"
        )
        return pd.crosstab(df["split"], df["label"], margins=True)

    @staticmethod
    def _load_graph(path: Path, label: int, sequence_id: str) -> Data:
        with np.load(path, allow_pickle=False) as npz:
            if not {"node_attr", "edge_index"}.issubset(npz.files):
                raise ValueError(f"{path}: expected node_attr and edge_index")
            x = np.asarray(npz["node_attr"], dtype=np.float32)
            edges = np.asarray(npz["edge_index"], dtype=np.int64)
            attrs = np.asarray(npz["edge_attr"], dtype=np.float32) if "edge_attr" in npz.files else None
        if x.ndim != 2 or len(x) == 0:
            raise ValueError(f"{path}: invalid node_attr shape {x.shape}")
        if edges.ndim != 2:
            raise ValueError(f"{path}: invalid edge_index shape {edges.shape}")
        if edges.shape[0] != 2 and edges.shape[1] == 2:
            edges = edges.T
        if edges.shape[0] != 2:
            raise ValueError(f"{path}: expected edge_index [2,E], got {edges.shape}")
        if edges.size and (edges.min() < 0 or edges.max() >= len(x)):
            raise ValueError(f"{path}: out-of-range graph node indices")
        if attrs is not None:
            if attrs.ndim == 1:
                attrs = attrs[:, None]
            if len(attrs) != edges.shape[1]:
                raise ValueError(f"{path}: edge features disagree with edge count")
        kwargs = {
            "x": torch.from_numpy(np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)),
            "edge_index": torch.from_numpy(edges.copy()),
            "y": torch.tensor([int(label)], dtype=torch.long),
        }
        if attrs is not None:
            kwargs["edge_attr"] = torch.from_numpy(np.nan_to_num(attrs, nan=0.0, posinf=0.0, neginf=0.0))
        graph = Data(**kwargs)
        graph.sequence_id = str(sequence_id)
        return graph

    def _read_npz(self, rep: str, sid: str) -> torch.Tensor:
        path = self._npz_path(rep, sid)
        kind = _kind_for(rep)
        with np.load(path, allow_pickle=False) as npz:
            if kind == "pointnet":
                if "pos" not in npz.files:
                    raise KeyError(f"{path}: missing pos")
                pos = np.asarray(npz["pos"], dtype=np.float32)
                if pos.ndim != 2 or pos.shape[1] != 3 or not len(pos):
                    raise ValueError(f"{path}: invalid pos {pos.shape}")
                if "node_attr" in npz.files:
                    features = np.asarray(npz["node_attr"], dtype=np.float32)
                    if features.ndim != 2 or len(features) != len(pos):
                        raise ValueError(f"{path}: node_attr mismatch")
                else:
                    features = np.empty((len(pos), 0), np.float32)
                pos = pos - pos.mean(axis=0, keepdims=True)
                scale = max(float(np.linalg.norm(pos, axis=1).max()), 1e-6)
                x = np.concatenate([pos / scale, features], axis=1)
                if len(x) > self.config.max_points:
                    seed = int(hashlib.sha256(str(sid).encode()).hexdigest()[:8], 16)
                    selected = np.random.default_rng(seed).choice(
                        len(x), self.config.max_points, replace=False
                    )
                    x = x[np.sort(selected)]
                return torch.tensor(np.nan_to_num(x, nan=0, posinf=0, neginf=0), dtype=torch.float32)
            if kind == "cnn2d":
                key = MATRIX_KEYS[rep]
                if key not in npz.files:
                    raise KeyError(f"{path}: expected {key}, found {npz.files}")
                x = np.asarray(npz[key], dtype=np.float32)
                if x.ndim != 2 or x.shape[0] != x.shape[1]:
                    raise ValueError(f"{path}: expected square 2D matrix, got {x.shape}")
                tensor = torch.from_numpy(np.nan_to_num(x, nan=0, posinf=0, neginf=0))[None, None]
                mode = "nearest" if rep.endswith("_bins") else "bilinear"
                resized = nn.functional.interpolate(
                    tensor,
                    size=(self.config.matrix_size, self.config.matrix_size),
                    mode=mode,
                    **({"align_corners": False} if mode == "bilinear" else {}),
                )
                return resized[0]
            if "grid" not in npz.files:
                raise KeyError(f"{path}: missing grid")
            x = np.asarray(npz["grid"], dtype=np.float32)
            if x.ndim != 4:
                raise ValueError(f"{path}: expected voxel [C,D,H,W], got {x.shape}")
            return torch.from_numpy(np.nan_to_num(x, nan=0, posinf=0, neginf=0))

    def _graph_datasets(self, rep: str, splits=("train", "validation")) -> dict:
        result = {}
        features, edge_features = None, None
        for split in splits:
            graphs = []
            for row in self.df.loc[self.df["split"].eq(split)].itertuples(index=False):
                graph = self._load_graph(self._npz_path(rep, row.sequence_id), row.label, row.sequence_id)
                shape = graph.x.shape[1]
                attrs = getattr(graph, "edge_attr", None)
                edge_dim = attrs.shape[1] if attrs is not None else None
                if features is None:
                    features, edge_features = shape, edge_dim
                if (shape, edge_dim) != (features, edge_features):
                    raise ValueError(f"{rep}: inconsistent graph schemas for {row.sequence_id}")
                graphs.append(graph)
            result[split] = graphs
        return result

    def _make_model(self, rep: str, example: torch.Tensor):
        kind = _kind_for(rep)
        if kind == "pointnet":
            return PointNetClassifier(example.shape[-1], self.config.hidden)
        if kind == "cnn2d":
            return CNN2DClassifier(self.config.hidden)
        return CNN3DClassifier(example.shape[0], self.config.hidden)

    def _graph_loader(self, graphs: list, shuffle=False):
        return PyGDataLoader(
            graphs,
            batch_size=self.config.graph_batch_size,
            shuffle=shuffle,
            num_workers=0,
            generator=torch.Generator().manual_seed(self.config.seed),
        )

    def _dense_loader(self, dataset: StructuralDataset, shuffle=False):
        return TorchDataLoader(
            dataset,
            batch_size=self.config.voxel_batch_size
            if _kind_for(dataset.rep) == "cnn3d"
            else self.config.dense_batch_size,
            shuffle=shuffle,
            collate_fn=_collate_points if _kind_for(dataset.rep) == "pointnet" else _collate_dense,
            num_workers=0,
            generator=torch.Generator().manual_seed(self.config.seed),
        )

    @torch.no_grad()
    def _infer_graph(self, model, graphs: list, split: str) -> tuple[pd.DataFrame, dict]:
        model.eval()
        identifiers, labels, probabilities = [], [], []
        for batch in self._graph_loader(graphs):
            identifiers.extend(list(batch.sequence_id))
            batch = batch.to(self.device)
            probabilities.extend(model(batch).softmax(dim=1)[:, 1].cpu().numpy().tolist())
            labels.extend(batch.y.view(-1).cpu().numpy().tolist())
        lookup = self.df.set_index("sequence_id")
        frame = lookup.loc[identifiers, ["sequence", "label", "cluster_id", "split"]].reset_index()
        if not frame["split"].eq(split).all():
            raise ValueError(f"Graph split mismatch: {split}")
        labels = np.asarray(labels, dtype=int)
        if not np.array_equal(frame["label"].to_numpy(dtype=int), labels):
            raise ValueError(f"Graph ID/label alignment mismatch: {split}")
        prob = np.asarray(probabilities, dtype=float)
        predictions = (prob >= self.config.prediction_threshold).astype(int)
        frame["probability_positive"] = prob
        frame["predicted_label"] = predictions
        return frame, _calculate_metrics(labels, predictions, prob)

    @torch.no_grad()
    def _infer_dense(self, model, dataset: StructuralDataset) -> tuple[pd.DataFrame, dict]:
        model.eval()
        indices, labels, probabilities = [], [], []
        for x, y, ix, mask in self._dense_loader(dataset):
            mask = mask.to(self.device) if mask is not None else None
            probabilities.extend(model(x.to(self.device), mask).softmax(dim=1)[:, 1].cpu().numpy().tolist())
            labels.extend(y.tolist())
            indices.extend(ix.tolist())
        order = np.argsort(indices)
        labels = np.asarray(labels, dtype=int)[order]
        prob = np.asarray(probabilities, dtype=float)[order]
        pred = (prob >= self.config.prediction_threshold).astype(int)
        frame = dataset.frame[["sequence_id", "sequence", "label", "cluster_id", "split"]].copy()
        if not np.array_equal(frame["label"].to_numpy(dtype=int), labels):
            raise ValueError("Dense prediction sequence/label alignment mismatch")
        frame["probability_positive"] = prob
        frame["predicted_label"] = pred
        return frame, _calculate_metrics(labels, pred, prob)

    def _train_graph(self, kind: str, train_graphs: list, validation_graphs: list):
        cfg = self.config
        _seed_all(cfg.seed)
        in_features = int(train_graphs[0].x.shape[1])
        attrs = getattr(train_graphs[0], "edge_attr", None)
        edge_dim = int(attrs.shape[1]) if attrs is not None else None
        model = GraphClassifier(kind, in_features, edge_dim=edge_dim, hidden=cfg.hidden).to(self.device)
        train_loader = self._graph_loader(train_graphs, shuffle=True)
        counts = np.bincount([int(g.y.item()) for g in train_graphs], minlength=2)
        weights = torch.tensor(len(train_graphs) / (2 * counts), dtype=torch.float32, device=self.device)
        criterion = nn.CrossEntropyLoss(weight=weights)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
        best_key, best_epoch, best_state, history = (-float("inf"),) * 3, 0, None, []
        for epoch in range(1, cfg.epochs + 1):
            model.train()
            running_loss = 0.0
            for batch in train_loader:
                batch = batch.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(batch), batch.y.view(-1))
                loss.backward()
                optimizer.step()
                running_loss += float(loss.item()) * batch.num_graphs
            _, scores = self._infer_graph(model, validation_graphs, "validation")
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": running_loss / len(train_graphs),
                    "validation_mcc": scores["mcc"],
                    "validation_macro_f1": scores["macro_f1"],
                    "validation_auroc": scores["auroc"],
                }
            )
            if _score_key(scores) > best_key:
                best_key, best_epoch, best_state = (
                    _score_key(scores),
                    epoch,
                    copy.deepcopy(model.state_dict()),
                )
            if epoch - best_epoch >= cfg.patience:
                break
        if best_state is None:
            raise RuntimeError("No graph checkpoint selected")
        model.load_state_dict(best_state)
        return model, best_epoch, pd.DataFrame(history), {"input_shape": [in_features], "edge_dim": edge_dim}

    def _train_dense(self, rep: str, datasets: dict):
        cfg = self.config
        _seed_all(cfg.seed)
        train, validation = datasets["train"], datasets["validation"]
        model = self._make_model(rep, train.example()).to(self.device)
        counts = train.frame["label"].value_counts().reindex([0, 1], fill_value=0).to_numpy()
        weights = torch.tensor(len(train) / (2 * counts), dtype=torch.float32, device=self.device)
        criterion = nn.CrossEntropyLoss(weight=weights)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
        best_key, best_epoch, best_state, history = (-float("inf"),) * 3, 0, None, []
        loader = self._dense_loader(train, shuffle=True)
        for epoch in range(1, cfg.epochs + 1):
            model.train()
            running_loss, count = 0.0, 0
            for x, y, _, mask in loader:
                x, y = x.to(self.device), y.to(self.device)
                mask = mask.to(self.device) if mask is not None else None
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(x, mask), y)
                loss.backward()
                optimizer.step()
                running_loss += float(loss.item()) * len(y)
                count += len(y)
            _, scores = self._infer_dense(model, validation)
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": running_loss / count,
                    "validation_mcc": scores["mcc"],
                    "validation_macro_f1": scores["macro_f1"],
                    "validation_auroc": scores["auroc"],
                }
            )
            if _score_key(scores) > best_key:
                best_key, best_epoch, best_state = (
                    _score_key(scores),
                    epoch,
                    copy.deepcopy(model.state_dict()),
                )
            if epoch - best_epoch >= cfg.patience:
                break
        if best_state is None:
            raise RuntimeError("No dense checkpoint selected")
        model.load_state_dict(best_state)
        return (
            model,
            best_epoch,
            pd.DataFrame(history),
            {
                "input_shape": list(train.example().shape),
                "edge_dim": None,
            },
        )

    def train_candidates(self) -> pd.DataFrame:
        """Train all 19 candidates using train + validation, never test."""
        self._ensure_preflight()
        if self.metadata_path.exists() or (self.config.results_dir / "selected_models.csv").exists():
            raise FileExistsError("Candidate training already recorded; use a new experiment directory")
        cfg = self.config
        metrics, summaries = [], []
        for rep in REPRESENTATIONS:
            candidates = [candidate for candidate in CANDIDATES if candidate["representation"] == rep]
            print(f"\n=== {rep} ({len(candidates)} candidates) ===")
            if rep in GRAPH_REPRESENTATIONS:
                datasets = self._graph_datasets(rep, splits=("train", "validation"))
                if getattr(datasets["train"][0], "edge_attr", None) is None:
                    raise ValueError(f"{rep}: GINE requires edge attributes")
            else:
                datasets = {
                    split: StructuralDataset(
                        rep,
                        self.df.loc[self.df["split"].eq(split)],
                        self._read_npz,
                        self._npz_path,
                        self.normalizers[rep],
                    )
                    for split in ("train", "validation")
                }
            for candidate in candidates:
                algo, modality = candidate["algorithm"], candidate["modality"]
                run_id = _run_name(rep, algo)
                if rep in GRAPH_REPRESENTATIONS:
                    model, epoch, history, shape = self._train_graph(
                        algo.upper(), datasets["train"], datasets["validation"]
                    )
                else:
                    model, epoch, history, shape = self._train_dense(rep, datasets)
                checkpoint_path = self.models_dir / f"{run_id}.pt"
                checkpoint = {
                    "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "representation": rep,
                    "algorithm": algo,
                    "modality": modality,
                    "seed": cfg.seed,
                    "threshold": cfg.prediction_threshold,
                    "best_epoch": int(epoch),
                    "hidden": cfg.hidden,
                    "input_shape": shape["input_shape"],
                    "edge_dim": shape["edge_dim"],
                    "normalizer": self.normalizers.get(rep, 1.0),
                    "matrix_size": cfg.matrix_size,
                    "max_points": cfg.max_points,
                    "source_sha256": self.source_hash,
                    "assignment_sha256": self.assignment_hash,
                    "representation_sha256": self.representation_hashes[rep],
                }
                torch.save(checkpoint, checkpoint_path)
                split_metrics, predictions = {}, []
                for split in ("train", "validation"):
                    if rep in GRAPH_REPRESENTATIONS:
                        prediction, values = self._infer_graph(model, datasets[split], split)
                    else:
                        prediction, values = self._infer_dense(model, datasets[split])
                    split_metrics[split] = values
                    predictions.append(prediction)
                    metrics.append(
                        {
                            "representation": rep,
                            "algorithm": algo,
                            "modality": modality,
                            "split": split,
                            **values,
                        }
                    )
                pd.concat(predictions, ignore_index=True).to_csv(
                    self.predictions_dir / f"{run_id}.csv", index=False
                )
                history.to_csv(self.history_dir / f"{run_id}.csv", index=False)
                document = {
                    "representation": rep,
                    "algorithm": algo,
                    "modality": modality,
                    "n_features": int(
                        shape["input_shape"][-1] if algo == "pointnet" else shape["input_shape"][0]
                    ),
                    "edge_features": shape["edge_dim"],
                    "seed": cfg.seed,
                    "threshold": cfg.prediction_threshold,
                    "source_sha256": self.source_hash,
                    "assignment_sha256": self.assignment_hash,
                    "representation_sha256": self.representation_hashes[rep],
                    "metrics": split_metrics,
                    "metric_definitions": _metric_definitions(),
                    "test_evaluated": False,
                    "selected_by_validation": False,
                    "model_type": "PyTorch Geometric" if rep in GRAPH_REPRESENTATIONS else "PyTorch",
                    "best_epoch": int(epoch),
                    "checkpoint_sha256": sha256_file(checkpoint_path),
                    "history_path": f"history/{run_id}.csv",
                    "hyperparameters": {
                        "batch_size": cfg.graph_batch_size
                        if rep in GRAPH_REPRESENTATIONS
                        else cfg.voxel_batch_size
                        if algo == "cnn3d"
                        else cfg.dense_batch_size,
                        "max_epochs": cfg.epochs,
                        "patience": cfg.patience,
                        "learning_rate": cfg.learning_rate,
                        "weight_decay": cfg.weight_decay,
                        "hidden": cfg.hidden,
                        "normalizer": self.normalizers.get(rep, 1.0),
                        "matrix_size": cfg.matrix_size,
                        "max_points": cfg.max_points,
                    },
                    "torch_version": torch.__version__,
                }
                _write_json(self.metrics_dir / f"{run_id}.json", document)
                val = split_metrics["validation"]
                summaries.append(
                    {
                        "representation": rep,
                        "algorithm": algo,
                        "modality": modality,
                        "best_epoch": int(epoch),
                        "val_mcc": val["mcc"],
                        "val_macro_f1": val["macro_f1"],
                        "val_auroc": val["auroc"],
                    }
                )
                print(
                    f"  {algo:<9s} best epoch {epoch:3d} | val MCC={val['mcc']:.3f} "
                    f"| Macro-F1={val['macro_f1']:.3f} | AUROC={val['auroc']:.3f}"
                )
                del model, checkpoint
                gc.collect()
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
            del datasets
            gc.collect()
        validation_results = pd.DataFrame(summaries)
        validation_metrics = _add_public_metrics(pd.DataFrame(metrics))
        if len(validation_results) != 19 or len(validation_metrics) != 38:
            raise RuntimeError("Expected 19 candidate models and 38 train/validation metrics rows")
        validation_metrics.to_csv(cfg.results_dir / "validation_metrics.csv", index=False)
        metadata = {
            "protocol": "representation_by_algorithm_fixed_holdout_structural_gdl_unified_v1",
            "stage": "candidates_trained_and_validation_scored",
            "created_at_utc": _utc_now(),
            "source_sha256": self.source_hash,
            "train_validation_test_assignment_sha256": self.assignment_hash,
            "homology_metadata_sha256": sha256_file(cfg.homology_metadata_path),
            "split_file": str(cfg.splits_path.relative_to(cfg.project_root)),
            "source_file": str(cfg.source_path.relative_to(cfg.project_root)),
            "output_dir": str(cfg.results_dir.relative_to(cfg.project_root)),
            "representations": {
                rep: {
                    "path": str((cfg.eris_dir / rep).relative_to(cfg.project_root)),
                    "sha256": self.representation_hashes[rep],
                    "normalizer_train_only": self.normalizers.get(rep, 1.0),
                }
                for rep in REPRESENTATIONS
            },
            "candidates": CANDIDATES,
            "n_representations": len(REPRESENTATIONS),
            "n_candidate_models": len(CANDIDATES),
            "seed": cfg.seed,
            "classification_threshold": cfg.prediction_threshold,
            "primary_selection_metric": "validation_mcc",
            "selection_tiebreakers": ["validation_macro_f1", "validation_auroc", "algorithm_name"],
            "metric_definitions": _metric_definitions(),
            "model_selection": "Choose one architecture per representation and the global GDL winner using validation only.",
            "test_policy": "Evaluate only validation-selected checkpoints on test once after locking selection.",
            "comparison_policy": "ML and GDL require identical benchmark assignments and held-out sequence IDs.",
            "hyperparameters": {
                "epochs": cfg.epochs,
                "patience": cfg.patience,
                "learning_rate": cfg.learning_rate,
                "weight_decay": cfg.weight_decay,
                "hidden": cfg.hidden,
                "graph_batch_size": cfg.graph_batch_size,
                "dense_batch_size": cfg.dense_batch_size,
                "voxel_batch_size": cfg.voxel_batch_size,
                "matrix_size": cfg.matrix_size,
                "max_points": cfg.max_points,
            },
            "torch_version": torch.__version__,
            "test_evaluated": False,
            "selected_models": [],
        }
        _write_json(self.metadata_path, metadata)
        print("Candidate training complete. Test has NOT been evaluated.")
        return validation_results.sort_values("val_mcc", ascending=False)

    def select_by_validation(self) -> pd.DataFrame:
        """Persist validation-based selections, including a GDL-wide winner."""
        self._ensure_preflight()
        cfg = self.config
        if (cfg.results_dir / "selected_models.csv").exists() or (
            cfg.results_dir / "test_metrics_selected.csv"
        ).exists():
            raise FileExistsError("Selection/test already started; do not reselect models")
        metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        if metadata.get("stage") != "candidates_trained_and_validation_scored":
            raise RuntimeError("Candidate training must finish before selection")
        self._check_inputs_unchanged(metadata)
        scores = pd.read_csv(cfg.results_dir / "validation_metrics.csv")
        validation = scores.loc[scores["split"].eq("validation")]
        if len(validation) != 19 or validation.duplicated(["representation", "algorithm"]).any():
            raise ValueError("Expected 19 unique validation candidates")
        if validation[["mcc", "macro_f1", "auroc"]].isna().any().any():
            raise ValueError("Selection metrics cannot contain missing values")
        epochs = {}
        for candidate in CANDIDATES:
            run_id = _run_name(candidate["representation"], candidate["algorithm"])
            document = json.loads((self.metrics_dir / f"{run_id}.json").read_text(encoding="utf-8"))
            epochs[run_id] = int(document["best_epoch"])
        candidate_results = (
            validation[
                [
                    "representation",
                    "algorithm",
                    "modality",
                    "mcc",
                    "macro_f1",
                    "auroc",
                ]
            ]
            .rename(columns={"mcc": "val_mcc", "macro_f1": "val_macro_f1", "auroc": "val_auroc"})
            .copy()
        )
        candidate_results["best_epoch"] = [
            epochs[_run_name(r.representation, r.algorithm)]
            for r in candidate_results.itertuples(index=False)
        ]
        selected = candidate_results.sort_values(
            ["representation", "val_mcc", "val_macro_f1", "val_auroc", "algorithm"],
            ascending=[True, False, False, False, True],
            kind="mergesort",
        ).drop_duplicates("representation", keep="first")
        if len(selected) != 10 or set(selected["representation"]) != set(REPRESENTATIONS):
            raise RuntimeError("Exactly one model must be chosen per representation")
        selected = selected.sort_values(
            ["val_mcc", "val_macro_f1", "val_auroc", "representation", "algorithm"],
            ascending=[False, False, False, True, True],
            kind="mergesort",
        ).reset_index(drop=True)
        selected.insert(0, "validation_rank", np.arange(1, len(selected) + 1))
        selected["is_global_gdl_winner"] = selected["validation_rank"].eq(1)
        for metric in ("mcc", "macro_f1", "auroc"):
            selected[f"validation_{metric}"] = selected[f"val_{metric}"]
        extra = validation[
            ["representation", "algorithm", "accuracy", "balanced_accuracy", "average_precision"]
        ].rename(
            columns={
                "accuracy": "validation_accuracy",
                "balanced_accuracy": "validation_balanced_accuracy",
                "average_precision": "validation_average_precision",
            }
        )
        selected = selected.merge(
            extra, on=["representation", "algorithm"], how="left", validate="one_to_one", sort=False
        )
        if (
            selected[
                [
                    "validation_mcc",
                    "validation_macro_f1",
                    "validation_auroc",
                    "validation_accuracy",
                    "validation_balanced_accuracy",
                    "validation_average_precision",
                ]
            ]
            .isna()
            .any()
            .any()
        ):
            raise ValueError("Incomplete validation metrics for selected models")
        selected["selection_metric"] = "validation_mcc"
        selected.to_csv(cfg.results_dir / "selected_models.csv", index=False)
        metadata["stage"] = "selected_by_validation_test_pending"
        metadata["selected_models"] = selected[
            [
                "validation_rank",
                "is_global_gdl_winner",
                "representation",
                "algorithm",
                "modality",
                "best_epoch",
                "validation_mcc",
                "validation_macro_f1",
                "validation_auroc",
            ]
        ].to_dict(orient="records")
        metadata["global_gdl_winner"] = selected.loc[0, ["representation", "algorithm"]].to_dict()
        metadata["selected_models_sha256"] = sha256_file(cfg.results_dir / "selected_models.csv")
        metadata["validation_metrics_sha256"] = sha256_file(cfg.results_dir / "validation_metrics.csv")
        metadata["selected_checkpoint_sha256"] = {
            _run_name(row.representation, row.algorithm): sha256_file(
                self.models_dir / f"{_run_name(row.representation, row.algorithm)}.pt"
            )
            for row in selected.itertuples(index=False)
        }
        metadata["selected_at_utc"] = _utc_now()
        _write_json(self.metadata_path, metadata)
        print("Validation selection locked; test is pending.")
        return selected

    def evaluate_selected(self) -> pd.DataFrame:
        """Evaluate the ten preselected models on test only after locking selection."""
        self._ensure_preflight()
        cfg = self.config
        if (cfg.results_dir / "test_metrics_selected.csv").exists() or (
            cfg.results_dir / "benchmark_metrics.csv"
        ).exists():
            raise FileExistsError("Test has already been evaluated: repeated holdout evaluation is forbidden")
        selection_path = cfg.results_dir / "selected_models.csv"
        if not selection_path.is_file():
            raise FileNotFoundError("Persist validation selection before evaluating test")
        metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        if metadata.get("stage") != "selected_by_validation_test_pending":
            raise RuntimeError(f"Invalid test stage: {metadata.get('stage')}")
        if sha256_file(selection_path) != metadata["selected_models_sha256"]:
            raise RuntimeError("Selected models changed since validation lock")
        if sha256_file(cfg.results_dir / "validation_metrics.csv") != metadata["validation_metrics_sha256"]:
            raise RuntimeError("Validation metrics changed since selection")
        self._check_inputs_unchanged(metadata)
        selected = pd.read_csv(selection_path)
        if len(selected) != 10 or selected["representation"].duplicated().any():
            raise ValueError("Invalid selection: expected one model for each of ten representations")
        if set(selected["representation"]) != set(REPRESENTATIONS):
            raise ValueError("Selected representations do not match benchmark")
        # Verify all ten checkpoints BEFORE any test inference or output is performed.
        for row in selected.itertuples(index=False):
            run_id = _run_name(row.representation, row.algorithm)
            if (
                sha256_file(self.models_dir / f"{run_id}.pt")
                != metadata["selected_checkpoint_sha256"][run_id]
            ):
                raise RuntimeError(f"Checkpoint changed since validation selection: {run_id}")
        for path in self.metrics_dir.glob("*.json"):
            if "test" in json.loads(path.read_text(encoding="utf-8")).get("metrics", {}):
                raise RuntimeError("Previous test metrics found in candidate JSON")
        for path in self.predictions_dir.glob("*.csv"):
            if "test" in set(pd.read_csv(path, usecols=["split"])["split"]):
                raise RuntimeError(f"Previous test predictions found: {path}")
        # A failed/interrupted test run cannot be restarted in the same directory.
        metadata["stage"] = "test_evaluation_started"
        metadata["test_started_at_utc"] = _utc_now()
        _write_json(self.metadata_path, metadata)
        rows = []
        for row in selected.itertuples(index=False):
            rep, algorithm = row.representation, row.algorithm
            run_id = _run_name(rep, algorithm)
            checkpoint = torch.load(self.models_dir / f"{run_id}.pt", map_location="cpu", weights_only=True)
            if (
                checkpoint["assignment_sha256"] != self.assignment_hash
                or checkpoint["source_sha256"] != self.source_hash
                or checkpoint["representation_sha256"] != self.representation_hashes[rep]
            ):
                raise RuntimeError(f"Checkpoint provenance mismatch: {run_id}")
            if rep in GRAPH_REPRESENTATIONS:
                graphs = self._graph_datasets(rep, splits=("test",))["test"]
                if (
                    graphs[0].x.shape[1] != checkpoint["input_shape"][0]
                    or graphs[0].edge_attr.shape[1] != checkpoint["edge_dim"]
                ):
                    raise ValueError(f"Test graph feature dimensions changed: {run_id}")
                model = GraphClassifier(
                    algorithm.upper(),
                    checkpoint["input_shape"][0],
                    edge_dim=checkpoint["edge_dim"],
                    hidden=checkpoint["hidden"],
                ).to(self.device)
                model.load_state_dict(checkpoint["model_state_dict"])
                prediction, scores = self._infer_graph(model, graphs, "test")
                del graphs
            else:
                dataset = StructuralDataset(
                    rep,
                    self.df.loc[self.df["split"].eq("test")],
                    self._read_npz,
                    self._npz_path,
                    checkpoint["normalizer"],
                )
                example = dataset.example()
                feature_dimension = -1 if algorithm == "pointnet" else 0
                if example.shape[feature_dimension] != checkpoint["input_shape"][feature_dimension]:
                    raise ValueError(f"Test feature dimensions changed: {run_id}")
                if checkpoint["matrix_size"] != cfg.matrix_size or checkpoint["max_points"] != cfg.max_points:
                    raise ValueError("Representation preprocessing settings changed since training")
                model = self._make_model(rep, example).to(self.device)
                model.load_state_dict(checkpoint["model_state_dict"])
                prediction, scores = self._infer_dense(model, dataset)
                del dataset
            previous = pd.read_csv(self.predictions_dir / f"{run_id}.csv")
            if "test" in set(previous["split"]):
                raise RuntimeError(f"Test predictions already stored for {run_id}")
            pd.concat([previous, prediction], ignore_index=True).to_csv(
                self.predictions_dir / f"{run_id}.csv",
                index=False,
            )
            metrics_path = self.metrics_dir / f"{run_id}.json"
            document = json.loads(metrics_path.read_text(encoding="utf-8"))
            if document["checkpoint_sha256"] != metadata["selected_checkpoint_sha256"][run_id]:
                raise RuntimeError(f"Checkpoint hash differs from recorded metrics: {run_id}")
            document["metrics"]["test"] = scores
            document["test_evaluated"] = True
            document["selected_by_validation"] = True
            _write_json(metrics_path, document)
            rows.append(
                {
                    "representation": rep,
                    "algorithm": algorithm,
                    "modality": row.modality,
                    "split": "test",
                    **scores,
                }
            )
            print(f"{run_id:45s} test MCC={scores['mcc']:.3f}")
            del model, checkpoint
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        if len(rows) != 10:
            raise RuntimeError("Expected ten selected models on test")
        test = _add_public_metrics(pd.DataFrame(rows))
        test.to_csv(cfg.results_dir / "test_metrics_selected.csv", index=False)
        validation_metrics = pd.read_csv(cfg.results_dir / "validation_metrics.csv")
        pd.concat([validation_metrics, test], ignore_index=True).to_csv(
            cfg.results_dir / "benchmark_metrics.csv",
            index=False,
        )
        metadata["stage"] = "test_evaluated_locked"
        metadata["test_evaluated"] = True
        metadata["test_completed_at_utc"] = _utc_now()
        metadata["test_n_models"] = len(rows)
        metadata["test_evaluated_for"] = [
            _run_name(r.representation, r.algorithm) for r in selected.itertuples(index=False)
        ]
        metadata["selection_was_based_on"] = "validation_metrics.csv only"
        metadata["locked_test_note"] = "Never retune, rerank, or change models using test results."
        _write_json(self.metadata_path, metadata)
        return test[["representation", "algorithm", "modality", "accuracy", "macro_f1", "mcc", "auroc"]]

    def audit_results(self) -> pd.DataFrame:
        """Read-only consistency audit; no network, training or test inference."""
        self._ensure_preflight()
        cfg = self.config
        metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        if metadata["stage"] != "test_evaluated_locked":
            raise RuntimeError("Final benchmark stage has not been reached")
        combined = pd.read_csv(cfg.results_dir / "benchmark_metrics.csv")
        if {
            split: len(combined.loc[combined["split"].eq(split)]) for split in ("train", "validation", "test")
        } != {
            "train": 19,
            "validation": 19,
            "test": 10,
        }:
            raise RuntimeError("Expected 19 train + 19 validation + 10 test metric records")
        if combined[["accuracy", "macro_f1", "mcc", "auroc"]].isna().any().any():
            raise RuntimeError("A benchmark metric is missing")
        selected = pd.read_csv(cfg.results_dir / "selected_models.csv")
        if (
            len(selected) != 10
            or not selected["representation"].is_unique
            or selected["validation_rank"].tolist() != list(range(1, 11))
            or int(selected["is_global_gdl_winner"].sum()) != 1
        ):
            raise RuntimeError("Validation selection is inconsistent")
        if metadata["global_gdl_winner"] != selected.loc[0, ["representation", "algorithm"]].to_dict():
            raise RuntimeError("Global GDL winner does not match persisted validation selection")
        if set(combined.loc[combined["split"].eq("test"), "representation"]) != set(
            selected["representation"]
        ):
            raise RuntimeError("Test representations differ from saved selection")
        cohort_by_split = {
            split: set(self.df.loc[self.df["split"].eq(split), "sequence_id"].astype(str))
            for split in ("train", "validation", "test")
        }
        selected_algos = dict(zip(selected["representation"], selected["algorithm"]))
        for candidate in CANDIDATES:
            rep, algo = candidate["representation"], candidate["algorithm"]
            run_id = _run_name(rep, algo)
            predictions = pd.read_csv(self.predictions_dir / f"{run_id}.csv", dtype={"sequence_id": str})
            expected_splits = {"train", "validation"}
            if selected_algos[rep] == algo:
                expected_splits.add("test")
            if set(predictions["split"]) != expected_splits:
                raise RuntimeError(f"Incorrect saved prediction splits in {run_id}")
            for split in expected_splits:
                ids = predictions.loc[predictions["split"].eq(split), "sequence_id"]
                if len(ids) != len(cohort_by_split[split]) or set(ids) != cohort_by_split[split]:
                    raise RuntimeError(f"Cohort mismatch in {run_id} / {split}")
        print("Validated: 19 candidates, 38 train/validation metrics, 10 selected test results.")
        print("Global GDL winner (validation only):", metadata["global_gdl_winner"])
        print("Results directory:", cfg.results_dir)
        return combined.loc[
            combined["split"].eq("test"),
            [
                "representation",
                "algorithm",
                "modality",
                "Accuracy",
                "Macro-F1",
                "MCC",
                "AUROC",
            ],
        ].sort_values("MCC", ascending=False)
