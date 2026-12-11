"""Scatter plot of a Ruddy projection output directory (PCA, t-SNE or UMAP), coloured by a label column."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl

from kpnf.io import KpnfError, read_table
from kpnf.provenance import Recorder

MAX_LEGEND_LEVELS = 20
CMAP = "viridis"  # continuous labels; the report scatter uses the same map


def load_projection(
    pca_dir: str | Path,
    *,
    labels: str | Path | None = None,
    label_column: str | None = None,
    label_type: str = "auto",
    id_column: str = "id",
) -> tuple[pl.DataFrame, tuple[str, str], list[Path]]:
    """Points of a Ruddy projection directory as columns id, x, y (and label when labels are given),
    the axis titles and the files read. A continuous label is Float64, a categorical one String;
    `auto` treats float columns as continuous (integer codes such as clusters stay categorical)."""
    pca_dir = Path(pca_dir)
    if (pca_dir / "pca_scores.csv").is_file():
        scores_csv, x, y = pca_dir / "pca_scores.csv", "PC1", "PC2"
    elif (pca_dir / "projection_coordinates.csv").is_file():
        scores_csv, x, y = pca_dir / "projection_coordinates.csv", "component_1", "component_2"
    else:
        raise KpnfError(
            f"{pca_dir}: neither pca_scores.csv nor projection_coordinates.csv found; "
            "expected the output of `ruddy project pca|tsne|umap`"
        )
    scores = pl.read_csv(scores_csv, schema_overrides={"id": pl.String})
    if not {x, y} <= set(scores.columns):
        raise KpnfError(
            f"{scores_csv}: a 2D plot needs {x} and {y}; see the projection provenance for why there are fewer"
        )
    inputs = [scores_csv]

    method = {"tsne": "t-SNE", "umap": "UMAP"}.get(pca_dir.name.split("_")[0])
    axis = {x: f"{method} 1", y: f"{method} 2"} if method else {x: x, y: y}
    variance_csv = pca_dir / "pca_variance.csv"
    if variance_csv.is_file():
        var = pl.read_csv(variance_csv)
        for row in var.iter_rows(named=True):
            if row["component"] in axis:
                axis[row["component"]] = f"{row['component']} ({100 * row['explained_variance_ratio']:.1f}%)"

    points = scores.select(pl.col("id"), pl.col(x).alias("x"), pl.col(y).alias("y"))
    if labels is not None and label_column:
        meta = read_table(labels)
        if label_column not in meta.columns:
            raise KpnfError(f"{labels}: label column {label_column!r} not found")
        dtype = meta.schema[label_column]
        continuous = label_type == "continuous" or (label_type == "auto" and dtype.is_float())
        if continuous and not dtype.is_numeric():
            raise KpnfError(
                f"{labels}: label column {label_column!r} is not numeric ({dtype}); use label_type categorical"
            )
        meta = meta.select(
            pl.col(id_column).cast(pl.String).alias("id"),
            pl.col(label_column).cast(pl.Float64 if continuous else pl.String).alias("label"),
        )
        points = points.join(meta, on="id", how="left")
        inputs.append(Path(labels))
    return points, (axis[x], axis[y]), inputs


def plot_projection(
    pca_dir: str | Path,
    out: str | Path,
    *,
    title: str,
    labels: str | Path | None = None,
    label_column: str | None = None,
    label_type: str = "auto",
    id_column: str = "id",
) -> dict:
    recorder = Recorder(
        "plot",
        {"title": title, "label_column": label_column, "label_type": label_type, "id_column": id_column},
    )
    points, (x_title, y_title), inputs = load_projection(
        pca_dir, labels=labels, label_column=label_column, label_type=label_type, id_column=id_column
    )
    fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=150)
    n_unlabelled = 0
    if "label" in points.columns and points.schema["label"] == pl.Float64:
        n_unlabelled = points.get_column("label").null_count()
        missing = points.filter(pl.col("label").is_null())
        ax.scatter(missing["x"], missing["y"], s=14, alpha=0.8, c="lightgrey")
        sub = points.filter(pl.col("label").is_not_null())
        sc = ax.scatter(sub["x"], sub["y"], s=14, alpha=0.8, c=sub["label"], cmap=CMAP)
        fig.colorbar(sc, ax=ax, label=label_column)
    elif "label" in points.columns:
        n_unlabelled = points.get_column("label").null_count()
        points = points.with_columns(pl.col("label").fill_null("(no label)"))
        levels = sorted(points.get_column("label").unique().to_list())
        for level in levels:
            sub = points.filter(pl.col("label") == level)
            ax.scatter(sub["x"], sub["y"], s=14, alpha=0.8, label=level)
        if len(levels) <= MAX_LEGEND_LEVELS:
            ax.legend(title=label_column, fontsize=7, title_fontsize=8, frameon=False, loc="best")
    else:
        ax.scatter(points["x"], points["y"], s=14, alpha=0.8)
    ax.set_xlabel(x_title)
    ax.set_ylabel(y_title)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    summary = {"n_points": points.height, "n_unlabelled": n_unlabelled}
    recorder.write(out, inputs=inputs, outputs=[(out, {})], extensions=summary)
    return summary
