"""Aggregate the pipeline outputs into ``report.md``, a self-contained ``report.html`` and ``summary.json``.

Expected layout of ``results_dir`` (the pipeline stages everything under these names):

- ``representations/<rep>.<ext>`` matrices and their ``.provenance.json`` sidecars
- ``projections/pca_<id>/`` Ruddy PCA directories (``pca_variance.csv``)
- ``comparisons/cmp_<a>__<b>/`` ``ruddy analyze representation`` directories
- ``selection/<comp>__<rep>.selection.csv`` selection reports, with the selection's ``.provenance.json`` sidecars
- ``compositions/<comp>.blocks.json`` block maps written by ``kpnf concat``
- ``figures/<id>.png``
"""

from __future__ import annotations

import base64
import json
import re
import shutil
from pathlib import Path
from typing import Any

import jinja2
import numpy as np
import polars as pl
from markupsafe import Markup, escape

from kpnf.charts import (
    MAX_SCATTER_POINTS,
    composition_bars,
    redundancy_violins,
    scatter,
    selection_bars,
    similarity_heatmap,
)
from kpnf.io import KpnfError, read_table, split_matrix
from kpnf.metro import block_origins, metro_svg
from kpnf.provenance import Recorder


def _first(csv: Path, column: str, where: tuple[str, str] | None = None) -> Any:
    if not csv.is_file():
        return None
    df = pl.read_csv(csv)
    if "status" in df.columns:
        df = df.filter(pl.col("status") == "ok")
    if where is not None and where[0] in df.columns:
        df = df.filter(pl.col(where[0]).cast(pl.String) == where[1])
    if df.is_empty() or column not in df.columns:
        return None
    return df.get_column(column)[0]


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _representations(root: Path) -> list[dict]:
    rows = []
    for sidecar in sorted((root / "representations").glob("*.provenance.json")):
        doc = json.loads(sidecar.read_text(encoding="utf-8"))
        out = (doc.get("outputs") or [{}])[0]
        if Path(out.get("path") or "").suffix not in {".csv", ".tsv", ".parquet"}:
            continue  # e.g. Eris native artifacts, published next to the matrices
        name = sidecar.name.split(".")[0]
        rows.append(
            {
                "name": name,
                # kpnf import records a table brought from outside; its source file is in the command.
                "tool": "external"
                if str(doc.get("command") or "").startswith("import ")
                else f"{doc['tool']['name']} {doc['tool'].get('version') or ''}".strip(),
                "command": doc.get("command"),
                "n_rows": out.get("n_rows"),
                "n_cols": out.get("n_cols"),
                "sha256": (out.get("sha256") or "")[:12],
            }
        )
    return rows


def _projections(root: Path) -> list[dict]:
    rows = []
    for d in sorted((root / "projections").glob("pca_*")):
        var = d / "pca_variance.csv"
        if not var.is_file():
            continue
        df = pl.read_csv(var)
        ratios = df.get_column("explained_variance_ratio").to_list()
        rows.append(
            {
                "id": d.name.removeprefix("pca_"),
                "n_components": len(ratios),
                "pc1": ratios[0] if ratios else None,
                "pc2": ratios[1] if len(ratios) > 1 else None,
                "cumulative": df.get_column("cumulative_explained_variance_ratio").to_list()[-1]
                if ratios
                else None,
            }
        )
    return rows


def _comparisons(root: Path) -> list[dict]:
    rows = []
    for d in sorted((root / "comparisons").glob("cmp_*")):
        a, _, b = d.name.removeprefix("cmp_").partition("__")
        alignment = {}
        if (d / "representation_alignment.json").is_file():
            alignment = json.loads((d / "representation_alignment.json").read_text(encoding="utf-8"))
        rows.append(
            {
                "x": a,
                "y": b,
                "n": alignment.get("covered_count"),
                "cka_linear": _first(d / "cka.csv", "cka", ("kernel", "linear")),
                "cca_1": _first(d / "cca_correlations.csv", "canonical_correlation"),
                "mantel_r": _first(d / "mantel.csv", "correlation"),
                "mantel_p": _first(d / "mantel.csv", "p_value"),
                "distance_rho": _first(d / "distance_similarity.csv", "coefficient"),
                "procrustes": _first(d / "procrustes.csv", "similarity"),
            }
        )
    return rows


def _selections(root: Path) -> list[dict]:
    rows = []
    for csv in sorted((root / "selection").glob("*.selection.csv")):
        df = pl.read_csv(csv)
        comp, _, rep = csv.name.removesuffix(".selection.csv").partition("__")
        dropped = df.filter(pl.col("status") == "dropped").group_by("reason").len().sort("reason")
        rows.append(
            {
                "composition": comp,
                "block": rep,
                "n_in": df.height,
                "n_kept": df.filter(pl.col("status") == "kept").height,
                "dropped": ", ".join(f"{r}: {n}" for r, n in dropped.iter_rows()) or "none",
                "reasons": dict(dropped.iter_rows()),
            }
        )
    return rows


def _compositions(root: Path) -> list[dict]:
    rows = []
    for js in sorted((root / "compositions").glob("*.blocks.json")):
        doc = json.loads(js.read_text(encoding="utf-8"))
        rows.append(
            {
                "name": js.name.removesuffix(".blocks.json"),
                "n_rows": doc["n_rows"],
                "n_cols": doc["n_cols"],
                "blocks": " + ".join(f"{b['block']} ({b['n_features']})" for b in doc["blocks"]),
                "parts": [[b["block"], b["n_features"]] for b in doc["blocks"]],
                "scaling": doc["scaling"],
                "alignment": doc["alignment"],
                "dropped_ids": sum(len(v) for v in doc["dropped_ids"].values()),
            }
        )
    return rows


# Above this many features the |rho| matrix gets too large for the report (features^2 floats).
_REDUNDANCY_MAX_FEATURES = 5000


def _selection_settings(root: Path) -> tuple[float | None, str]:
    """abs_rho threshold and correlation method of the run's feature selection, if any block was selected."""
    for sidecar in sorted((root / "selection").glob("*.provenance.json")):
        params = json.loads(sidecar.read_text(encoding="utf-8")).get("parameters") or {}
        if "abs_rho" in params:
            return float(params["abs_rho"]), params.get("method") or "spearman"
    return None, "spearman"


def _redundancy(root: Path, method: str) -> tuple[dict[str, np.ndarray], list[str]]:
    """Each representation's largest |rho| of every non-constant feature with any other one."""
    from kpnf.select import _abs_corr

    profiles, skipped = {}, []
    for path in sorted((root / "representations").glob("*")):
        if path.suffix not in {".csv", ".tsv", ".parquet"}:
            continue
        name = path.name.split(".")[0]
        try:
            _, _, x = split_matrix(read_table(path), "id", source=path.name)
        except KpnfError:
            continue  # not a plain feature matrix; the profile is only an overview
        x = x[:, np.nanstd(x, axis=0) > 0]
        if x.shape[1] > _REDUNDANCY_MAX_FEATURES:
            skipped.append(name)
            continue
        if x.shape[1] < 2:
            continue
        corr = _abs_corr(x, method)
        np.fill_diagonal(corr, 0.0)
        profiles[name] = corr.max(axis=0)
    return profiles, skipped


def _scatters(
    root: Path, summary: dict, labels: Path | None, label_column: str | None, label_type: str
) -> dict[str, str]:
    """Figure name -> SVG scatter of the projection it was drawn from; figures with too many points keep the PNG."""
    from kpnf.plot import load_projection

    tools = {r["name"]: r["tool"].split()[0] for r in summary["representations"]}
    out = {}
    for name in summary["figures"]:
        fid = name.removesuffix(".png")
        # The figure is drawn on the representation's own projection; PCA only when it has no other.
        dirs = [root / "projections" / f"{m}_{fid}" for m in ("tsne", "umap", "pca")]
        source = next((d for d in dirs if d.is_dir()), None)
        if source is None:
            continue
        try:
            points, axes, _ = load_projection(
                source, labels=labels, label_column=label_column, label_type=label_type
            )
        except KpnfError:
            continue
        if points.height > MAX_SCATTER_POINTS:
            continue
        title = (
            f"composition {fid.removeprefix('comp__')}"
            if fid.startswith("comp__")
            else f"{fid} ({tools.get(fid, '')})"
        )
        out[name] = scatter(points, axes, title.replace(" ()", ""), label_column)
    return out


def _failed(root: Path) -> list[dict]:
    return [
        {"analysis": f.stem, "error": " ".join(f.read_text(encoding="utf-8").split())}
        for f in sorted((root / "failed").glob("*.failed"))
    ]


def _no_table(root: Path) -> list[dict]:
    return [{"name": f.stem.removeprefix("rep_")} for f in sorted((root / "no_table").glob("*.no_table"))]


# (title, intro, summary key, columns[, kind]); notices (error or warn) go first, and only when they have rows.
_NOTICES = [
    (
        "Failed steps",
        (
            "The data did not allow these steps; the steps that need them (analyses, figures, comparisons,"
            " compositions) were not run."
        ),
        "failed",
        [("analysis", "Step"), ("error", "Error")],
        "error",
    ),
    (
        "Representations without a feature table",
        (
            "These representations have no per-structure vector (e.g. distograms, contact maps, voxel grids)."
            " Their Eris artifacts are published under `representations/`; they are not part of the analyses."
        ),
        "no_table",
        [("name", "Name")],
        "warn",
    ),
]
_SECTIONS = [
    (
        "Representations",
        "",
        "representations",
        [
            ("name", "Name"),
            ("tool", "Tool"),
            ("command", "Command"),
            ("n_rows", "Rows"),
            ("n_cols", "Features"),
            ("sha256", "sha256"),
        ],
    ),
    (
        "Feature selection",
        "",
        "selection",
        [
            ("composition", "Composition"),
            ("block", "Block"),
            ("n_in", "In"),
            ("n_kept", "Kept"),
            ("dropped", "Dropped (reason: n)"),
        ],
    ),
    (
        "Compositions",
        "",
        "compositions",
        [
            ("name", "Name"),
            ("blocks", "Blocks (features)"),
            ("n_rows", "Rows"),
            ("n_cols", "Columns"),
            ("scaling", "Scaling"),
            ("alignment", "Alignment"),
            ("dropped_ids", "Ids dropped"),
        ],
    ),
    (
        "Projections (PCA)",
        "",
        "projections",
        [
            ("id", "Id"),
            ("n_components", "Components"),
            ("pc1", "PC1"),
            ("pc2", "PC2"),
            ("cumulative", "Cumulative"),
        ],
    ),
    (
        "Representation comparisons",
        "",
        "comparisons",
        [
            ("x", "X"),
            ("y", "Y"),
            ("n", "n"),
            ("cka_linear", "CKA (linear)"),
            ("cca_1", "CCA r1"),
            ("mantel_r", "Mantel r"),
            ("mantel_p", "Mantel p"),
            ("distance_rho", "Distance rho"),
            ("procrustes", "Procrustes"),
        ],
    ),
]


def _sections(summary: dict, charts: dict[str, str]) -> list[dict]:
    """Notices (only when they have rows), then every section, with its cells already formatted."""
    specs = [(t, i, k, c, kind) for t, i, k, c, kind in _NOTICES if summary[k]]
    specs += [(t, i, k, c, "") for t, i, k, c in _SECTIONS]
    out = []
    for n, (title, intro, key, columns, kind) in enumerate(specs):
        rows = summary[key]
        out.append(
            {
                "id": f"s{n}",
                "title": title,
                "intro": intro,
                "kind": kind,
                # Numeric columns are right-aligned, header included.
                "columns": [
                    {"title": t, "num": any(isinstance(r.get(k), int | float) for r in rows)}
                    for k, t in columns
                ],
                "rows": [[_fmt(r.get(k)) for k, _ in columns] for r in rows],
                "chart": Markup(charts[title]) if charts.get(title) else None,
            }
        )
    return out


def _stats(summary: dict) -> list[dict]:
    generated_failed = [f for f in summary["failed"] if f["analysis"].startswith("rep_")]
    counts = [
        (
            len(summary["representations"]) + len(summary["no_table"]) + len(generated_failed),
            "representations",
        ),
        (len(summary["representations"]), "analysed"),
        (len(summary["compositions"]), "compositions"),
        (len(summary["comparisons"]), "comparisons"),
        (len(summary["failed"]), "failed steps"),
    ]
    return [{"n": n, "label": label, "bad": label == "failed steps" and n > 0} for n, label in counts]


def _b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


_ASSETS = Path(__file__).parent / "assets"
_LOGOS = ["krenai", "krenai-dark", "peaccel"]
_ENV = jinja2.Environment(
    loader=jinja2.FileSystemLoader(_ASSETS),
    autoescape=jinja2.select_autoescape(["html.j2"], default_for_string=False),
    trim_blocks=True,
    lstrip_blocks=True,
    keep_trailing_newline=True,
)
# `code` spans in section intros; pipes escaped in markdown table cells.
_ENV.filters["code"] = lambda text: Markup(re.sub(r"`([^`]+)`", r"<code>\1</code>", str(escape(text))))
_ENV.filters["md_cell"] = lambda cell: cell.replace("|", "\\|")


def _render(
    title: str, summary: dict, figures_dir: Path, charts: dict[str, str], scatters: dict[str, str]
) -> tuple[str, str]:
    """report.md and report.html."""
    sections = _sections(summary, charts)
    figures = [
        {"name": n, "svg": Markup(scatters[n])}
        if n in scatters
        else {"name": n, "svg": None, "png": _b64(figures_dir / n)}
        for n in summary["figures"]
    ]
    md = _ENV.get_template("report.md.j2").render(title=title, sections=sections, figures=figures)
    page = _ENV.get_template("report.html.j2").render(
        title=title,
        sections=sections,
        figures=figures,
        overview=Markup(metro_svg(summary)),
        stats=_stats(summary),
        logos={n: _b64(_ASSETS / f"{n}.webp") for n in _LOGOS},
        css=Markup((_ASSETS / "report.css").read_text(encoding="utf-8")),
        js=Markup((_ASSETS / "report.js").read_text(encoding="utf-8")),
    )
    return md, page


def build_report(
    results_dir: str | Path,
    out_dir: str | Path,
    *,
    title: str = "kaleidoprot-nf report",
    labels: str | Path | None = None,
    label_column: str | None = None,
    label_type: str = "auto",
) -> dict:
    root, out_dir = Path(results_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    recorder = Recorder("report", {"title": title, "label_column": label_column, "label_type": label_type})
    summary = {
        "representations": _representations(root),
        "projections": _projections(root),
        "comparisons": _comparisons(root),
        "selection": _selections(root),
        "compositions": _compositions(root),
        "figures": sorted(p.name for p in (root / "figures").glob("*.png")),
        "failed": _failed(root),
        "no_table": _no_table(root),
    }
    threshold, method = _selection_settings(root)
    profiles, too_wide = _redundancy(root, method)
    summary["redundancy"] = [
        {
            "name": n,
            "n_features": int(v.size),
            "median": float(np.median(v)),
            "above_threshold": None if threshold is None else float((v > threshold).mean()),
        }
        for n, v in profiles.items()
    ]
    charts = {
        "Representations": redundancy_violins(profiles, threshold, too_wide),
        "Feature selection": selection_bars(summary["selection"]),
        "Compositions": composition_bars(summary["compositions"], block_origins(summary)),
        "Representation comparisons": similarity_heatmap(summary["comparisons"]),
    }
    # Copy the figures next to the report so the directory is self-contained.
    (out_dir / "figures").mkdir(exist_ok=True)
    for name in summary["figures"]:
        shutil.copyfile(root / "figures" / name, out_dir / "figures" / name)
    scatters = _scatters(root, summary, Path(labels) if labels else None, label_column, label_type)
    md, page = _render(title, summary, root / "figures", charts, scatters)
    report_md = out_dir / "report.md"
    report_md.write_text(md, encoding="utf-8")
    report_html = out_dir / "report.html"
    report_html.write_text(page, encoding="utf-8")
    summary_json = out_dir / "summary.json"
    summary_json.write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    recorder.write(
        report_md,
        inputs=sorted(p for p in root.rglob("*") if p.is_file()) + ([Path(labels)] if labels else []),
        outputs=[(report_md, {}), (report_html, {}), (summary_json, {})],
        extensions={k: len(v) for k, v in summary.items()},
    )
    return summary
