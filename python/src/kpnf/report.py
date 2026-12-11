"""Aggregate the pipeline outputs into ``report.md``, a self-contained ``report.html`` and ``summary.json``.

Expected layout of ``results_dir`` (the pipeline stages everything under these names):

- ``representations/<rep>.<ext>.provenance.json`` sidecars of each representation matrix
- ``projections/pca_<id>/`` Ruddy PCA directories (``pca_variance.csv``)
- ``comparisons/cmp_<a>__<b>/`` ``ruddy analyze representation`` directories
- ``selection/<comp>__<rep>.selection.csv`` selection reports
- ``compositions/<comp>.blocks.json`` block maps written by ``kpnf concat``
- ``figures/<id>.png``
"""

from __future__ import annotations

import base64
import html
import json
import re
import shutil
from pathlib import Path
from typing import Any

import polars as pl

from kpnf.metro import metro_svg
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


def _sections(summary: dict) -> list[tuple[str, str, list[dict], list[tuple[str, str]], str]]:
    notices = [(t, i, summary[k], c, kind) for t, i, k, c, kind in _NOTICES if summary[k]]
    return notices + [(t, i, summary[k], c, "") for t, i, k, c in _SECTIONS]


def _md_table(rows: list[dict], columns: list[tuple[str, str]]) -> str:
    if not rows:
        return "_none_\n"
    head = "| " + " | ".join(t for _, t in columns) + " |\n|" + "---|" * len(columns) + "\n"
    body = "".join(
        "| " + " | ".join(_fmt(r.get(k)).replace("|", "\\|") for k, _ in columns) + " |\n" for r in rows
    )
    return head + body


def _markdown(title: str, summary: dict) -> str:
    md = [f"# {title}\n"]
    for heading, intro, rows, columns, _ in _sections(summary):
        md.append(f"\n## {heading}\n\n" + (f"{intro}\n\n" if intro else "") + _md_table(rows, columns))
    md.append("\n## Figures\n\n")
    md.extend(f"### {n.removesuffix('.png')}\n\n![{n}](figures/{n})\n\n" for n in summary["figures"])
    return "".join(md)


def _html(title: str, summary: dict, figures_dir: Path) -> str:
    e = html.escape
    sections = _sections(summary)
    nav, body = [], []
    for i, (heading, intro, rows, columns, kind) in enumerate(sections):
        cls = f' class="{kind}"' if kind else ""
        nav.append(f'<a href="#s{i}"{cls}>{e(heading)}</a>')
        # Numeric columns are right-aligned, header included.
        num = [
            ' class="num"' if any(isinstance(r.get(k), int | float) for r in rows) else "" for k, _ in columns
        ]
        table = (
            '<p class="none">None</p>'
            if not rows
            else '<div class="scroll"><table><thead><tr>'
            + "".join(f"<th{n}>{e(t)}</th>" for n, (_, t) in zip(num, columns, strict=True))
            + "</tr></thead><tbody>"
            + "".join(
                "<tr>"
                + "".join(f"<td{n}>{e(_fmt(r.get(k)))}</td>" for n, (k, _) in zip(num, columns, strict=True))
                + "</tr>"
                for r in rows
            )
            + "</tbody></table></div>"
        )
        intro_html = "<p>" + re.sub(r"`([^`]+)`", r"<code>\1</code>", e(intro)) + "</p>" if intro else ""
        body.append(f'<section id="s{i}"{cls}><h2>{e(heading)}</h2>{intro_html}{table}</section>')
    nav.append('<a href="#figures">Figures</a>')
    metro = metro_svg(summary)
    if metro:
        nav.insert(0, '<a href="#overview">Overview</a>')
        body.insert(0, f'<section id="overview"><h2>Overview</h2><div class="scroll">{metro}</div></section>')
    figures = "".join(
        f'<figure><img alt="{e(n)}" src="data:image/png;base64,'
        f'{base64.b64encode((figures_dir / n).read_bytes()).decode()}"></figure>'
        for n in summary["figures"]
    )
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
    stats = "".join(
        f'<div class="stat{" bad" if label == "failed steps" and n else ""}"><b>{n}</b>{label}</div>'
        for n, label in counts
    )
    logos = {n: base64.b64encode((_ASSETS / f"{n}.webp").read_bytes()).decode() for n in _LOGOS}
    return _HTML.format(
        **logos,
        title=e(title),
        nav="".join(nav),
        stats=stats,
        body="".join(body),
        figures=figures or '<p class="none">None</p>',
    )


_ASSETS = Path(__file__).parent / "assets"
_LOGOS = ["krenai", "krenai-dark", "peaccel"]
_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>
:root {{ --bg: #fafaf9; --fg: #1c1917; --muted: #78716c; --line: #e7e5e4; --card: #fff; --accent: #4f46e5;
  --warn-bg: #fffbeb; --warn-line: #f59e0b; --bad: #b91c1c; --bad-bg: #fef2f2; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --bg: #1c1917; --fg: #f5f5f4; --muted: #a8a29e; --line: #44403c; --card: #292524; --accent: #a5b4fc;
  --warn-bg: #3a2e12; --warn-line: #d97706; --bad: #f87171; --bad-bg: #3b1d1d; }}
  :root:not([data-theme="light"]) .light {{ display: none; }} :root:not([data-theme="light"]) .dark {{ display: inline; }} }}
:root[data-theme="dark"] {{ --bg: #1c1917; --fg: #f5f5f4; --muted: #a8a29e; --line: #44403c; --card: #292524; --accent: #a5b4fc;
  --warn-bg: #3a2e12; --warn-line: #d97706; --bad: #f87171; --bad-bg: #3b1d1d; }}
:root[data-theme="dark"] .light {{ display: none; }} :root[data-theme="dark"] .dark {{ display: inline; }}
.dark {{ display: none; }}
header {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 16px; margin-bottom: 16px; }}
header h1 {{ margin: 0; }}
.logos {{ display: flex; align-items: center; gap: 20px; }}
.logos img {{ height: 40px; vertical-align: middle; }}
nav button {{ margin-top: 16px; width: 100%; padding: 6px 8px; border: 1px solid var(--line); border-radius: 6px;
  background: var(--card); color: var(--fg); font: inherit; cursor: pointer; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: var(--bg); color: var(--fg); font: 15px/1.5 system-ui, sans-serif; }}
nav {{ position: fixed; inset: 0 auto 0 0; width: 230px; padding: 24px 16px; border-right: 1px solid var(--line);
  overflow-y: auto; }}
nav strong {{ display: block; margin-bottom: 12px; }}
nav a {{ display: block; padding: 4px 8px; border-radius: 6px; color: var(--fg); text-decoration: none; }}
nav a:hover {{ background: var(--line); }}
nav a.warn::before, nav a.error::before {{ content: "\\25B2  "; color: var(--warn-line); }}
nav a.error::before {{ color: var(--bad); }}
main {{ margin-left: 230px; padding: 32px 40px; max-width: 1200px; }}
h1 {{ margin: 0 0 16px; font-size: 26px; }}
h2 {{ font-size: 19px; margin: 0 0 12px; }}
.stats {{ display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 28px; }}
.stat {{ background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 10px 16px;
  color: var(--muted); }}
.stat b {{ display: block; font-size: 22px; color: var(--fg); }}
.stat.bad b {{ color: var(--bad); }}
section {{ background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 20px;
  margin-bottom: 20px; }}
section.warn {{ background: var(--warn-bg); border-left: 4px solid var(--warn-line); }}
section.error {{ background: var(--bad-bg); border-left: 4px solid var(--bad); }}
.scroll {{ overflow-x: auto; }}
table {{ border-collapse: collapse; width: 100%; font-size: 14px; }}
th, td {{ text-align: left; padding: 6px 10px; border-bottom: 1px solid var(--line); vertical-align: top; }}
th {{ color: var(--muted); font-weight: 600; white-space: nowrap; }}
th.num, td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
tbody tr:hover {{ background: color-mix(in srgb, var(--accent) 6%, transparent); }}
code {{ font-size: 13px; }}
.metro text {{ fill: var(--fg); font-size: 13px; }}
.metro .head {{ fill: var(--muted); font-weight: 600; }}
.metro .small {{ fill: var(--muted); font-size: 11px; }}
.metro .name {{ font-weight: 600; }}
.metro .halo {{ paint-order: stroke; stroke: var(--card); stroke-width: 4px; }}
.none {{ color: var(--muted); font-style: italic; margin: 0; }}
.figures {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(420px, 1fr)); gap: 16px; }}
figure {{ margin: 0; background: #fff; border: 1px solid var(--line); border-radius: 8px; padding: 8px; }}
figure img {{ width: 100%; display: block; }}
@media (max-width: 800px) {{ nav {{ display: none; }} main {{ margin: 0; padding: 16px; }}
  .figures {{ grid-template-columns: 1fr; }} }}
</style></head><body>
<nav><strong>{title}</strong>{nav}<button id="theme" type="button">Toggle theme</button></nav>
<main><header><h1>{title}</h1><div class="logos">
<a href="https://krenai.cl"><img class="light" alt="Kren-AI Lab" src="data:image/webp;base64,{krenai}"><img class="dark" alt="Kren-AI Lab" src="data:image/webp;base64,{krenai-dark}"></a>
<a href="https://www.peaccel.com"><img alt="PEACCEL" src="data:image/webp;base64,{peaccel}"></a></div></header><div class="stats">{stats}</div>{body}
<section id="figures"><h2>Figures</h2><div class="figures">{figures}</div></section></main>
<script>
// Light/dark selector; follows the system until the reader picks one, remembered per browser when storage works.
const root = document.documentElement;
try {{ const t = localStorage.getItem("kpnf-theme"); if (t) root.dataset.theme = t; }} catch (e) {{}}
document.getElementById("theme").addEventListener("click", () => {{
  const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  root.dataset.theme = dark ? "light" : "dark";
  try {{ localStorage.setItem("kpnf-theme", root.dataset.theme); }} catch (e) {{}}
}});
</script>
</body></html>
"""


def build_report(
    results_dir: str | Path, out_dir: str | Path, *, title: str = "kaleidoprot-nf report"
) -> dict:
    root, out_dir = Path(results_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    recorder = Recorder("report", {"title": title})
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
    # Copy the figures next to the report so the directory is self-contained.
    (out_dir / "figures").mkdir(exist_ok=True)
    for name in summary["figures"]:
        shutil.copyfile(root / "figures" / name, out_dir / "figures" / name)
    report_md = out_dir / "report.md"
    report_md.write_text(_markdown(title, summary), encoding="utf-8")
    report_html = out_dir / "report.html"
    report_html.write_text(_html(title, summary, root / "figures"), encoding="utf-8")
    summary_json = out_dir / "summary.json"
    summary_json.write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    recorder.write(
        report_md,
        inputs=sorted(p for p in root.rglob("*") if p.is_file()),
        outputs=[(report_md, {}), (report_html, {}), (summary_json, {})],
        extensions={k: len(v) for k, v in summary.items()},
    )
    return summary
