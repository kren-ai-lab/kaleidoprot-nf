"""Small inline SVG charts for the HTML report: selection outcome, composition make-up, similarity between
representations and feature redundancy. Colours of text and lines follow the report's light/dark theme."""

from __future__ import annotations

from html import escape

import matplotlib
import numpy as np
import polars as pl
from matplotlib.colors import to_hex

from kpnf.plot import CMAP

REASON_COLOURS = {
    "kept": "#16a34a",
    "redundant": "#f59e0b",
    "near_constant": "#a8a29e",
    "constant": "#78716c",
    "missing": "#6366f1",
    "max_features": "#ec4899",
}
ORIGIN_COLOURS = {"raw": "#64748b", "PCA": "#0ea5e9", "select": "#16a34a"}

_LABEL_W, _BAR_W, _ROW = 250, 460, 34


def _svg(width: int, height: int, label: str, parts: list[str]) -> str:
    return (
        f'<svg class="chart" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" '
        f'aria-label="{escape(label)}">' + "".join(parts) + "</svg>"
    )


def _legend(items: list[tuple[str, str]], y: int) -> list[str]:
    out, x = [], 0
    for name, colour in items:
        out.append(f'<rect x="{x}" y="{y - 9}" width="10" height="10" rx="2" fill="{colour}"/>')
        out.append(f'<text x="{x + 14}" y="{y}" class="small">{escape(name)}</text>')
        x += 24 + 7 * len(name)
    return out


def _stacked(
    rows: list[tuple[str, str, list[tuple[str, int, str]]]], legend: list[tuple[str, str]], label: str
) -> str:
    """rows: (label, right-hand note, [(segment name, n, colour)]); every bar spans the full width."""
    parts = []
    for i, (name, note, segments) in enumerate(rows):
        y = 8 + i * _ROW
        parts.append(f'<text x="0" y="{y + 15}" class="name">{escape(name)}</text>')
        total = sum(n for _, n, _ in segments) or 1
        x = float(_LABEL_W)
        for seg, n, colour in segments:
            w = _BAR_W * n / total
            if w <= 0:
                continue
            parts.append(
                f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="20" fill="{colour}">'
                f"<title>{escape(seg)}: {n}</title></rect>"
            )
            if w > 34:
                parts.append(f'<text x="{x + 5:.1f}" y="{y + 14}" class="on-bar">{n}</text>')
            x += w
        parts.append(f'<text x="{_LABEL_W + _BAR_W + 10}" y="{y + 15}" class="small">{escape(note)}</text>')
    height = 8 + len(rows) * _ROW + 18
    return _svg(_LABEL_W + _BAR_W + 140, height, label, parts + _legend(legend, height - 4))


def selection_bars(selection: list[dict]) -> str:
    """One bar per selected block: features kept, then the dropped ones by reason."""
    if not selection:
        return ""
    used = ["kept"] + sorted({r for s in selection for r in s["reasons"]}, key=list(REASON_COLOURS).index)
    rows = [
        (
            f"{s['composition']} · {s['block']}",
            f"{s['n_in']} → {s['n_kept']}",
            [("kept", s["n_kept"], REASON_COLOURS["kept"])]
            + [(r, s["reasons"].get(r, 0), REASON_COLOURS[r]) for r in used[1:]],
        )
        for s in selection
    ]
    return _stacked(
        rows, [(r.replace("_", " "), REASON_COLOURS[r]) for r in used], "Features kept and dropped"
    )


def composition_bars(compositions: list[dict], origins: dict[str, list[tuple[str, str]]]) -> str:
    """One bar per composition, a segment per block sized by its features and coloured by how it entered."""
    if not compositions:
        return ""
    rows = []
    for c in compositions:
        how = dict(origins.get(c["name"], []))
        segments = [
            (f"{rep} ({how.get(rep, 'raw').split()[0]})", n, ORIGIN_COLOURS[how.get(rep, "raw").split()[0]])
            for rep, n in c["parts"]
        ]
        rows.append((c["name"], f"{c['n_cols']} features", segments))
    legend = [
        ("raw", ORIGIN_COLOURS["raw"]),
        ("PCA-reduced", ORIGIN_COLOURS["PCA"]),
        ("selected", ORIGIN_COLOURS["select"]),
    ]
    return _stacked(rows, legend, "Features each block brings to its composition")


def similarity_heatmap(comparisons: list[dict], key: str = "cka_linear") -> str:
    """Representation x representation matrix of one similarity in [0, 1] (linear CKA by default)."""
    values = {(c["x"], c["y"]): c.get(key) for c in comparisons}
    names = sorted({n for pair in values for n in pair})
    if len(names) < 2 or all(v is None for v in values.values()):
        return ""
    cell, left, top = 58, 170, 120
    parts = []
    for j, n in enumerate(names):
        x = left + j * cell + cell / 2
        parts.append(
            f'<text x="{x}" y="{top - 8}" class="small" transform="rotate(-40 {x} {top - 8})">{escape(n)}</text>'
        )
    for i, a in enumerate(names):
        y = top + i * cell
        parts.append(
            f'<text x="{left - 8}" y="{y + cell / 2 + 4}" class="name" text-anchor="end">{escape(a)}</text>'
        )
        for j, b in enumerate(names):
            x = left + j * cell
            v = None if a == b else values.get((a, b), values.get((b, a)))
            if v is None:  # the diagonal, or a pair that was not compared
                parts.append(
                    f'<rect x="{x + 1}" y="{y + 1}" width="{cell - 2}" height="{cell - 2}" rx="4" fill="none" '
                    'stroke="var(--line)"/>'
                )
                continue
            parts.append(
                f'<rect x="{x + 1}" y="{y + 1}" width="{cell - 2}" height="{cell - 2}" rx="4" fill="var(--accent)" '
                f'fill-opacity="{0.08 + 0.85 * max(0.0, min(1.0, v)):.2f}"><title>{escape(a)} · {escape(b)}: '
                f"{v:.3f}</title></rect>"
            )
            if a != b:
                parts.append(
                    f'<text x="{x + cell / 2}" y="{y + cell / 2 + 4}" text-anchor="middle" class="halo">{v:.2f}</text>'
                )
    size = left + len(names) * cell + 90  # room for the last rotated label
    return _svg(size, top + len(names) * cell + 10, "Similarity between representations (linear CKA)", parts)


def redundancy_violins(profiles: dict[str, np.ndarray], threshold: float | None, skipped: list[str]) -> str:
    """One violin per representation of each feature's largest |rho| with any other feature, on [0, 1]."""
    if not profiles:
        return ""
    left, width, row = 200, 460, 46
    grid = np.linspace(0, 1, 101)
    parts = []
    for i, (name, values) in enumerate(profiles.items()):
        cy = 30 + i * row + row / 2
        parts.append(f'<text x="0" y="{cy + 4}" class="name">{escape(name)}</text>')
        bw = max(1.06 * values.std() * values.size ** (-1 / 5), 0.02)
        density = np.exp(-0.5 * ((grid[:, None] - values[None, :]) / bw) ** 2).sum(axis=1)
        half = (row / 2 - 4) * density / density.max()
        xs = left + width * grid
        upper = " ".join(f"{x:.1f},{cy - h:.1f}" for x, h in zip(xs, half, strict=True))
        lower = " ".join(f"{x:.1f},{cy + h:.1f}" for x, h in zip(xs[::-1], half[::-1], strict=True))
        parts.append(
            f'<polygon points="{upper} {lower}" fill="var(--accent)" fill-opacity="0.35" stroke="var(--accent)">'
            f"<title>{escape(name)}: {values.size} features, median {np.median(values):.2f}</title></polygon>"
        )
        mx = left + width * float(np.median(values))
        parts.append(
            f'<line x1="{mx:.1f}" y1="{cy - 8}" x2="{mx:.1f}" y2="{cy + 8}" stroke="var(--fg)" stroke-width="2"/>'
        )
        note = f"{values.size} non-constant features"
        if threshold is not None:
            note += f" · {100 * float((values > threshold).mean()):.0f}% > {threshold:g}"
        parts.append(f'<text x="{left + width + 10}" y="{cy + 4}" class="small">{escape(note)}</text>')
    bottom = 30 + len(profiles) * row
    for t in (0, 0.25, 0.5, 0.75, 1):
        x = left + width * t
        parts.append(f'<line x1="{x}" y1="24" x2="{x}" y2="{bottom}" stroke="var(--line)"/>')
        parts.append(f'<text x="{x}" y="{bottom + 16}" class="small" text-anchor="middle">{t:g}</text>')
    if threshold is not None:
        x = left + width * threshold
        parts.append(
            f'<line x1="{x}" y1="18" x2="{x}" y2="{bottom}" stroke="#dc2626" stroke-dasharray="4 3" stroke-width="1.5"/>'
        )
        parts.append(
            f'<text x="{x}" y="12" class="small" text-anchor="middle">selection abs_rho {threshold:g}</text>'
        )
    if skipped:
        parts.append(
            f'<text x="0" y="{bottom + 36}" class="small">Not drawn (too many features): {escape(", ".join(skipped))}</text>'
        )
    return _svg(left + width + 260, bottom + (44 if skipped else 26), "Largest |rho| of each feature", parts)


# matplotlib's default cycle, so a label keeps its colour between the published PNG and the report.
_PALETTE = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
]
MAX_SCATTER_POINTS = 5000
_MISSING = "#bbbbbb"


def _colourbar(x: float, y: float, lo: float, hi: float, ramp, title: str | None) -> list[str]:
    """Vertical colour scale, high values on top; stacked rects since gradient ids would clash between scatters."""
    steps, h = 40, 160
    parts = [f'<text x="{x}" y="{y + 8}" class="small">{escape(title)}</text>'] if title else []
    top = y + 18
    for k in range(steps):
        v = hi - (hi - lo) * (k + 0.5) / steps
        parts.append(
            f'<rect x="{x}" y="{top + k * h / steps:.1f}" width="12" height="{h / steps + 0.5:.1f}" fill="{ramp(v)}"/>'
        )
    parts.append(f'<text x="{x + 16}" y="{top + 8}" class="small">{hi:.3g}</text>')
    parts.append(f'<text x="{x + 16}" y="{top + h}" class="small">{lo:.3g}</text>')
    return parts


def _ticks(lo: float, hi: float) -> list[float]:
    if hi <= lo:
        return [lo]
    step = 10 ** np.floor(np.log10((hi - lo) / 4))
    step *= next(m for m in (1, 2, 5, 10) if (hi - lo) / (step * m) <= 5)
    return [float(t) or 0.0 for t in np.arange(np.ceil(lo / step) * step, hi, step) if lo <= t <= hi]  # no -0


def _padded(v: np.ndarray) -> tuple[float, float]:
    margin = 0.05 * (float(np.ptp(v)) or 1.0)
    return float(v.min()) - margin, float(v.max()) + margin


def scatter(points: pl.DataFrame, axes: tuple[str, str], title: str, label_column: str | None) -> str:
    """2D projection as SVG: one circle per id (hover: id and label), coloured by label like the PNG."""
    w, h, left, top, pw, ph = 470, 360, 52, 30, 300, 280
    x, y = points.get_column("x").to_numpy(), points.get_column("y").to_numpy()
    ok = np.isfinite(x) & np.isfinite(y)
    if not ok.any():
        return ""
    (x0, x1), (y0, y1) = _padded(x[ok]), _padded(y[ok])

    def sx(v: float) -> float:
        return left + pw * (v - x0) / (x1 - x0)

    def sy(v: float) -> float:
        return top + ph * (1 - (v - y0) / (y1 - y0))

    parts = [f'<text x="{left + pw / 2}" y="16" class="name" text-anchor="middle">{escape(title)}</text>']
    parts.append(f'<rect x="{left}" y="{top}" width="{pw}" height="{ph}" fill="none" stroke="var(--line)"/>')
    for t in _ticks(x0, x1):
        parts.append(
            f'<text x="{sx(t):.1f}" y="{top + ph + 14}" class="small" text-anchor="middle">{t:g}</text>'
        )
    for t in _ticks(y0, y1):
        parts.append(f'<text x="{left - 5}" y="{sy(t) + 4:.1f}" class="small" text-anchor="end">{t:g}</text>')
    parts.append(
        f'<text x="{left + pw / 2}" y="{top + ph + 32}" class="small" text-anchor="middle">{escape(axes[0])}</text>'
    )
    parts.append(
        f'<text x="12" y="{top + ph / 2}" class="small" text-anchor="middle" '
        f'transform="rotate(-90 12 {top + ph / 2})">{escape(axes[1])}</text>'
    )
    ids = points.get_column("id").to_list()
    if "label" in points.columns and points.schema["label"] == pl.Float64:
        values = points.get_column("label").to_numpy()
        known = values[np.isfinite(values)]
        lo, hi = (float(known.min()), float(known.max())) if known.size else (0.0, 1.0)
        cmap = matplotlib.colormaps[CMAP]

        def ramp(v: float) -> str:
            return to_hex(cmap((v - lo) / (hi - lo) if hi > lo else 0.5))

        fills = [ramp(v) if np.isfinite(v) else _MISSING for v in values]
        tips = [f"{i} · {v:g}" if np.isfinite(v) else f"{i} · (no label)" for i, v in zip(ids, values)]
        levels = []
        parts += _colourbar(left + pw + 14, top + 4, lo, hi, ramp, label_column)
    else:
        labels = (
            points.get_column("label").fill_null("(no label)").to_list()
            if "label" in points.columns
            else None
        )
        levels = sorted(set(labels)) if labels else []
        colour = {lv: _PALETTE[i % len(_PALETTE)] for i, lv in enumerate(levels)}
        fills = [colour[lv] for lv in labels] if labels else [_PALETTE[0]] * len(ids)
        tips = [f"{i} · {lv}" for i, lv in zip(ids, labels)] if labels else [str(i) for i in ids]
    for i in np.flatnonzero(ok):
        c, tip = fills[i], tips[i]
        parts.append(
            f'<circle cx="{sx(x[i]):.1f}" cy="{sy(y[i]):.1f}" r="3.5" fill="{c}" fill-opacity="0.8">'
            f"<title>{escape(tip)}</title></circle>"
        )
    if levels and len(levels) <= 20:
        ly = top + 4
        if label_column:
            parts.append(
                f'<text x="{left + pw + 14}" y="{ly + 8}" class="small">{escape(label_column)}</text>'
            )
        for k, lv in enumerate(levels):
            yy = ly + 24 + 16 * k
            parts.append(f'<circle cx="{left + pw + 19}" cy="{yy - 4}" r="4" fill="{colour[lv]}"/>')
            parts.append(f'<text x="{left + pw + 28}" y="{yy}" class="small">{escape(lv)}</text>')
    return _svg(w, h, f"Projection {title}", parts)
