from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from kpnf.charts import scatter
from kpnf.cli import EXIT_DATA, EXIT_OK, main
from kpnf.concat import concat_blocks
from kpnf.external import import_table
from kpnf.io import KpnfError
from kpnf.metro import metro_svg
from kpnf.plot import load_projection, plot_projection
from kpnf.provenance import sha256
from kpnf.report import build_report
from kpnf.select import SelectionSettings, select_block


def _eda(df: pl.DataFrame, folder: Path) -> Path:
    """Minimal stand-in for `ruddy inspect univariate` output (columns.csv + numeric_statistics.csv)."""
    folder.mkdir()
    rows, stats = [], []
    for c in df.columns:
        col = df.get_column(c)
        if c == "id":
            continue
        rows.append(
            {
                "column": c,
                "missing_fraction": col.null_count() / df.height,
                "is_constant": col.drop_nulls().n_unique() <= 1,
            }
        )
        stats.append({"column": c, "variance": col.var()})
    pl.DataFrame(rows).write_csv(folder / "columns.csv")
    pl.DataFrame(stats).write_csv(folder / "numeric_statistics.csv")
    return folder


@pytest.fixture
def block(tmp_path: Path) -> tuple[Path, Path]:
    rng = np.random.default_rng(0)
    n = 40
    a = rng.normal(size=n)
    df = pl.DataFrame(
        {
            "id": [f"s{i}" for i in range(n)],
            "a": a,
            "a_copy": a * 3 + 1,  # redundant with a (|rho| = 1)
            "b": rng.normal(size=n),
            "const": np.ones(n),
            "near": np.r_[np.zeros(n - 1), 1.0],  # 39 zeros and a single 1: mode fraction 0.975
            "holes": [None if i % 4 == 0 else float(i) for i in range(n)],
        }
    )
    path = tmp_path / "m.parquet"
    df.write_parquet(path)
    return path, _eda(df, tmp_path / "eda")


def test_select_reasons(block, tmp_path):
    matrix, eda = block
    out, rep = tmp_path / "sel.parquet", tmp_path / "sel.csv"
    summary = select_block(matrix, eda, out, rep, settings=SelectionSettings(near_constant=0.95))
    report = {r["feature"]: r for r in pl.read_csv(rep).iter_rows(named=True)}
    assert report["holes"]["reason"] == "missing"
    assert report["const"]["reason"] == "constant"
    assert report["near"]["reason"] == "near_constant"
    # a_copy has 9x the variance of a, so it is visited first and a becomes the redundant one.
    assert report["a"]["reason"] == "redundant" and report["a"]["redundant_with"] == "a_copy"
    assert pl.read_parquet(out).columns == ["id", "a_copy", "b"]
    assert summary["n_features_kept"] == 2
    side = json.loads((tmp_path / "sel.parquet.provenance.json").read_text())
    assert side["schema_version"] == "provenance/1" and side["command"] == "select"


def test_select_rejects_foreign_eda(block, tmp_path):
    matrix, _ = block
    other = _eda(pl.DataFrame({"id": ["x"], "zzz": [1.0]}), tmp_path / "eda2")
    with pytest.raises(KpnfError, match="does not describe"):
        select_block(matrix, other, tmp_path / "o.parquet", tmp_path / "o.csv", settings=SelectionSettings())


def test_select_rejects_stale_eda(block, tmp_path):
    matrix, eda = block
    sidecar = eda.with_name("eda.provenance.json")
    sidecar.write_text(json.dumps({"inputs": [{"path": "m.parquet", "sha256": "0" * 64}]}))
    with pytest.raises(KpnfError, match="different matrix"):
        select_block(matrix, eda, tmp_path / "o.parquet", tmp_path / "o.csv", settings=SelectionSettings())
    sidecar.write_text(json.dumps({"inputs": [{"path": "m.parquet", "sha256": sha256(matrix)}]}))
    select_block(matrix, eda, tmp_path / "o.parquet", tmp_path / "o.csv", settings=SelectionSettings())


def _write(path: Path, ids, **cols) -> Path:
    pl.DataFrame({"id": ids, **cols}).write_csv(path)
    return path


def test_concat_prefix_order_and_block_scaling(tmp_path):
    x = _write(tmp_path / "x.csv", ["a", "b", "c"], p_0=[1.0, 2.0, 3.0], p_1=[0.0, 1.0, 5.0])
    y = _write(
        tmp_path / "y.csv", ["c", "a", "b"], p_0=[9.0, 1.0, 4.0]
    )  # same ids, other order, same column name
    out = tmp_path / "comp.parquet"
    summary = concat_blocks([("emb", x), ("desc", y)], out, scaling="block")
    df = pl.read_parquet(out)
    assert df.columns == ["id", "emb__p_0", "emb__p_1", "desc__p_0"]
    assert df["id"].to_list() == ["a", "b", "c"]
    assert df.filter(pl.col("id") == "c")["desc__p_0"][0] > 0  # aligned by id, not by position
    # block scaling: each block's columns sum to the same total variance (1)
    assert np.isclose(df.select("emb__p_0", "emb__p_1").to_numpy().var(axis=0, ddof=1).sum(), 1.0)
    assert np.isclose(df["desc__p_0"].var(), 1.0)
    assert summary["blocks"][1] == {"block": "desc", "n_features": 1, "first_column": 2, "last_column": 2}
    assert (tmp_path / "comp.blocks.json").is_file()


def test_concat_strict_vs_partial(tmp_path):
    x = _write(tmp_path / "x.csv", ["a", "b", "c"], f=[1.0, 2.0, 4.0])
    y = _write(tmp_path / "y.csv", ["a", "b", "d"], g=[1.0, 3.0, 2.0])
    with pytest.raises(KpnfError, match="do not share the same ids"):
        concat_blocks([("x", x), ("y", y)], tmp_path / "s.parquet")
    summary = concat_blocks([("x", x), ("y", y)], tmp_path / "p.parquet", alignment="partial")
    assert summary["n_rows"] == 2 and summary["dropped_ids"] == {"x": ["c"], "y": ["d"]}


def test_concat_refuses_missing_values(tmp_path):
    x = _write(tmp_path / "x.csv", ["a", "b"], f=[1.0, None])
    y = _write(tmp_path / "y.csv", ["a", "b"], g=[1.0, 3.0])
    with pytest.raises(KpnfError, match="does not impute"):
        concat_blocks([("x", x), ("y", y)], tmp_path / "o.parquet")


def test_concat_drops_ruddy_row_index(tmp_path):
    scores = _write(
        tmp_path / "pca_scores.csv", ["a", "b", "c"], source_row_index=[0, 1, 2], PC1=[1.0, 2.0, 0.0]
    )
    y = _write(tmp_path / "y.csv", ["a", "b", "c"], g=[1.0, 3.0, 2.0])
    concat_blocks([("pca", scores), ("y", y)], tmp_path / "o.parquet")
    assert pl.read_parquet(tmp_path / "o.parquet").columns == ["id", "pca__PC1", "y__g"]


def test_cli_exit_codes_and_stage_manifest(tmp_path, capsys):
    m = tmp_path / "manifest.csv"
    m.write_text("id,path,chain\nx,/data/a/1abc.pdb,A\ny,rel/2xyz.pdb,B\n")
    assert main(["stage-manifest", str(m), "--prefix", "s/", "--out", str(tmp_path / "local.csv")]) == EXIT_OK
    local = pl.read_csv(tmp_path / "local.csv")
    assert local["path"].to_list() == ["s/1abc.pdb", "s/2xyz.pdb"] and local["chain"].to_list() == ["A", "B"]
    m.write_text("id,path\nx,/a/1abc.pdb\ny,/b/1abc.pdb\n")
    assert main(["stage-manifest", str(m), "--out", str(tmp_path / "l2.csv")]) == EXIT_DATA
    m.write_text("id,path\nx,/a/1abc.pdb\n")
    (tmp_path / "seqs.csv").write_text("id,sequence\nx,AC\ny,DE\n")
    staged = [
        "stage-manifest",
        str(m),
        "--out",
        str(tmp_path / "l3.csv"),
        "--input",
        str(tmp_path / "seqs.csv"),
    ]
    assert main(staged) == EXIT_DATA
    assert "1 ids of" in capsys.readouterr().err
    assert main(["concat", "--block", "bad", "--out", "x.parquet"]) == EXIT_DATA
    assert main(["select"]) == 2


def test_report_lists_failed_steps(tmp_path):
    (tmp_path / "res" / "failed").mkdir(parents=True)
    (tmp_path / "res" / "failed" / "pca_motif.failed").write_text("Error: needs 2 finite rows | x\n")
    summary = build_report(tmp_path / "res", tmp_path / "out")
    assert summary["failed"] == [{"analysis": "pca_motif", "error": "Error: needs 2 finite rows | x"}]
    md = (tmp_path / "out" / "report.md").read_text()
    assert "## Failed steps" in md and "rows \\| x" in md
    page = (tmp_path / "out" / "report.html").read_text()
    assert re.search(r'class="error">\s*<h2>Failed steps', page) and "rows | x" in page


def test_report_lists_representations_without_table(tmp_path):
    (tmp_path / "res" / "no_table").mkdir(parents=True)
    (tmp_path / "res" / "no_table" / "rep_distogram.no_table").write_text("cannot be tabulated\n")
    summary = build_report(tmp_path / "res", tmp_path / "out")
    assert summary["no_table"] == [{"name": "distogram"}] and summary["failed"] == []
    assert "## Representations without a feature table" in (tmp_path / "out" / "report.md").read_text()
    page = (tmp_path / "out" / "report.html").read_text()
    assert "<b>1</b>representations" in page and "<b>0</b>analysed" in page


def test_report_skips_artifacts_and_records_inputs(tmp_path):
    reps = tmp_path / "res" / "representations"
    reps.mkdir(parents=True)
    for out in ("eris_contact.csv", "eris_contact_artifacts"):
        side = {"tool": {"name": "eris"}, "outputs": [{"path": out, "sha256": "a" * 64}]}
        (reps / f"{out}.provenance.json").write_text(json.dumps(side))
    summary = build_report(tmp_path / "res", tmp_path / "out")
    assert [r["name"] for r in summary["representations"]] == ["eris_contact"]
    side = json.loads((tmp_path / "out" / "report.md.provenance.json").read_text())
    assert len(side["inputs"]) == 2


def test_metro_draws_runs_failures_and_compositions():
    summary = {
        "representations": [{"name": "a", "tool": "sylphy 1.2.2"}, {"name": "b", "tool": "roxy 0.4.0"}],
        "failed": [{"analysis": "pca_b"}, {"analysis": "rep_c"}],
        "no_table": [{"name": "d"}],
        "selection": [{"composition": "ab", "block": "b"}],
        "projections": [{"id": "block__ab__a"}],
        "compositions": [{"name": "ab", "n_cols": 9, "parts": [["a", 3], ["b", 6]]}],
    }
    svg = metro_svg(summary)
    assert svg.startswith("<svg") and svg.count('stroke="#dc2626"') == 2 + 1  # pca_b, rep_c, legend
    assert "PCA 3" in svg and "select 6" in svg and "artifacts only" in svg and ">ab<" in svg


def test_plot_reads_umap_coordinates(tmp_path):
    d = tmp_path / "umap_a"
    d.mkdir()
    pl.DataFrame(
        {"id": ["s1", "s2"], "source_row_index": [0, 1], "component_1": [0.1, 0.4], "component_2": [1.0, 0.2]}
    ).write_csv(d / "projection_coordinates.csv")
    assert plot_projection(d, tmp_path / "a.png", title="a")["n_points"] == 2
    assert (tmp_path / "a.png").is_file()


def test_continuous_labels(tmp_path):
    d = tmp_path / "pca_a"
    d.mkdir()
    (d / "pca_scores.csv").write_text("id,PC1,PC2\ns1,0,0\ns2,1,1\ns3,2,0\n")
    labels = tmp_path / "labels.csv"
    labels.write_text("id,ph,cluster,family\ns1,4.5,1,a\ns2,7.25,2,b\n")  # s3 unlabelled
    kind = {
        (col, t): load_projection(d, labels=labels, label_column=col, label_type=t)[0].schema["label"]
        for col, t in [("ph", "auto"), ("cluster", "auto"), ("cluster", "continuous"), ("ph", "categorical")]
    }
    assert kind == {
        ("ph", "auto"): pl.Float64,
        ("cluster", "auto"): pl.String,  # integer codes stay categorical unless asked
        ("cluster", "continuous"): pl.Float64,
        ("ph", "categorical"): pl.String,
    }
    with pytest.raises(KpnfError, match="not numeric"):
        load_projection(d, labels=labels, label_column="family", label_type="continuous")
    summary = plot_projection(d, tmp_path / "a.png", title="a", labels=labels, label_column="ph")
    assert summary == {"n_points": 3, "n_unlabelled": 1}
    points, axes, _ = load_projection(d, labels=labels, label_column="ph")
    svg = scatter(points, axes, "a", "ph")
    assert "<title>s2 · 7.25</title>" in svg and "<title>s3 · (no label)</title>" in svg
    assert ">4.5<" in svg and ">7.25<" in svg  # colour bar ends


def test_import_external_table(tmp_path):
    (tmp_path / "input.csv").write_text("id,sequence\ns1,MK\ns2,MA\n")
    src = tmp_path / "mine.tsv"
    src.write_text("seq_id\tf1\tf2\ns1\t0.1\t2\ns2\t0.3\t4\n")
    res = tmp_path / "res" / "representations"
    res.mkdir(parents=True)
    out = res / "mine.parquet"
    assert import_table(src, out, id_column="seq_id", input_table=tmp_path / "input.csv") == {
        "n_rows": 2,
        "n_cols": 2,
    }
    assert pl.read_parquet(out).columns == ["id", "f1", "f2"]
    summary = build_report(tmp_path / "res", tmp_path / "out")
    assert summary["representations"][0]["tool"] == "external"

    for text, msg in [
        ("seq_id\tf1\tname\ns1\t1\ta\ns2\t2\tb\n", "non-numeric"),
        ("seq_id\tf1\ns1\t1\ns1\t2\n", "duplicated ids"),
        ("seq_id\tf1\ns1\t1\ns3\t2\n", "alignment: partial"),
    ]:
        src.write_text(text)
        with pytest.raises(KpnfError, match=msg):
            import_table(src, tmp_path / "x.parquet", id_column="seq_id", input_table=tmp_path / "input.csv")


def test_report_charts(block, tmp_path):
    matrix, eda = block
    res = tmp_path / "res"
    (res / "representations").mkdir(parents=True)
    (res / "selection").mkdir()
    shutil.copy(matrix, res / "representations" / "m.parquet")
    select_block(
        matrix,
        eda,
        res / "selection" / "c__m.selected.parquet",
        res / "selection" / "c__m.selection.csv",
        settings=SelectionSettings(max_missing=0.5),
    )
    (res / "comparisons" / "cmp_m__n").mkdir(parents=True)
    (res / "comparisons" / "cmp_m__n" / "cka.csv").write_text("kernel,cka\nlinear,0.42\n")
    (res / "projections" / "pca_m").mkdir(parents=True)
    (res / "projections" / "pca_m" / "pca_scores.csv").write_text("id,PC1,PC2\ns1,0.1,1\ns2,0.5,-1\n")
    (res / "figures").mkdir()
    (res / "figures" / "m.png").write_bytes(b"png")
    (tmp_path / "labels.csv").write_text("id,family\ns1,globin\ns2,kunitz\n")
    summary = build_report(res, tmp_path / "out", labels=tmp_path / "labels.csv", label_column="family")
    assert summary["redundancy"][0]["name"] == "m"
    assert summary["redundancy"][0]["above_threshold"] > 0  # a and a_copy
    assert summary["selection"][0]["reasons"]["redundant"] == 1
    page = (tmp_path / "out" / "report.html").read_text()
    assert "<title>s2 · kunitz</title>" in page  # the scatter is drawn from the scores, not the PNG
    for label in (
        "Largest |rho| of each feature",
        "Features kept and dropped",
        "Similarity between representations",
        "Projection m",
    ):
        assert f'aria-label="{label}' in page
