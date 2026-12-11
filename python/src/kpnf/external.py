"""Bring in a representation computed outside the pipeline: a table with an id column and numeric features."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from kpnf.io import KpnfError, read_table, split_matrix, write_table
from kpnf.provenance import Recorder


def import_table(
    table: str | Path,
    out: str | Path,
    *,
    id_column: str = "id",
    input_table: str | Path | None = None,
) -> dict:
    table = Path(table)
    df = read_table(table)
    ids, features, _ = split_matrix(df, id_column, source=table.name)
    if not features:
        raise KpnfError(f"{table.name}: no feature columns besides {id_column!r}")
    if id_column != "id" and "id" in df.columns:
        raise KpnfError(
            f"{table.name}: has an 'id' column besides the id column {id_column!r}; drop or rename it"
        )
    inputs = [table]
    if input_table is not None:
        # Strict alignment: the table must cover exactly the ids of the input table.
        wanted = set(read_table(input_table).get_column("id").cast(pl.String))
        have = set(ids)
        for what, diff in (
            (f"ids of the input have no row in {table.name}", wanted - have),
            (f"rows of {table.name} have no id in the input", have - wanted),
        ):
            if diff:
                raise KpnfError(
                    f"{len(diff)} {what}: {', '.join(sorted(diff)[:5])}; fix the table or use alignment: partial"
                )
        inputs.append(Path(input_table))
    recorder = Recorder(f"import {table.name}", {"id_column": id_column})
    df = df.rename({id_column: "id"}).with_columns(pl.col("id").cast(pl.String))
    write_table(df, out)
    summary = {"n_rows": df.height, "n_cols": len(features)}
    recorder.write(out, inputs=inputs, outputs=[(out, summary)], extensions={"source": table.name})
    return summary
