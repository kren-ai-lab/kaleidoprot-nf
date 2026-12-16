#!/usr/bin/env python3
# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "numpy==2.5.5",
#     "openpyxl==3.1.5",
#     "pandas==3.1.1",
# ]
# ///
"""Prepare HemoPI2 for descriptive analysis of hemolytic concentrations.

Read the source CSV files, validate canonical sequences and positive HC50
values (µM), and export one row per sequence and its source metadata.
The original subsets are pooled for descriptive analysis, not model evaluation.

Usage:
    python 01_prepare_sequences.py
    python 01_prepare_sequences.py --input-dir /path/to/raw_dataset
    python 01_prepare_sequences.py --output-dir /path/to/output

Outputs:
    sequences.csv: id, sequence, label
    metadata_HemoPI2.json: source metadata and dataset statistics
"""

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

SOURCE = "HemoPI2.0"
TASK = "hemolytic_peptide_regression"
CASE_ROOT = Path(__file__).resolve().parent.parent
CANONICAL_SEQUENCE_PATTERN = r"[ACDEFGHIKLMNPQRSTVWY]+"
SEQUENCE_COLUMN = "SEQUENCE"
RESPONSE_COLUMN = "μM"
METADATA_COLUMNS = [
    "name dataset",
    "name source",
    "type source",
    "static-dynamic",
    "license",
    "reports constant updates",
    "year of publication",
    "last update date",
    "download date",
    "file format",
    "peptide format",
    "modified/canonical",
    "peptide property",
    "dataset information",
    "unit of measurement",
    "obtaining negative dataset",
    "repository or server",
    "publication",
]


def parse_args() -> argparse.Namespace:
    """Define input and output paths."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=CASE_ROOT / "data" / "raw_dataset",
        help="Raw dataset directory containing the source folder and workbook.",
    )
    parser.add_argument(
        "--metadata-file",
        type=Path,
        default=None,
        help="Source metadata workbook (default: raw_data_description.xlsx in the input directory).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=CASE_ROOT / "data" / "processed_data",
        help="Directory for the sequence CSV and metadata JSON.",
    )
    return parser.parse_args()


def load_sequences(csv_files: list[Path]) -> pd.DataFrame:
    """Read the sequence and concentration columns from each source file."""
    frames = []
    for path in csv_files:
        frame = pd.read_csv(path, encoding="utf-8-sig")
        frame.columns = frame.columns.str.strip().str.replace("µ", "μ", regex=False)
        frame = frame[[SEQUENCE_COLUMN, RESPONSE_COLUMN]].rename(
            columns={SEQUENCE_COLUMN: "sequence", RESPONSE_COLUMN: "label"}
        )
        frames.append(frame)
        print(f"{path.name}: {len(frame)} records")
    return pd.concat(frames, ignore_index=True)


def sequence_id(sequence: str) -> str:
    """Generate a stable identifier from the sequence."""
    return "seq_" + hashlib.sha256(sequence.encode("ascii")).hexdigest()[:16]


def curate_sequences(data: pd.DataFrame) -> pd.DataFrame:
    """Validate the published data without changing the experimental values."""
    processed = data.copy()
    if processed.empty:
        raise ValueError("The dataset is empty.")
    processed["sequence"] = processed["sequence"].astype("string").str.strip().str.upper()
    invalid = ~processed["sequence"].str.fullmatch(CANONICAL_SEQUENCE_PATTERN, na=False)
    if invalid.any():
        raise ValueError(f"Found {invalid.sum()} missing or non-canonical sequences.")

    processed["label"] = pd.to_numeric(processed["label"], errors="coerce")
    invalid = ~np.isfinite(processed["label"]) | (processed["label"] <= 0)
    if invalid.any():
        raise ValueError(f"Found {invalid.sum()} invalid HC50 values.")
    if not processed["sequence"].is_unique:
        raise ValueError("Duplicate sequences found. Review the source measurements before pooling.")

    processed.insert(0, "id", processed["sequence"].map(sequence_id))
    if not processed["id"].is_unique:
        raise ValueError("Two distinct sequences received the same ID.")
    return processed[["id", "sequence", "label"]]


def build_metadata(
    metadata_file: Path, csv_files: list[Path], data: pd.DataFrame, processed: pd.DataFrame
) -> dict:
    """Read source descriptions from Excel and append dataset statistics."""
    workbook = pd.read_excel(metadata_file)
    filenames = {path.name for path in csv_files}
    source_rows = workbook.loc[
        (workbook["name source"] == SOURCE) & workbook["name dataset"].isin(filenames),
        METADATA_COLUMNS,
    ]
    if set(source_rows["name dataset"]) != filenames or len(source_rows) != len(filenames):
        raise ValueError("Expected one metadata row for each source CSV file.")

    metadata = {}
    for column in METADATA_COLUMNS:
        values = source_rows[column].dropna().unique().tolist()
        if column in {"last update date", "download date"}:
            values = [str(pd.Timestamp(value)) for value in source_rows[column].dropna().unique()]
        if column == "year of publication":
            values = [int(value) for value in values]
        if not values:
            metadata[column] = "No information"
        elif len(values) == 1:
            metadata[column] = values[0]
        else:
            metadata[column] = ";".join(str(value) for value in values)

    metadata.update(
        {
            "number_of_sources": len(csv_files),
            "processing_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "name_task": TASK,
            "number_of_records": len(data),
            "number_of_collected_sequences": len(data),
            "number_of_unique_sequences": len(processed),
            "number_of_sequences_with_errors": 0,
        }
    )
    return metadata


def main() -> None:
    """Prepare and export the dataset and its metadata."""
    args = parse_args()
    metadata_file = args.metadata_file or args.input_dir / "raw_data_description.xlsx"
    csv_files = sorted((args.input_dir / SOURCE).glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {args.input_dir / SOURCE}")

    data = load_sequences(csv_files)
    processed = curate_sequences(data)
    metadata = build_metadata(metadata_file, csv_files, data, processed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_file = args.output_dir / "sequences.csv"
    metadata_path = args.output_dir / "metadata_HemoPI2.json"
    processed.to_csv(output_file, index=False)
    metadata_path.write_text(
        json.dumps(metadata, indent=4, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Curated sequences: {len(processed)}")
    print(f"Saved: {output_file.resolve()}")
    print(f"Saved: {metadata_path.resolve()}")


if __name__ == "__main__":
    main()
