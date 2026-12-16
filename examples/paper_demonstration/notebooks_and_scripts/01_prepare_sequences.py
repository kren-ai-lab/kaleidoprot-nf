#!/usr/bin/env python3
# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "biopython==1.88",
#     "openpyxl==3.1.5",
#     "pandas==3.1.1",
# ]
# ///
"""Prepare the PTPAMP dataset for binary antibacterial peptide classification.

Read the source FASTA files, assign binary labels (1 = positive, 0 =
negative), validate canonical amino acid sequences, resolve duplicates using
ParsersCommons, and export the curated dataset and its metadata.

By default, paths are resolved relative to this script, which is expected to
be located in the case study's notebooks_and_scripts directory.

Usage:
    python 01_prepare_sequences.py
    python 01_prepare_sequences.py --output-dir /path/to/output

Outputs:
    sequences.csv: id, sequence, label
    metadata_PTPAMP.json: source metadata and dataset statistics
"""

import argparse
import hashlib
from pathlib import Path

import pandas as pd
from commons_functions.parsers_commons import ParsersCommons
from utils.constants import COLUMNS_TO_WORK
from utils.utils_functions import UtilsFunctions

SOURCE = "PTPAMP"
TASK = "antibacterial_sequences"
CASE_ROOT = Path(__file__).resolve().parent.parent
FASTA_EXTENSIONS = {".fasta", ".fa", ".faa"}
CANONICAL_SEQUENCE_PATTERN = r"[ACDEFGHIKLMNPQRSTVWY]+"


def parse_args() -> argparse.Namespace:
    """Define input and output paths for the preparation workflow."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=CASE_ROOT / "data" / "raw_dataset",
        help="Raw dataset directory containing the PTPAMP folder.",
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
        default=CASE_ROOT / "data" / "processed_data" / TASK,
        help="Directory for the curated sequence CSV and metadata JSON.",
    )
    return parser.parse_args()


def load_sequences(source_dir: Path) -> pd.DataFrame:
    """Read FASTA files, infer labels from filenames, and validate sequences."""
    fasta_files = sorted(
        path for path in source_dir.rglob("*") if path.is_file() and path.suffix.lower() in FASTA_EXTENSIONS
    )
    if not fasta_files:
        raise FileNotFoundError(f"No FASTA files found in {source_dir.resolve()}")

    dataframes = []
    for path in fasta_files:
        name = path.stem.upper()
        positive = "POS" in name
        negative = "NEG" in name
        if positive == negative:
            raise ValueError(f"Cannot assign a unique POS/NEG label to {path.name}")

        frame = ParsersCommons.read_fasta_doc(str(path))[["sequence"]].copy()
        frame["label"] = int(positive)
        dataframes.append(frame)

    data = pd.concat(dataframes, ignore_index=True)
    data["sequence"] = data["sequence"].astype("string").str.strip().str.upper()
    invalid = ~data["sequence"].str.fullmatch(CANONICAL_SEQUENCE_PATTERN, na=False)
    if invalid.any():
        raise ValueError(f"Found {invalid.sum()} missing or non-canonical sequences.")

    data["label"] = data["label"].astype(int)
    return data


def sequence_id(sequence: str) -> str:
    """Generate the stable sequence identifier used by downstream analyses."""
    return "seq_" + hashlib.sha256(sequence.encode("ascii")).hexdigest()[:16]


def curate_sequences(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retain consistent duplicates and unique sequences; exclude conflicts."""
    consistent, conflicts, unique = ParsersCommons.processing_duplicated(
        data, group_seq="sequence", label_col="label"
    )

    # Preserve the notebook's ordering: resolved duplicates followed by unique rows.
    processed = pd.concat([consistent, unique], ignore_index=True).drop(
        columns=["n_duplicates"], errors="ignore"
    )
    processed = processed[["sequence", "label"]].copy()
    if processed.empty or not processed["sequence"].is_unique:
        raise ValueError("Expected a non-empty dataset with one row per sequence.")

    processed.insert(0, "id", processed["sequence"].map(sequence_id))
    if not processed["id"].is_unique:
        raise ValueError("Two distinct sequences received the same ID.")

    print(f"Consistent duplicates: {len(consistent)}")
    print(f"Conflicting annotations: {len(conflicts)}")
    print(f"Unique input items: {len(unique)}")
    print(f"Curated sequences: {len(processed)}")
    return processed, conflicts


def build_metadata(
    metadata_file: Path,
    data: pd.DataFrame,
    processed: pd.DataFrame,
    conflicts: pd.DataFrame,
) -> dict:
    """Combine the source description with the original dataset statistics."""
    source_metadata = ParsersCommons.read_metadata(
        str(metadata_file), name_source=SOURCE, columns_to_select=COLUMNS_TO_WORK
    )
    metadata = ParsersCommons.create_metadata_from_file(source_metadata).copy()
    metadata.update(
        {
            "name_task": TASK,
            "number_of_records": len(data),
            "number_of_collected_sequences": len(data),
            "number_of_unique_sequences": len(processed),
            "positive_examples": int((processed["label"] == 1).sum()),
            "negative_examples": int((processed["label"] == 0).sum()),
            "number_of_sequences_with_errors": len(conflicts),
        }
    )
    return metadata


def main() -> None:
    """Run dataset preparation and write the downstream input files."""
    args = parse_args()
    metadata_file = args.metadata_file or args.input_dir / "raw_data_description.xlsx"

    data = load_sequences(args.input_dir / SOURCE)
    processed, conflicts = curate_sequences(data)
    metadata = build_metadata(metadata_file, data, processed, conflicts)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_file = args.output_dir / "sequences.csv"
    metadata_path = args.output_dir / f"metadata_{SOURCE}.json"

    processed.to_csv(output_file, index=False)
    UtilsFunctions.export_json(str(metadata_path), metadata)

    print(f"Positive examples: {metadata['positive_examples']}")
    print(f"Negative examples: {metadata['negative_examples']}")
    print(f"Saved {len(processed)} unique sequences to {output_file.resolve()}")
    print(f"Saved metadata to {metadata_path.resolve()}")


if __name__ == "__main__":
    main()
