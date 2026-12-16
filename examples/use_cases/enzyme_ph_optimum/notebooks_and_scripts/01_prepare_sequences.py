# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "numpy==2.5.5",
#     "openpyxl==3.1.5",
#     "pandas==3.1.1",
# ]
# ///
"""Prepare the EpHod enzyme optimum pH dataset."""

import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "data/raw_dataset"

INPUT = RAW / "EpHod/pHopt_data.csv"

SOURCE_METADATA = RAW / "raw_data_description.xlsx"

OUTPUT = ROOT / "data/processed_data"

TASK = "enzyme_ph_optimum"

SEQUENCE_COLUMN = "Sequence"

LABEL_COLUMN = "pHopt"

CANONICAL_AA = "ACDEFGHIKLMNPQRSTVWY"


def sequence_id(sequence):
    """Generate a stable sequence-derived identifier."""

    return "seq_" + hashlib.sha256(sequence.encode("ascii")).hexdigest()[:16]


def normalize_sequence(sequence):
    """Normalize an amino acid sequence."""

    if pd.isna(sequence):
        return ""

    return "".join(str(sequence).split()).upper()


def load_source_metadata():
    """Read the source description workbook."""

    metadata = pd.read_excel(SOURCE_METADATA)

    metadata.columns = metadata.columns.astype(str).str.strip()

    required = {"name dataset", "name source"}

    if not required.issubset(metadata.columns):
        raise ValueError("Required metadata columns are missing")

    selected = metadata.loc[
        metadata["name dataset"].astype(str).str.strip().eq(INPUT.name)
        & metadata["name source"].astype(str).str.strip().eq("EpHod")
    ]

    if len(selected) != 1:
        raise ValueError("Expected exactly one EpHod source metadata row")

    excluded_columns = {
        "id",
        "comments for revision",
        "status parser",
        "comment parsed",
        "status dataset",
        "note",
    }

    source = {}

    for key, value in selected.iloc[0].items():
        if str(key).startswith("Unnamed"):
            continue

        if str(key).strip().lower() in excluded_columns:
            continue

        if pd.isna(value):
            continue

        if isinstance(value, pd.Timestamp):
            value = value.strftime("%Y-%m-%d %H:%M:%S")

        elif isinstance(value, np.generic):
            value = value.item()

        source[str(key)] = value

    return source


def main():

    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("========== SOURCE DATASET ==========")

    raw = pd.read_csv(INPUT)

    required = {
        "Accession",
        "Organism",
        "EC Number",
        "Split",
        SEQUENCE_COLUMN,
        LABEL_COLUMN,
    }

    missing_columns = required - set(raw.columns)

    if missing_columns:
        raise ValueError(f"Missing columns: {sorted(missing_columns)}")

    original_count = len(raw)

    print("Original records:", original_count)
    print("Original columns:", raw.columns.tolist())
    print("Unique accessions:", raw.Accession.nunique())
    print("Exact duplicate rows:", raw.duplicated().sum())

    print("\nOriginal partition distribution:")
    print(raw.Split.value_counts(dropna=False).to_string())

    expected_splits = {
        "Training",
        "Validation",
        "Testing",
    }

    observed_splits = set(raw.Split.dropna().unique())

    if observed_splits != expected_splits or raw.Split.isna().any():
        raise ValueError(f"Unexpected source partitions: {observed_splits}")

    # Normalize sequences and response values.

    data = pd.DataFrame(
        {
            "accession": raw["Accession"],
            "split": raw["Split"],
            "sequence": raw[SEQUENCE_COLUMN].map(normalize_sequence),
            "label": pd.to_numeric(
                raw[LABEL_COLUMN],
                errors="coerce",
            ),
        }
    )

    print("\n========== SEQUENCE VALIDATION ==========")

    empty_sequences = data.sequence.eq("")

    valid_alphabet = data.sequence.str.fullmatch(
        f"[{CANONICAL_AA}]+",
        na=False,
    )

    noncanonical = ~empty_sequences & ~valid_alphabet

    invalid_labels = ~np.isfinite(data.label.to_numpy(dtype=float))

    valid_mask = ~empty_sequences & valid_alphabet & ~invalid_labels

    excluded = data.loc[~valid_mask].copy()

    valid = data.loc[valid_mask].copy()

    print("Empty sequences:", int(empty_sequences.sum()))
    print("Noncanonical sequences:", int(noncanonical.sum()))
    print("Invalid pH values:", int(invalid_labels.sum()))
    print("Total excluded records:", len(excluded))
    print("Valid records:", len(valid))

    if noncanonical.any():
        invalid_residues = set()

        for sequence in data.loc[noncanonical, "sequence"]:
            invalid_residues.update(set(sequence) - set(CANONICAL_AA))

        print(
            "Noncanonical residues:",
            sorted(invalid_residues),
        )

    if valid.empty:
        raise ValueError("No valid records remain")

    # Inspect repeated sequences and response conflicts.

    print("\n========== DUPLICATE AUDIT ==========")

    repeated = valid.loc[valid.sequence.duplicated(keep=False)].copy()

    repeated_groups = repeated.groupby("sequence")

    conflicting_labels = int(repeated_groups.label.nunique().gt(1).sum())

    cross_partition_groups = int(repeated_groups.split.nunique().gt(1).sum())

    print("Records in duplicate groups:", len(repeated))
    print("Repeated sequence groups:", repeated_groups.ngroups)
    print("Groups with different pH values:", conflicting_labels)
    print("Groups across partitions:", cross_partition_groups)

    # Consolidate identical sequences using median pH.

    unique = valid.groupby("sequence", sort=False, as_index=False).agg(label=("label", "median"))

    consolidated_duplicates = len(valid) - len(unique)

    print("Consolidated duplicate records:", consolidated_duplicates)

    # Generate stable sequence identifiers.

    dataset = pd.DataFrame(
        {
            "id": unique.sequence.map(sequence_id),
            "sequence": unique.sequence,
            "label": unique.label,
        }
    )

    # Validate the prepared dataset.

    assert dataset.columns.tolist() == ["id", "sequence", "label"]

    assert dataset.id.is_unique
    assert dataset.sequence.is_unique

    assert dataset.sequence.str.fullmatch(f"[{CANONICAL_AA}]+").all()

    assert np.isfinite(dataset.label).all()

    assert original_count == (len(dataset) + len(excluded) + consolidated_duplicates)

    lengths = dataset.sequence.str.len()

    print("\n========== LENGTH DISTRIBUTION ==========")

    print(lengths.describe().to_string())

    print("\nLength thresholds:")

    for threshold in [50, 100, 512, 1022, 2048]:
        print(
            f"Length > {threshold}:",
            int(lengths.gt(threshold).sum()),
        )

    print("\n========== PH DISTRIBUTION ==========")

    print(dataset.label.describe().to_string())

    print(
        "Values outside conventional pH range 0-14:",
        int((dataset.label.lt(0) | dataset.label.gt(14)).sum()),
    )

    # Export the prepared sequence dataset.

    dataset_path = OUTPUT / "sequences.csv"

    dataset.to_csv(
        dataset_path,
        index=False,
    )

    # Export concise source and processing metadata.

    metadata = load_source_metadata()

    metadata.update(
        {
            "number_of_sources": 1,
            "processing_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "name_task": TASK,
            "number_of_records": original_count,
            "number_of_collected_sequences": len(data),
            "number_of_unique_sequences": len(dataset),
            "number_of_sequences_with_errors": len(excluded),
            "number_of_consolidated_duplicates": consolidated_duplicates,
            "label_definition": LABEL_COLUMN,
        }
    )

    metadata_path = OUTPUT / "metadata_EpHod.json"

    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print("\n========== FINAL DATASET ==========")

    print("Original records:", original_count)
    print("Excluded records:", len(excluded))
    print("Consolidated duplicates:", consolidated_duplicates)
    print("Final unique sequences:", len(dataset))

    print(
        "Retention:",
        f"{100 * len(dataset) / original_count:.4f}%",
    )

    print("\n========== OUTPUT FILES ==========")

    print(dataset_path)
    print(metadata_path)

    print("\nALL DATASET PREPARATION CHECKS PASSED")


if __name__ == "__main__":
    main()
