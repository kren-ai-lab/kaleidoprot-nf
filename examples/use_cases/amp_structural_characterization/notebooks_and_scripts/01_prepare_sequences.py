#!/usr/bin/env python3
# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "biopython==1.88",
#     "numpy==2.5.5",
#     "openpyxl==3.1.5",
#     "pandas==3.1.1",
# ]
# ///

"""Prepare the MultiAMP test dataset and its structure manifest.

Read source metadata from data/raw_dataset/raw_data_description.xlsx and
append statistics calculated during dataset preparation.
"""

import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw_dataset/MultiAMP"
OUTPUT = ROOT / "data/processed_data"
METADATA_FILE = ROOT / "data/raw_dataset/raw_data_description.xlsx"

CANONICAL = set("ACDEFGHIKLMNPQRSTVWY")

EXPECTED_COUNTS = {
    0: 4121,
    1: 1234,
}

SOURCE_METADATA_COLUMNS = (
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
    "peptide or protein",
    "peptide format",
    "modified/canonical",
    "peptide property",
    "dataset information",
    "unit of measurement",
    "obtaining negative dataset",
    "repository or server",
    "publication",
)

OUTPUT.mkdir(parents=True, exist_ok=True)


def prepare_dataset():

    parser = PDBParser(QUIET=True)

    sequences = []
    structures = []

    files = sorted((RAW / "test_amp").glob("*.fas"), key=lambda path: int(path.stem.rsplit("_", 1)[1]))

    for path in files:
        lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]

        if len(lines) != 3 or not lines[0].startswith(">"):
            raise ValueError(f"Invalid file format: {path}")

        source_id, label = lines[0][1:].rsplit("|", 1)
        label = int(label)

        sequence = lines[1]
        secondary_structure = lines[2]

        assert label in {0, 1}, source_id
        assert sequence, source_id
        assert set(sequence) <= CANONICAL, source_id
        assert len(sequence) == len(secondary_structure), source_id
        assert set(secondary_structure) <= set("CHE"), source_id

        folder = "amp_testset" if label == 1 else "nonamp_testset"

        pdb_path = RAW / "structure" / folder / f"{source_id}.pdb"

        assert pdb_path.is_file(), pdb_path

        structure = parser.get_structure(source_id, pdb_path)

        models = list(structure.get_models())

        assert len(models) == 1, source_id
        assert len(list(models[0].get_chains())) == 1, source_id

        residues = [residue for residue in models[0].get_residues() if residue.id[0] == " "]

        pdb_sequence = "".join(seq1(residue.resname) for residue in residues)

        assert pdb_sequence == sequence, source_id
        assert all("CA" in residue for residue in residues), source_id

        coordinates = np.array([atom.coord for atom in models[0].get_atoms()])

        assert coordinates.size > 0, source_id
        assert np.isfinite(coordinates).all(), source_id

        sequences.append(
            {
                "id": source_id,
                "sequence": sequence,
                "label": label,
            }
        )

        structures.append(
            {
                "id": source_id,
                "path": os.path.relpath(pdb_path, OUTPUT),
            }
        )

    dataset = pd.DataFrame(sequences)
    manifest = pd.DataFrame(structures)

    assert len(files) == 5355
    assert len(dataset) == len(manifest) == len(files)
    assert dataset.id.is_unique
    assert dataset.sequence.is_unique
    assert manifest.path.is_unique
    assert dataset.id.tolist() == manifest.id.tolist()

    assert dataset.label.value_counts().to_dict() == EXPECTED_COUNTS

    return dataset, manifest


def read_source_metadata():
    """Read the single MultiAMP source row from the metadata workbook."""

    if not METADATA_FILE.is_file():
        raise FileNotFoundError(f"Missing metadata workbook: {METADATA_FILE}")

    source = pd.read_excel(METADATA_FILE, sheet_name=0, engine="openpyxl")
    source.columns = source.columns.astype(str).str.strip()

    missing = set(SOURCE_METADATA_COLUMNS) - set(source.columns)
    if missing:
        raise ValueError(f"Missing metadata columns: {sorted(missing)}")

    source = source.loc[source["name source"].astype("string").str.strip().eq("MultiAMP").fillna(False)]

    if len(source) != 1:
        raise ValueError(f"Expected one MultiAMP metadata row, found {len(source)}")

    row = source.iloc[0]
    metadata = {}

    for column in SOURCE_METADATA_COLUMNS:
        value = row[column]

        if pd.isna(value) or (isinstance(value, str) and not value.strip()):
            raise ValueError(f"Empty required source metadata field: {column}")

        if column in {"last update date", "download date"}:
            # Preserve an explicit unknown date if the source does not report one.
            if str(value).strip() == "No information":
                metadata[column] = "No information"
            else:
                metadata[column] = pd.Timestamp(value).strftime("%Y-%m-%d %H:%M:%S")
        elif column == "year of publication":
            metadata[column] = int(value)
        else:
            metadata[column] = str(value).strip()

    return metadata, len(source)


def build_metadata(dataset, manifest):
    """Combine workbook metadata with validated dataset statistics."""

    metadata, number_of_sources = read_source_metadata()
    number_of_records = len(list((RAW / "test_amp").glob("*.fas")))

    metadata.update(
        {
            "number_of_sources": number_of_sources,
            "processing_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "name_task": "amp_structural_characterization",
            "number_of_records": number_of_records,
            "number_of_collected_sequences": number_of_records,
            "number_of_unique_sequences": int(dataset.sequence.nunique()),
            # All records must pass validation and be unique before reaching this step.
            "number_of_sequences_with_errors": 0,
            "number_of_consolidated_duplicates": 0,
            "number_of_positive_sequences": int(dataset.label.eq(1).sum()),
            "number_of_negative_sequences": int(dataset.label.eq(0).sum()),
            "number_of_structures": len(manifest),
            "structure_source": "ESMFold predictions provided by MultiAMP",
            "label_definition": "1 = AMP; 0 = non-AMP",
        }
    )

    return metadata


def main():

    dataset, manifest = prepare_dataset()
    metadata = build_metadata(dataset, manifest)

    dataset.to_csv(OUTPUT / "sequences.csv", index=False)

    manifest.to_csv(OUTPUT / "structures_manifest.csv", index=False)

    (OUTPUT / "metadata_multiamp.json").write_text(json.dumps(metadata, indent=4) + "\n", encoding="utf-8")

    print("========== MULTIAMP DATASET ==========")
    print("Sequences:", len(dataset))
    print("Structures:", len(manifest))
    print("Positive sequences:", dataset.label.eq(1).sum())
    print("Negative sequences:", dataset.label.eq(0).sum())
    print("Minimum length:", dataset.sequence.str.len().min())
    print("Maximum length:", dataset.sequence.str.len().max())
    print("Retention: 100%")
    print("Source metadata:", METADATA_FILE.name)

    print("\n========== OUTPUT FILES ==========")

    for path in sorted(OUTPUT.iterdir()):
        print(path.name)

    print("\nDATASET PREPARATION COMPLETED")


if __name__ == "__main__":
    main()
