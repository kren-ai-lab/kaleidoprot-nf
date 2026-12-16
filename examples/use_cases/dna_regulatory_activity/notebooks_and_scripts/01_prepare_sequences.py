# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "biopython==1.88",
#     "numpy==2.5.5",
#     "pandas==3.1.1",
# ]
# ///
"""Prepare the DeepSTARR DNA regulatory activity dataset."""

import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import SeqIO

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "data/raw_dataset/DeepSTARR"
OUTPUT = ROOT / "data/processed_data"

SPLITS = ["Train", "Val", "Test"]

TARGET = "Dev_log2_enrichment"
SECONDARY_TARGET = "Hk_log2_enrichment"

EXPECTED_LENGTH = 249
ALPHABET = "ACGT"

COMPLEMENT = str.maketrans("ACGT", "TGCA")


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def sequence_id(sequence):

    return "seq_" + hashlib.sha256(sequence.encode("ascii")).hexdigest()[:16]


def load_partition(split):

    fasta_path = RAW / f"Sequences_{split}.fa"
    activity_path = RAW / f"Sequences_activity_{split}.txt"

    records = list(SeqIO.parse(fasta_path, "fasta"))

    activities = pd.read_csv(
        activity_path,
        sep="\t",
    )

    if len(records) != len(activities):
        raise ValueError(f"Sequence/activity count mismatch in {split}")

    source_ids = [record.id for record in records]

    if len(set(source_ids)) != len(source_ids):
        raise ValueError(f"Duplicated source identifiers in {split}")

    sequences = [str(record.seq).strip().upper() for record in records]

    labels = pd.to_numeric(
        activities[TARGET],
        errors="raise",
    ).to_numpy(dtype=float)

    secondary_labels = pd.to_numeric(
        activities[SECONDARY_TARGET],
        errors="raise",
    ).to_numpy(dtype=float)

    if not np.isfinite(labels).all():
        raise ValueError(f"Non-finite target values in {split}")

    if not np.isfinite(secondary_labels).all():
        raise ValueError(f"Non-finite secondary target values in {split}")

    data = pd.DataFrame(
        {
            "source_id": source_ids,
            "source_split": split,
            "source_row": np.arange(len(records)),
            "sequence": sequences,
            "label": labels,
            "hk_activity": secondary_labels,
        }
    )

    print(f"{split}: {len(data):,} records loaded")

    source_files = {
        fasta_path.name: sha256_file(fasta_path),
        activity_path.name: sha256_file(activity_path),
    }

    return data, source_files


def build_metadata(counts, processing_date):

    return {
        "name dataset": "Sequences_Train.fa;Sequences_Val.fa;Sequences_Test.fa",
        "name source": "DeepSTARR",
        "type source": "Dataset",
        "static-dynamic": "Static",
        "license": "Creative Commons Attribution 4.0 International",
        "reports constant updates": "No",
        "year of publication": 2022,
        "last update date": "2021-09-20 00:00:00",
        "download date": "2026-12-13 00:00:00",
        "file format": "fasta",
        "peptide or protein": "nucleotides",
        "peptide format": "Sequence",
        "modified/canonical": "Unmodified",
        "peptide property": "Enhancer activity",
        "dataset information": "Numerical",
        "unit of measurement": "Log2 enrichment (RNA/DNA ratio)",
        "obtaining negative dataset": "Not applicable",
        "repository or server": "https://zenodo.org/records/5502060",
        "publication": "https://www.nature.com/articles/s41588-022-01048-5",
        "number_of_sources": len(SPLITS),
        "processing_date": processing_date,
        "name_task": "dna_regulatory_activity",
        "number_of_records": counts["original_records"],
        "number_of_collected_sequences": counts["original_records"],
        "number_of_unique_sequences": counts["final_unique_sequences"],
        "number_of_sequences_with_errors": counts["excluded_records"],
        "number_of_consolidated_duplicates": counts["consolidated_duplicates"],
        "label_definition": TARGET,
    }


def main():

    OUTPUT.mkdir(parents=True, exist_ok=True)

    partitions = []
    source_files = {}
    partition_summary = {}

    print("========== DATA ACQUISITION ==========")

    for split in SPLITS:
        data, checksums = load_partition(split)

        partitions.append(data)
        source_files.update(checksums)

        partition_summary[split] = {
            "original_records": len(data),
        }

    combined = pd.concat(
        partitions,
        ignore_index=True,
    )

    assert combined.source_id.is_unique

    original_count = len(combined)

    print("\n========== DATA INTEGRATION ==========")
    print("Total original records:", original_count)

    # Validate sequence length and nucleotide alphabet.

    valid_length = combined.sequence.str.len().eq(EXPECTED_LENGTH)

    valid_alphabet = combined.sequence.str.fullmatch(
        r"[ACGT]+",
        na=False,
    )

    invalid_length = ~valid_length
    noncanonical = valid_length & ~valid_alphabet

    valid_mask = valid_length & valid_alphabet

    excluded = combined.loc[~valid_mask].copy()

    excluded["reason"] = np.where(
        invalid_length.loc[excluded.index],
        "invalid_length",
        "noncanonical_sequence",
    )

    valid = combined.loc[valid_mask].copy()

    print("\n========== SEQUENCE VALIDATION ==========")
    print("Invalid length:", int(invalid_length.sum()))
    print("Noncanonical sequences:", int(noncanonical.sum()))
    print("Valid records:", len(valid))

    for split in SPLITS:
        partition_summary[split]["excluded_records"] = int(excluded.source_split.eq(split).sum())

        partition_summary[split]["valid_records"] = int(valid.source_split.eq(split).sum())

    # Consolidate exact duplicate sequences.

    duplicates = valid.loc[valid.sequence.duplicated(keep=False)].copy()

    duplicate_groups = []
    median_labels = {}

    for sequence, group in duplicates.groupby(
        "sequence",
        sort=False,
    ):
        if group.source_split.nunique() != 1:
            raise ValueError("Exact duplicate found across original partitions")

        median_label = float(group.label.median())

        median_labels[sequence] = median_label

        duplicate_groups.append(
            {
                "id": sequence_id(sequence),
                "sequence": sequence,
                "source_split": str(group.source_split.iloc[0]),
                "records": len(group),
                "original_dev_activities": [float(value) for value in group.label],
                "original_hk_activities": [float(value) for value in group.hk_activity],
                "aggregated_label": median_label,
                "source_ids": group.source_id.tolist(),
                "source_rows": [int(value) for value in group.source_row],
            }
        )

    unique = valid.drop_duplicates(
        subset="sequence",
        keep="first",
    ).copy()

    repeated_mask = unique.sequence.isin(median_labels)

    unique.loc[repeated_mask, "label"] = unique.loc[repeated_mask, "sequence"].map(median_labels)

    consolidated_duplicates = len(valid) - len(unique)

    print("\n========== DUPLICATE HANDLING ==========")
    print("Repeated sequence groups:", len(duplicate_groups))
    print("Consolidated records:", consolidated_duplicates)

    # Preserve original partition order for traceability.

    unique = unique.reset_index(drop=True)

    offset = 0

    for split in SPLITS:
        retained = int(unique.source_split.eq(split).sum())

        partition_summary[split].update(
            {
                "consolidated_duplicates": (partition_summary[split]["valid_records"] - retained),
                "final_unique_sequences": retained,
                "output_row_start": offset,
                "output_row_end_exclusive": offset + retained,
            }
        )

        assert unique.iloc[offset : offset + retained].source_split.eq(split).all()

        offset += retained

    # Audit reverse complements without removing them.

    sequence_set = set(unique.sequence)

    rc_pairs = 0
    self_reverse_complements = 0

    for sequence in sequence_set:
        rc = sequence.translate(COMPLEMENT)[::-1]

        if rc == sequence:
            self_reverse_complements += 1

        elif sequence < rc and rc in sequence_set:
            rc_pairs += 1

    unpaired_sequences = len(sequence_set) - 2 * rc_pairs - self_reverse_complements

    print("\n========== REVERSE COMPLEMENT AUDIT ==========")
    print("Reverse complement pairs:", rc_pairs)
    print("Sequences in RC pairs:", rc_pairs * 2)
    print("Self-reverse-complement sequences:", self_reverse_complements)
    print("Sequences without RC partner:", unpaired_sequences)

    # Generate stable sequence-based identifiers.

    dataset = pd.DataFrame(
        {
            "id": unique.sequence.map(sequence_id),
            "sequence": unique.sequence,
            "label": unique.label,
        }
    )

    # Validate the final dataset.

    assert list(dataset.columns) == ["id", "sequence", "label"]

    assert dataset.id.is_unique
    assert dataset.sequence.is_unique
    assert dataset.sequence.str.len().eq(EXPECTED_LENGTH).all()
    assert dataset.sequence.str.fullmatch(r"[ACGT]+").all()
    assert np.isfinite(dataset.label).all()

    assert original_count == (len(dataset) + len(excluded) + consolidated_duplicates)

    assert offset == len(dataset)

    # Export the curated dataset.

    dataset_path = OUTPUT / "sequences.csv"

    dataset.to_csv(
        dataset_path,
        index=False,
    )

    # Export preparation metadata.

    metadata = build_metadata(
        counts={
            "original_records": original_count,
            "final_unique_sequences": len(dataset),
            "excluded_records": len(excluded),
            "consolidated_duplicates": consolidated_duplicates,
        },
        processing_date=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )

    metadata_path = OUTPUT / "metadata_deepstarr.json"

    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=4,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print("\n========== FINAL PARTITION SUMMARY ==========")

    print(pd.DataFrame(partition_summary).T.to_string())

    print("\n========== FINAL DATASET ==========")
    print("Original records:", original_count)
    print("Excluded records:", len(excluded))
    print("Consolidated duplicates:", consolidated_duplicates)
    print("Final unique sequences:", len(dataset))
    print("Retention:", f"{100 * len(dataset) / original_count:.6f}%")

    print("\n========== LABEL DISTRIBUTION ==========")
    print(dataset.label.describe().to_string())

    print("\n========== OUTPUT FILES ==========")
    print(dataset_path)
    print(metadata_path)

    print("\nALL DATASET PREPARATION CHECKS PASSED")


if __name__ == "__main__":
    main()
