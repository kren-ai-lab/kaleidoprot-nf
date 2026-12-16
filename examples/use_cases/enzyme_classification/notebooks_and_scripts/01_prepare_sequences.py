# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "pandas==3.1.1",
#     "silkroute==0.2.0",
# ]
# ///
"""Prepare the human enzyme functional classification dataset."""

import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

RAW_PATH = ROOT / "data/raw_dataset/uniprot/uniprot_results.csv"

OUTPUT_DIR = ROOT / "data/processed_data"

QUERY_CONFIG = ROOT / "config/silkroute_human_enzymes.yaml"

CANONICAL = set("ACDEFGHIKLMNPQRSTVWY")

MIN_LENGTH = 50
MAX_LENGTH = 1022

EC_CLASSES = {
    1: "Oxidoreductases",
    2: "Transferases",
    3: "Hydrolases",
    4: "Lyases",
    5: "Isomerases",
    6: "Ligases",
    7: "Translocases",
}

EC_PATTERN = re.compile(r"([1-7])(?:\.(?:\d+|-)){2}\.(?:\d+|-|n\d+)")


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sequence_id(sequence):
    digest = hashlib.sha256(sequence.encode("ascii")).hexdigest()

    return "seq_" + digest[:16]


def parse_ec(value):
    """Extract first-level classes from serialized EC annotations."""

    if pd.isna(value):
        return [], set()

    annotations = json.loads(str(value))

    if not isinstance(annotations, list):
        raise ValueError(f"Unexpected EC format: {value}")

    if not annotations:
        return [], set()

    classes = set()

    for annotation in annotations:
        if not isinstance(annotation, str):
            raise ValueError(f"Invalid EC annotation: {annotation}")

        match = EC_PATTERN.fullmatch(annotation.strip())

        if match is None:
            raise ValueError(f"Unsupported EC annotation: {annotation}")

        classes.add(int(match.group(1)))

    return annotations, classes


def main():

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--input",
        type=Path,
        default=RAW_PATH,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
    )

    args = parser.parse_args()

    df = pd.read_csv(
        args.input,
        low_memory=False,
        dtype={"accession": str, "id": str},
    )

    required = {
        "accession",
        "protein_name",
        "gene_primary",
        "organism_id",
        "reviewed",
        "length",
        "sequence",
        "ec",
    }

    missing_columns = required - set(df.columns)

    if missing_columns:
        raise ValueError(f"Missing columns: {sorted(missing_columns)}")

    if not df["accession"].is_unique:
        raise ValueError("Duplicate source accessions detected")

    if not df["organism_id"].eq(9606).all():
        raise ValueError("Unexpected organism identifier")

    if not df["reviewed"].astype(str).str.lower().eq("true").all():
        raise ValueError("Unreviewed entries detected")

    source_count = len(df)

    df["normalized_sequence"] = df["sequence"].fillna("").astype(str).str.strip().str.upper()

    exclusion_counts = Counter()
    valid_records = []
    invalid_ec_examples = []

    for row in df.to_dict("records"):
        sequence = row["normalized_sequence"]

        if not sequence:
            exclusion_counts["empty_sequence"] += 1
            continue

        if not MIN_LENGTH <= len(sequence) <= MAX_LENGTH:
            exclusion_counts["length_outside_range"] += 1
            continue

        if len(sequence) != row["length"]:
            exclusion_counts["length_mismatch"] += 1
            continue

        if not set(sequence).issubset(CANONICAL):
            exclusion_counts["noncanonical_sequence"] += 1
            continue

        try:
            annotations, classes = parse_ec(row["ec"])

        except (ValueError, TypeError):
            exclusion_counts["invalid_ec_annotation"] += 1

            invalid_ec_examples.append(
                {
                    "accession": row["accession"],
                    "ec": str(row["ec"]),
                }
            )

            continue

        if not classes:
            exclusion_counts["missing_ec_class"] += 1
            continue

        valid_records.append(
            {
                "id": sequence_id(sequence),
                "sequence": sequence,
                "accession": row["accession"],
                "protein_name": row["protein_name"],
                "gene_primary": row["gene_primary"],
                "ec": json.dumps(annotations),
                "ec_classes": classes,
            }
        )

    if not valid_records:
        raise ValueError("No valid records available")

    valid = pd.DataFrame(valid_records)

    dataset_records = []
    annotation_records = []

    for sequence, group in valid.groupby("sequence", sort=True):
        classes = set().union(*group["ec_classes"])

        # Exclude sequences associated with different first-level
        # EC classes, including conflicts across source accessions.
        if len(classes) != 1:
            reason = (
                "multiple_ec_classes"
                if any(len(c) > 1 for c in group["ec_classes"])
                else "conflicting_duplicate_labels"
            )

            exclusion_counts[reason] += len(group)
            continue

        label = next(iter(classes))
        identifier = sequence_id(sequence)

        dataset_records.append(
            {
                "id": identifier,
                "sequence": sequence,
                "label": label,
            }
        )

        exclusion_counts["consolidated_duplicates"] += len(group) - 1

        for row in group.to_dict("records"):
            annotation_records.append(
                {
                    "id": identifier,
                    "accession": row["accession"],
                    "protein_name": row["protein_name"],
                    "gene_primary": row["gene_primary"],
                    "ec": row["ec"],
                    "label": label,
                    "ec_class": EC_CLASSES[label],
                    "length": len(sequence),
                }
            )

    dataset = (
        pd.DataFrame(
            dataset_records,
            columns=["id", "sequence", "label"],
        )
        .sort_values("id")
        .reset_index(drop=True)
    )

    annotations = pd.DataFrame(annotation_records).sort_values(["id", "accession"]).reset_index(drop=True)

    if dataset.empty:
        raise ValueError("Final dataset is empty")

    assert dataset["id"].is_unique
    assert dataset["sequence"].is_unique
    assert dataset["label"].isin(EC_CLASSES).all()
    assert set(dataset["id"]) == set(annotations["id"])

    assert source_count == (len(dataset) + sum(exclusion_counts.values()))

    class_summary = []

    for label, name in EC_CLASSES.items():
        subset = dataset.loc[dataset["label"].eq(label)]

        lengths = subset["sequence"].str.len()

        class_summary.append(
            {
                "label": label,
                "ec_class": name,
                "count": len(subset),
                "percentage": round(100 * len(subset) / len(dataset), 4),
                "min_length": (int(lengths.min()) if len(subset) else None),
                "median_length": (float(lengths.median()) if len(subset) else None),
                "max_length": (int(lengths.max()) if len(subset) else None),
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    dataset_path = args.output_dir / "sequences.csv"

    annotations_path = args.output_dir / "sequence_annotations.csv"

    metadata_path = args.output_dir / "metadata_human_enzymes.json"

    dataset.to_csv(dataset_path, index=False)
    annotations.to_csv(annotations_path, index=False)

    metadata = {
        "dataset_name": "human_enzymes",
        "source": "UniProtKB/Swiss-Prot",
        "source_url": "https://www.uniprot.org/",
        "organism": "Homo sapiens",
        "organism_id": 9606,
        "molecule_type": "protein",
        "task": "multiclass enzyme functional classification",
        "label_definition": "First-level EC class",
        "preparation_date_utc": datetime.now(timezone.utc).isoformat(),
        "acquisition": {
            "tool": "SilkRoute",
            "descriptor": QUERY_CONFIG.name,
            "descriptor_sha256": sha256_file(QUERY_CONFIG),
            "reviewed": True,
            "fragment": False,
            "include_isoform": False,
            "source_file": args.input.name,
            "source_sha256": sha256_file(args.input),
        },
        "criteria": {
            "min_length": MIN_LENGTH,
            "max_length": MAX_LENGTH,
            "canonical_amino_acids_only": True,
            "allow_partial_ec": ("Only when the first-level EC class is known"),
            "allow_preliminary_ec": True,
            "allow_multiple_ec_same_class": True,
            "allow_multiple_ec_different_classes": False,
            "duplicate_policy": ("Consolidate exact sequences with a unique first-level EC class"),
            "label_conflict_policy": "Exclude sequence",
            "homology_reduction": False,
            "class_balancing": False,
            "subsampling": False,
        },
        "counts": {
            "source_records": source_count,
            "retained_source_annotations": len(annotations),
            "final_unique_sequences": len(dataset),
            "excluded_or_consolidated_records": dict(sorted(exclusion_counts.items())),
            "observed_classes": int(dataset["label"].nunique()),
        },
        "length_summary": {
            "min": int(dataset.sequence.str.len().min()),
            "median": float(dataset.sequence.str.len().median()),
            "mean": float(dataset.sequence.str.len().mean()),
            "max": int(dataset.sequence.str.len().max()),
        },
        "class_distribution": class_summary,
        "invalid_ec_examples": invalid_ec_examples,
        "software": {
            "pandas": pd.__version__,
            "silkroute": version("silkroute"),
        },
        "outputs": {
            "dataset": {
                "filename": dataset_path.name,
                "sha256": sha256_file(dataset_path),
            },
            "annotations": {
                "filename": annotations_path.name,
                "sha256": sha256_file(annotations_path),
            },
        },
    }

    metadata_path.write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    print("========== DATASET PREPARATION ==========")
    print("Source records:", source_count)

    print("\nExcluded or consolidated records:")

    for reason, count in sorted(exclusion_counts.items()):
        print(f"  {reason}: {count}")

    print("\nFinal unique sequences:", len(dataset))
    print("Retained source annotations:", len(annotations))
    print("Observed classes:", dataset["label"].nunique())

    print("\n========== CLASS DISTRIBUTION ==========")
    print(pd.DataFrame(class_summary).to_string(index=False))

    print("\n========== LENGTH DISTRIBUTION ==========")
    print(dataset.sequence.str.len().describe().to_string())

    print("\n========== OUTPUT FILES ==========")

    for path in (
        dataset_path,
        annotations_path,
        metadata_path,
    ):
        print(path)

    print("\nDataset preparation completed.")


if __name__ == "__main__":
    main()
