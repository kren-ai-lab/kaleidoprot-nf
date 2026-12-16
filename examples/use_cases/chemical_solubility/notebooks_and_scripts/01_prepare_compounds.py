# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "pandas==3.1.1",
#     "rdkit==2026.9.3",
# ]
# ///
"""Prepare the experimental aqueous solubility dataset."""

import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from rdkit import Chem, rdBase

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw_dataset/pubchem_bioassay"
OUTPUT = ROOT / "data/processed_data"

SOURCE = RAW / "aid_1645848.csv"
DESCRIPTION = RAW / "aid_1645848_description.json"

TARGET = "Kinetic Aqueous Solubility (ug/mL)"
SMILES = "PUBCHEM_EXT_DATASOURCE_SMILES"


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compound_id(smiles):
    return "mol_" + hashlib.sha256(smiles.encode("utf-8")).hexdigest()[:16]


def main():

    raw = pd.read_csv(SOURCE, dtype=str, low_memory=False)

    # Remove PubChem metadata rows.
    df = raw.loc[raw["PUBCHEM_RESULT_TAG"].str.fullmatch(r"\d+", na=False)].copy()

    exclusions = Counter()
    valid = []
    excluded = []

    for row in df.to_dict("records"):
        value = row[TARGET]
        smiles = row[SMILES]

        reason = None
        label = None
        canonical = None

        if pd.isna(value):
            reason = "missing_solubility"

        elif str(value).strip().startswith((">", "<", "≤", "≥", "=")):
            reason = "qualified_or_censored_solubility"

        else:
            try:
                label = float(value)

                if not math.isfinite(label) or label < 0:
                    reason = "invalid_solubility"

            except (ValueError, TypeError):
                reason = "non_numeric_solubility"

        if reason is None:
            if pd.isna(smiles) or not str(smiles).strip():
                reason = "missing_smiles"

            else:
                mol = Chem.MolFromSmiles(smiles.strip())

                if mol is None or mol.GetNumAtoms() == 0:
                    reason = "invalid_smiles"

                else:
                    canonical = Chem.MolToSmiles(
                        mol,
                        canonical=True,
                        isomericSmiles=True,
                    )

        if reason is not None:
            exclusions[reason] += 1

            excluded.append(
                {
                    "result_tag": row["PUBCHEM_RESULT_TAG"],
                    "sid": row["PUBCHEM_SID"],
                    "cid": row["PUBCHEM_CID"],
                    "original_solubility": value,
                    "reason": reason,
                }
            )

            continue

        valid.append(
            {
                "id": compound_id(canonical),
                "smiles": canonical,
                "original_smiles": smiles,
                "result_tag": row["PUBCHEM_RESULT_TAG"],
                "sid": row["PUBCHEM_SID"],
                "cid": row["PUBCHEM_CID"],
                "observed_solubility": label,
            }
        )

    annotations = pd.DataFrame(valid)

    if annotations.empty:
        raise ValueError("No valid experimental records")

    dataset = (
        annotations.groupby(["id", "smiles"], as_index=False)
        .agg(label=("observed_solubility", "median"))
        .sort_values("id")
        .reset_index(drop=True)
    )

    duplicate_summary = (
        annotations.groupby("id")["observed_solubility"]
        .agg(["size", "nunique", "min", "max", "median"])
        .reset_index()
    )

    repeated = duplicate_summary.loc[duplicate_summary["size"] > 1]

    conflicting = repeated.loc[repeated["nunique"] > 1]

    consolidated = len(annotations) - len(dataset)

    assert dataset.id.is_unique
    assert dataset.smiles.is_unique
    assert dataset.label.notna().all()
    assert set(dataset.id) == set(annotations.id)

    assert len(df) == (len(dataset) + consolidated + sum(exclusions.values()))

    OUTPUT.mkdir(parents=True, exist_ok=True)

    dataset_path = OUTPUT / "smiles.csv"
    dataset.to_csv(dataset_path, index=False)

    metadata = {
        "dataset_name": "chemical_solubility",
        "source": "PubChem BioAssay",
        "assay_id": 1645848,
        "source_url": ("https://pubchem.ncbi.nlm.nih.gov/bioassay/1645848"),
        "molecule_type": "chemical_compound",
        "molecule_format": "canonical_isomeric_smiles",
        "task": "regression",
        "label_definition": "Kinetic aqueous solubility",
        "measurement_unit": "ug/mL",
        "preparation_date_utc": datetime.now(timezone.utc).isoformat(),
        "criteria": {
            "exact_numeric_measurements_only": True,
            "include_censored_measurements": False,
            "allow_zero": True,
            "log_transformation": False,
            "preserve_stereochemistry": True,
            "remove_salts": False,
            "duplicate_policy": "Canonical isomeric SMILES",
            "repeated_measurement_aggregation": "median",
            "subsampling": False,
        },
        "counts": {
            "raw_rows": len(raw),
            "metadata_rows": len(raw) - len(df),
            "experimental_records": len(df),
            "excluded_records": dict(exclusions),
            "retained_measurements": len(annotations),
            "consolidated_duplicates": consolidated,
            "molecules_with_repeated_measurements": len(repeated),
            "molecules_with_differing_measurements": len(conflicting),
            "final_unique_compounds": len(dataset),
        },
        "label_summary": {key: float(value) for key, value in dataset.label.describe().items()},
        "source_files": {path.name: sha256_file(path) for path in [SOURCE, DESCRIPTION]},
        "software": {
            "rdkit": rdBase.rdkitVersion,
            "pandas": pd.__version__,
        },
        "record_audit": {
            "excluded_records": json.loads(pd.DataFrame(excluded).to_json(orient="records")),
            "repeated_measurements": json.loads(repeated.to_json(orient="records")),
            "repeated_measurement_annotations": json.loads(
                annotations.loc[annotations.id.isin(repeated.id)].to_json(orient="records")
            ),
        },
        "outputs": {
            dataset_path.name: sha256_file(dataset_path),
        },
    }

    (OUTPUT / "metadata_chemical_solubility.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    print("========== DATASET PREPARATION ==========")
    print("Raw rows:", len(raw))
    print("Experimental records:", len(df))

    print("\nExcluded records:")
    for reason, count in sorted(exclusions.items()):
        print(f"  {reason}: {count}")

    print("\nRetained measurements:", len(annotations))
    print("Consolidated duplicates:", consolidated)
    print("Repeated measurements:", len(repeated))
    print("Differing measurements:", len(conflicting))
    print("Final unique compounds:", len(dataset))

    print("\n========== SOLUBILITY DISTRIBUTION ==========")
    print(dataset.label.describe().to_string())

    print("\n========== REPEATED MEASUREMENTS ==========")
    print(repeated.head(20).to_string(index=False))

    print("\nDataset preparation completed.")


if __name__ == "__main__":
    main()
