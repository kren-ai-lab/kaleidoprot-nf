#!/usr/bin/env python3
# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "modlamp==4.3.3",
#     "numpy==2.5.5",
#     "pandas==3.1.1",
# ]
# ///
"""Generate global modlAMP descriptors for the curated HemoPI sequences.

The external feature matrix retains the original sequence IDs and contains
only numerical descriptors. Labels remain in sequences.csv.
"""

import argparse
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

CASE_ROOT = Path(__file__).resolve().parent.parent
PH = 7.4
AMIDE = False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--data-path",
        type=Path,
        default=CASE_ROOT / "data" / "processed_data" / "sequences.csv",
        help="Curated sequence CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=CASE_ROOT / "results" / "representations",
        help="Directory for the external descriptor matrix.",
    )
    args = parser.parse_args()

    from modlamp.descriptors import GlobalDescriptor

    data = pd.read_csv(args.data_path, dtype={"id": str, "sequence": str})
    if not {"id", "sequence", "label"}.issubset(data.columns):
        raise ValueError("Expected columns: id, sequence, label.")
    if data.empty or data["id"].isna().any() or not data["id"].is_unique:
        raise ValueError("Expected non-empty input with unique, non-missing IDs.")
    if not data["sequence"].str.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]+", na=False).all():
        raise ValueError("Found missing or non-canonical sequences.")

    print(f"modlAMP version: {version('modlamp')}")
    print(f"Input sequences: {len(data)}")
    print(f"pH: {PH} | C-terminal amidation: {AMIDE}")

    # Compute the ten global descriptors in the original input order.
    descriptor = GlobalDescriptor(data["sequence"].tolist())
    descriptor.calculate_all(ph=PH, amide=AMIDE)
    values = np.asarray(descriptor.descriptor, dtype=float)
    names = list(descriptor.featurenames)
    if values.shape != (len(data), len(names)) or len(names) != 10:
        raise ValueError(f"Unexpected descriptor matrix shape: {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("Descriptor matrix contains NaN or infinite values.")

    result = pd.DataFrame(values, columns=names)
    result.insert(0, "id", data["id"].to_numpy())

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "modlamp_descriptors.csv"
    result.to_csv(output_path, index=False)

    print(f"Descriptor matrix: {len(result)} rows x {len(names)} features")
    print(f"Features: {', '.join(names)}")
    print(f"Saved: {output_path.resolve()}")


if __name__ == "__main__":
    main()
