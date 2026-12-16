# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "numpy==2.5.5",
#     "pandas==3.1.1",
#     "pyarrow==26.0.1",
#     "rdkit==2026.9.3",
# ]
# ///
"""Generate molecular descriptors and fingerprints using RDKit."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data/processed_data/smiles.csv"
OUTPUT = ROOT / "results/representations"

DESCRIPTOR_NAMES = [
    "MolWt",
    "MolLogP",
    "MolMR",
    "TPSA",
    "NumHDonors",
    "NumHAcceptors",
    "NumRotatableBonds",
    "NumHeteroatoms",
    "HeavyAtomCount",
    "RingCount",
    "NumAromaticRings",
    "NumAliphaticRings",
    "FractionCSP3",
    "LabuteASA",
    "BertzCT",
    "BalabanJ",
]

MORGAN_RADIUS = 2
MORGAN_SIZE = 1024


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bit_vector_to_array(fp):

    array = np.zeros(fp.GetNumBits(), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(fp, array)

    return array


def save_matrix(name, ids, values, columns):

    matrix = pd.DataFrame(values, columns=columns)
    matrix.insert(0, "id", ids)

    assert matrix.id.is_unique
    assert np.isfinite(matrix.drop(columns="id").to_numpy(dtype=float)).all()

    path = OUTPUT / f"{name}_input.parquet"
    matrix.to_parquet(path, index=False)

    features = matrix.drop(columns="id")

    constant = features.columns[features.nunique() <= 1].tolist()

    print(f"\n{name}")
    print("Rows:", len(matrix))
    print("Features:", len(columns))
    print("Constant features:", len(constant))
    print("Output:", path)

    return {
        "file": path.name,
        "rows": len(matrix),
        "features": len(columns),
        "constant_features": constant,
        "sha256": sha256_file(path),
    }


def main():

    data = pd.read_csv(INPUT)

    assert data.id.is_unique
    assert data.smiles.is_unique

    OUTPUT.mkdir(parents=True, exist_ok=True)

    descriptor_functions = [getattr(Descriptors, name) for name in DESCRIPTOR_NAMES]

    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=MORGAN_RADIUS,
        fpSize=MORGAN_SIZE,
        includeChirality=True,
    )

    descriptors = []
    morgan = []
    maccs = []

    for row in data.itertuples(index=False):
        mol = Chem.MolFromSmiles(row.smiles)

        if mol is None:
            raise ValueError(f"Invalid SMILES: {row.id}")

        descriptors.append([function(mol) for function in descriptor_functions])

        morgan.append(bit_vector_to_array(generator.GetFingerprint(mol)))

        maccs.append(bit_vector_to_array(MACCSkeys.GenMACCSKeys(mol)))

    print("========== RDKIT REPRESENTATIONS ==========")

    outputs = {}

    outputs["rdkit_2d"] = save_matrix(
        "rdkit_2d",
        data.id,
        descriptors,
        DESCRIPTOR_NAMES,
    )

    outputs["morgan_1024"] = save_matrix(
        "morgan_1024",
        data.id,
        morgan,
        [f"morgan_{i:04d}" for i in range(MORGAN_SIZE)],
    )

    outputs["maccs_167"] = save_matrix(
        "maccs_167",
        data.id,
        maccs,
        [f"maccs_{i:03d}" for i in range(167)],
    )

    metadata = {
        "tool": "RDKit",
        "version": rdBase.rdkitVersion,
        "input_sha256": sha256_file(INPUT),
        "descriptor_names": DESCRIPTOR_NAMES,
        "morgan": {
            "radius": MORGAN_RADIUS,
            "fp_size": MORGAN_SIZE,
            "include_chirality": True,
            "type": "binary",
        },
        "maccs": {
            "fp_size": 167,
            "type": "binary",
        },
        "label_included": False,
        "outputs": outputs,
    }

    (OUTPUT / "metadata_rdkit.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\nAll representations generated successfully.")


if __name__ == "__main__":
    main()
