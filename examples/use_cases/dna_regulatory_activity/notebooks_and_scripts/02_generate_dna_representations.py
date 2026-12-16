#!/usr/bin/env python3
# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "numpy==2.5.5",
#     "pandas==3.1.1",
#     "pyarrow==26.0.1",
# ]
# ///
"""Generate nucleotide representations for the DeepSTARR dataset."""

import json
from contextlib import ExitStack
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data/processed_data/sequences.csv"
METADATA = ROOT / "data/processed_data/metadata_deepstarr.json"
OUTPUT = ROOT / "results/representations"

ALPHABET = "ACGT"
SEQUENCE_LENGTH = 249
BATCH_SIZE = 8192

LOOKUP = np.full(256, 255, dtype=np.uint8)

for index, nucleotide in enumerate(ALPHABET):
    LOOKUP[ord(nucleotide)] = index


def encode_sequences(sequences):
    """Convert DNA sequences into integer-coded nucleotides."""

    if not sequences.str.len().eq(SEQUENCE_LENGTH).all():
        raise ValueError("Unexpected sequence length")

    raw = "".join(sequences).encode("ascii")

    encoded = LOOKUP[np.frombuffer(raw, dtype=np.uint8)].reshape(-1, SEQUENCE_LENGTH)

    if np.any(encoded > 3):
        raise ValueError("Noncanonical nucleotide detected")

    return encoded


def one_hot_encoding(encoded):
    """Generate position-specific binary nucleotide features."""

    identity = np.eye(4, dtype=np.uint8)

    return identity[encoded].reshape(len(encoded), SEQUENCE_LENGTH * 4)


def kmer_frequency(encoded, k):
    """Calculate normalized overlapping k-mer frequencies."""

    n_rows, length = encoded.shape

    n_features = 4**k
    n_windows = length - k + 1

    codes = np.zeros(
        (n_rows, n_windows),
        dtype=np.int32,
    )

    for position in range(k):
        codes = codes * 4 + encoded[:, position : position + n_windows]

    offsets = np.arange(n_rows, dtype=np.int64)[:, None] * n_features

    counts = np.bincount(
        (codes + offsets).ravel(),
        minlength=n_rows * n_features,
    ).reshape(n_rows, n_features)

    frequencies = counts.astype(np.float32) / n_windows

    assert np.allclose(frequencies.sum(axis=1), 1.0)

    return frequencies


def make_table(ids, matrix, feature_names):
    """Convert a feature matrix into an Arrow table."""

    arrays = [pa.array(ids, type=pa.string())]

    arrays.extend(pa.array(matrix[:, i]) for i in range(matrix.shape[1]))

    return pa.Table.from_arrays(
        arrays,
        names=["id"] + feature_names,
    )


def main():

    OUTPUT.mkdir(parents=True, exist_ok=True)

    metadata = json.loads(METADATA.read_text(encoding="utf-8"))

    expected_rows = metadata["number_of_unique_sequences"]

    feature_names = {
        "one_hot": [
            f"pos_{position:03d}_{base}" for position in range(1, SEQUENCE_LENGTH + 1) for base in ALPHABET
        ],
        "kmer_2": ["freq_" + "".join(kmer) for kmer in product(ALPHABET, repeat=2)],
        "kmer_3": ["freq_" + "".join(kmer) for kmer in product(ALPHABET, repeat=3)],
    }

    paths = {name: OUTPUT / f"{name}_input.parquet" for name in feature_names}

    processed = 0
    seen_ids = set()

    print("========== DNA REPRESENTATIONS ==========")
    print("Expected sequences:", expected_rows)
    print("Batch size:", BATCH_SIZE)

    with ExitStack() as stack:
        writers = {}

        for chunk in pd.read_csv(
            INPUT,
            usecols=["id", "sequence"],
            chunksize=BATCH_SIZE,
        ):
            ids = chunk["id"].tolist()

            if not chunk.id.is_unique or seen_ids.intersection(ids):
                raise ValueError("Duplicated identifiers")

            seen_ids.update(ids)

            encoded = encode_sequences(chunk["sequence"])

            matrices = {
                "one_hot": one_hot_encoding(encoded),
                "kmer_2": kmer_frequency(encoded, 2),
                "kmer_3": kmer_frequency(encoded, 3),
            }

            for name, matrix in matrices.items():
                assert matrix.shape == (
                    len(chunk),
                    len(feature_names[name]),
                )

                assert np.isfinite(matrix).all()

                table = make_table(
                    ids,
                    matrix,
                    feature_names[name],
                )

                if name not in writers:
                    writers[name] = stack.enter_context(
                        pq.ParquetWriter(
                            paths[name],
                            table.schema,
                            compression="zstd",
                        )
                    )

                writers[name].write_table(table)

            processed += len(chunk)

            print(
                f"Processed: {processed:,}/{expected_rows:,}",
                flush=True,
            )

    assert processed == expected_rows

    print("\n========== OUTPUT VALIDATION ==========")

    for name, path in paths.items():
        parquet = pq.ParquetFile(path)

        n_rows = parquet.metadata.num_rows
        n_features = parquet.metadata.num_columns - 1

        assert n_rows == expected_rows
        assert n_features == len(feature_names[name])
        assert "label" not in parquet.schema.names

        print(
            f"{name}: "
            f"{n_rows:,} rows x {n_features:,} features "
            f"| {path.stat().st_size / 1024**2:.2f} MiB "
            "| PASS"
        )

    print("\nALL REPRESENTATION CHECKS PASSED")


if __name__ == "__main__":
    main()
