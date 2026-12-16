#!/usr/bin/env python3
# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "accelerate==1.16.0",
#     "pandas==3.1.1",
#     "torch==2.11.0",
#     "transformers==4.57.6",
# ]
# ///
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

CANONICAL = frozenset("ACDEFGHIKLMNPQRSTVWY")
AA3 = dict(
    zip(
        "ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR".split(),
        "ACDEFGHIKLMNPQRSTVWY",
    )
)
MODEL_ID = "facebook/esmfold_v1"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = PROJECT_ROOT / "data/processed_data/antibacterial_sequences/sequences.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "data/processed_data/antibacterial_structures"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--input", type=Path, default=DEFAULT_INPUT, help="Dataset with id,sequence,label columns"
    )
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT, help="Folder for structures and manifest"
    )
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto", help="On <12 GiB VRAM, auto selects CPU"
    )
    parser.add_argument("--limit", type=int, default=0, help="Maximum NEW predictions. 0 = all pending")
    parser.add_argument(
        "--max-length",
        type=int,
        default=None,
        help="Only select sequences up to this length; others stay pending",
    )
    parser.add_argument(
        "--pilot-balanced", action="store_true", help="Choose a reproducible class-balanced pilot"
    )
    parser.add_argument("--seed", type=int, default=42, help="Used only to choose the pilot subset")
    parser.add_argument("--chunk-size", type=int, default=64, help="Smaller reduces trunk memory usage")
    parser.add_argument(
        "--num-recycles",
        type=int,
        default=4,
        help="Keep constant across all runs for a comparable structure set",
    )
    parser.add_argument("--threads", type=int, default=8, help="PyTorch CPU threads")
    parser.add_argument(
        "--save-every", type=int, default=5, help="Save progress every N predictions and on exit"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate data and preview the selected sequences without loading model",
    )
    parser.add_argument(
        "--metadata-only",
        action="store_true",
        help="Refresh metadata and the Nextflow manifest from the existing summary without loading ESMFold or rewriting PDBs",
    )
    parser.add_argument(
        "--allow-low-vram", action="store_true", help="Explicitly attempt CUDA with under 12 GiB (likely OOM)"
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Recompute existing PDBs, including when settings change"
    )
    args = parser.parse_args(argv)
    for name in ("limit", "chunk_size", "num_recycles", "threads", "save_every"):
        value = getattr(args, name)
        if value < 0 if name == "limit" else value < 1:
            parser.error(f"--{name.replace('_', '-')} has an invalid value: {value}")
    if args.max_length is not None and args.max_length < 1:
        parser.error("--max-length must be positive")
    if args.metadata_only and args.dry_run:
        parser.error("--metadata-only cannot be combined with --dry-run")
    if args.metadata_only and args.overwrite:
        parser.error("--metadata-only cannot be combined with --overwrite")
    return args


def dataset_table(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    raw = pd.read_csv(path, dtype={"id": str}, keep_default_na=False)
    if not {"id", "sequence", "label"}.issubset(raw.columns):
        raise ValueError("Input CSV requires id,sequence,label columns")
    data = raw[["id", "sequence", "label"]].rename(columns={"id": "sequence_id"})
    if data.empty or not data.sequence_id.str.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*").all():
        raise ValueError("Expected nonempty input with filename-safe sequence IDs")
    if data[["sequence", "label"]].isna().any().any():
        raise ValueError("Missing sequence or label")
    data["sequence"] = data["sequence"].astype(str).str.strip().str.upper()
    if data.sequence.duplicated().any():
        raise ValueError("Duplicate peptide sequences found; fix notebook 01 first")
    if not data.label.isin([0, 1]).all():
        raise ValueError("Labels must be binary (0/1)")
    data["label"] = data["label"].astype(int)
    if data.sequence_id.duplicated().any():
        raise ValueError("Duplicate input IDs")
    data["length"] = data.sequence.str.len()
    data["valid_sequence"] = data.sequence.map(lambda s: bool(s) and set(s) <= CANONICAL)
    return data


def inspect_pdb(path: Path, expected_sequence: str) -> float:
    """Check single-chain residue identities and coordinates, return mean CA pLDDT."""
    residues = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.startswith("ATOM  ") or line[12:16].strip() != "CA":
                continue
            if line[16:17] not in (" ", "A"):
                continue
            key = (line[21:22], line[22:26], line[26:27])
            if key in residues:
                continue
            one = AA3.get(line[17:20])
            if one is None:
                raise ValueError("Unexpected PDB residue type")
            try:
                coords = [float(line[i : i + 8]) for i in (30, 38, 46)]
                plddt = float(line[60:66])
            except ValueError as exc:
                raise ValueError("Invalid PDB CA coordinates or B-factor") from exc
            if not all(abs(x) < float("inf") for x in coords + [plddt]):
                raise ValueError("Non-finite CA coordinates/B-factor")
            residues[key] = (one, plddt)
    pdb_seq = "".join(aa for aa, _ in residues.values())
    if pdb_seq != expected_sequence:
        raise ValueError(
            f"PDB sequence mismatch: got {len(pdb_seq)} residues, expected {len(expected_sequence)}"
        )
    if len({k[0] for k in residues}) != 1:
        raise ValueError("Expected one protein chain")
    scores = [p for _, p in residues.values()]
    if not scores or not all(0 <= p <= 100 for p in scores):
        raise ValueError("Unexpected pLDDT B-factors")
    # Older ESMFold conversions may store a 0–1 scale in the B-factor field.
    mean = sum(scores) / len(scores)
    if max(scores) <= 1.0:
        mean *= 100.0
    return round(mean, 3)


def atomic_csv(df: pd.DataFrame, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(output.name + ".tmp")
    df.to_csv(temp, index=False)
    os.replace(temp, output)


def create_manifest(data: pd.DataFrame, output: Path, settings: dict, overwrite: bool):
    summary = data[["sequence_id", "sequence", "label", "length"]].copy()
    summary["pdb_file"] = summary.sequence_id.map(lambda x: f"structures/{x}.pdb")
    summary["model_id"] = settings["model_id"]
    summary["num_recycles"] = settings["num_recycles"]
    summary["status"] = "pending"
    summary["mean_plddt"] = float("nan")
    summary["runtime_seconds"] = float("nan")
    summary["error"] = ""
    summary.loc[~data.valid_sequence, "status"] = "invalid_sequence"
    summary.loc[~data.valid_sequence, "error"] = "Noncanonical residues or empty sequence"

    previous_file = output / "structure_summary.csv"
    previous = None
    if previous_file.is_file():
        previous = pd.read_csv(previous_file, dtype={"sequence_id": str}, keep_default_na=False)
        if "runtime_seconds" in previous.columns:
            previous["runtime_seconds"] = pd.to_numeric(
                previous["runtime_seconds"].replace("", float("nan")),
                errors="raise",
            )
        if previous.sequence_id.duplicated().any():
            raise ValueError("Existing structure_summary.csv has duplicate sequence IDs")
        if not overwrite and previous_file.is_file():
            completed = previous.loc[previous.status == "success"]
            if not completed.empty:
                if "model_id" not in previous or "num_recycles" not in previous:
                    raise RuntimeError(
                        "Manifest lacks model provenance. Reconcile before resuming or use --overwrite."
                    )
                bad = completed.loc[
                    (completed.model_id.astype(str) != settings["model_id"])
                    | (pd.to_numeric(completed.num_recycles, errors="coerce") != settings["num_recycles"])
                ]
                if not bad.empty:
                    raise RuntimeError(
                        "Existing PDBs use a different model/recycles setting; use --overwrite or a new output folder."
                    )
        previous = previous.set_index("sequence_id", drop=False)

    for index, row in summary.loc[summary.status == "pending"].iterrows():
        pdb_path = output / row.pdb_file
        if pdb_path.is_file() and not overwrite:
            try:
                score = inspect_pdb(pdb_path, row.sequence)
                summary.at[index, "status"] = "success"
                summary.at[index, "mean_plddt"] = score
                if previous is not None and row.sequence_id in previous.index:
                    prior = previous.loc[row.sequence_id]
                    if prior["status"] == "success" and "runtime_seconds" in prior:
                        summary.at[index, "runtime_seconds"] = prior["runtime_seconds"]
            except (OSError, ValueError) as exc:
                summary.at[index, "error"] = f"Existing PDB invalid: {exc}"
    return summary


def select_rows(summary: pd.DataFrame, limit: int, max_length, balanced: bool, seed: int) -> pd.DataFrame:
    pending = summary.loc[summary.status == "pending"].copy()
    if max_length is not None:
        pending = pending.loc[pending.length <= max_length]
    # Deterministic selection: do not depend on CSV row order.
    pending = pending.sort_values(["length", "sequence_id"])
    if balanced and limit != 0:
        groups = {}
        for label in (0, 1):
            group = pending.loc[pending.label == label].copy()
            group["_random_key"] = group.sequence_id.map(
                lambda sid: hashlib.sha256(f"{seed}:{sid}".encode()).hexdigest()
            )
            groups[label] = group.sort_values("_random_key").index.tolist()
        indices = []
        while len(indices) < limit and (groups[0] or groups[1]):
            for label in (0, 1):
                if groups[label] and len(indices) < limit:
                    indices.append(groups[label].pop(0))
        return pending.loc[indices].drop(columns=["_random_key"], errors="ignore")
    return pending if limit == 0 else pending.head(limit)


def configure_device(requested: str, allow_low_vram: bool, torch):
    if requested == "cpu":
        return "cpu"
    if not torch.cuda.is_available():
        if requested == "cuda":
            raise RuntimeError("CUDA not detected by PyTorch; check CUDA build and environment")
        print("CUDA unavailable; using CPU.", flush=True)
        return "cpu"
    props = torch.cuda.get_device_properties(0)
    gib = props.total_memory / 1024**3
    print(f"GPU: {props.name}, VRAM: {gib:.2f} GiB", flush=True)
    if gib < 12 and not allow_low_vram:
        if requested == "cuda":
            raise RuntimeError(
                "ESMFold v1 will likely exceed 8 GiB GPU VRAM. Use --device cpu or explicitly --allow-low-vram."
            )
        print("Under 12 GiB VRAM: selecting CPU to avoid a likely CUDA out-of-memory error.", flush=True)
        return "cpu"
    return "cuda"


def load_model(device: str, chunk_size: int, threads: int):
    import torch
    from transformers import AutoTokenizer, EsmForProteinFolding

    torch.set_num_threads(threads)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    print(f"Loading {MODEL_ID} on {device}. The initial download is several GB.", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = EsmForProteinFolding.from_pretrained(MODEL_ID, low_cpu_mem_usage=True)
    model.eval()
    model.trunk.set_chunk_size(chunk_size)
    if device == "cuda":
        # Half precision only for the large language-model stem, not the folding trunk.
        model.esm = model.esm.half()
    model.to(device)
    print(f"PyTorch {torch.__version__}, GPU available: {torch.cuda.is_available()}", flush=True)
    return tokenizer, model


def run_prediction(sequence: str, tokenizer, model, device: str, num_recycles: int) -> str:
    import torch
    from transformers.models.esm.openfold_utils.feats import atom14_to_atom37
    from transformers.models.esm.openfold_utils.protein import Protein as OFProtein
    from transformers.models.esm.openfold_utils.protein import to_pdb

    inputs = tokenizer([sequence], return_tensors="pt", add_special_tokens=False)
    inputs = {key: tensor.to(device) for key, tensor in inputs.items()}
    with torch.inference_mode():
        out = model(**inputs, num_recycles=num_recycles)
        atom37 = atom14_to_atom37(out.positions[-1], out)
    protein = OFProtein(
        aatype=out.aatype[0].detach().cpu().numpy(),
        atom_positions=atom37[0].detach().cpu().numpy(),
        atom_mask=out.atom37_atom_exists[0].detach().cpu().numpy(),
        residue_index=out.residue_index[0].detach().cpu().numpy() + 1,
        b_factors=out.plddt[0].detach().cpu().numpy(),
        chain_index=(
            out.chain_index[0].detach().cpu().numpy()
            if getattr(out, "chain_index", None) is not None
            else None
        ),
    )
    result = to_pdb(protein)
    del inputs, out, atom37, protein
    return result


def _numeric_summary(values: pd.Series) -> dict:
    """JSON-safe, rounded descriptive statistics without changing source data."""
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    if numeric.empty:
        return {"count": 0, "min": None, "median": None, "mean": None, "max": None}
    return {
        "count": int(len(numeric)),
        "min": round(float(numeric.min()), 3),
        "median": round(float(numeric.median()), 3),
        "mean": round(float(numeric.mean()), 3),
        "max": round(float(numeric.max()), 3),
    }


def _display_path(path: Path) -> str:
    """Prefer relative repository paths so metadata can travel with the project."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def write_metadata(summary_path: Path, input_path: Path, output_dir: Path) -> Path:
    """Summarize EXISTING ESMFold outputs. Never imports/loads model or predicts."""
    if not summary_path.is_file():
        raise FileNotFoundError(f"No existing manifest: {summary_path}")
    manifest = pd.read_csv(summary_path, dtype={"sequence_id": str}, keep_default_na=False)
    required = {
        "sequence_id",
        "sequence",
        "label",
        "length",
        "pdb_file",
        "model_id",
        "num_recycles",
        "status",
        "mean_plddt",
        "runtime_seconds",
    }
    missing = sorted(required.difference(manifest.columns))
    if missing:
        raise ValueError(f"Manifest lacks expected columns: {missing}")
    if manifest.sequence_id.isna().any() or manifest.sequence_id.duplicated().any():
        raise ValueError("Manifest contains missing or duplicate sequence IDs")
    if manifest.sequence.isna().any() or not manifest.label.isin([0, 1]).all():
        raise ValueError("Manifest contains missing sequences or nonbinary labels")
    if not (manifest.sequence.str.len() == manifest.length).all():
        raise ValueError("Sequence lengths do not match manifest length column")

    source = dataset_table(input_path)
    if len(source) != len(manifest):
        raise ValueError(
            "Input dataset has changed since structures were predicted (different sequence count)"
        )
    expected = source.set_index("sequence_id")[["sequence", "label", "length"]].sort_index()
    actual = manifest.set_index("sequence_id")[["sequence", "label", "length"]].sort_index()
    if not expected.equals(actual):
        raise ValueError("Input dataset differs from the structure manifest. Do not mix different datasets.")
    input_sha256 = hashlib.sha256(input_path.read_bytes()).hexdigest()

    successes = manifest.loc[manifest.status.eq("success")].copy()
    status_counts = {str(k): int(v) for k, v in manifest.status.value_counts(dropna=False).items()}
    label_counts = {str(k): int(v) for k, v in manifest.label.value_counts().sort_index().items()}
    per_label = {}
    for label in (0, 1):
        group = manifest.loc[manifest.label.eq(label)]
        good = group.loc[group.status.eq("success")]
        per_label[str(label)] = {
            "sequences": int(len(group)),
            "successful_predictions": int(len(good)),
            "length_aa": _numeric_summary(group.length),
            "mean_plddt": _numeric_summary(good.mean_plddt),
        }

    # Paths in the manifest are relative to output_dir. Check existence, not geometry:
    # geometry and residue identity were checked when the predictions were saved.
    present = 0
    for item in successes.pdb_file:
        if pd.notna(item) and (output_dir / str(item)).is_file():
            present += 1

    export_path = output_dir / "manifest.csv"
    if present == len(source) == len(successes):
        for row in successes.itertuples():
            expected_path = f"structures/{row.sequence_id}.pdb"
            if row.pdb_file != expected_path:
                raise ValueError(f"Unexpected PDB path for {row.sequence_id}")
            inspect_pdb(output_dir / row.pdb_file, row.sequence)
        entries = successes[["sequence_id", "pdb_file"]].set_axis(["id", "path"], axis=1)
        atomic_csv(entries, export_path)
        print(f"Nextflow manifest saved: {export_path} ({len(entries)} structures)")
    else:
        export_path.unlink(missing_ok=True)
        print(f"Nextflow manifest pending: {present}/{len(source)} structures available.")

    model_ids = sorted(manifest.model_id.dropna().astype(str).unique().tolist())
    recycles = sorted(int(v) for v in pd.to_numeric(manifest.num_recycles, errors="raise").unique())
    plddt = pd.to_numeric(successes.mean_plddt, errors="coerce").dropna()
    conf_bins = {
        "below_50": int((plddt < 50).sum()),
        "50_to_below_70": int(((plddt >= 50) & (plddt < 70)).sum()),
        "70_to_below_90": int(((plddt >= 70) & (plddt < 90)).sum()),
        "90_and_above": int((plddt >= 90).sum()),
    }
    runtimes = pd.to_numeric(successes.runtime_seconds, errors="coerce").dropna()
    metadata = {
        "name_task": "antibacterial_structures",
        "name_source": "ESMFold",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input_dataset": {
            "file": _display_path(input_path),
            "sha256": input_sha256,
            "verified_against_manifest": input_sha256 is not None,
        },
        "output": {
            "structure_directory": _display_path(output_dir / "structures"),
            "structure_format": "pdb",
            "summary_file": _display_path(summary_path),
            "summary_sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
            "pdb_files_found_for_successful_rows": present,
            "pdb_files_missing_for_successful_rows": int(len(successes) - present),
        },
        "prediction": {
            "model_ids": model_ids,
            "num_recycles": recycles,
            "activity_labels_used_for_folding": False,
            "device": None,  # Not recorded by the original per-sequence manifest.
            "chunk_size": None,  # Not recorded by the original per-sequence manifest.
        },
        "dataset": {
            "number_of_sequences": int(len(manifest)),
            "number_of_unique_sequences": int(manifest.sequence.nunique()),
            "positive_examples": label_counts.get("1", 0),
            "negative_examples": label_counts.get("0", 0),
            "status_counts": status_counts,
            "success_rate_percent": round(100 * len(successes) / len(manifest), 3) if len(manifest) else None,
            "length_aa": _numeric_summary(manifest.length),
            "by_label": per_label,
        },
        "quality": {
            "metric": "mean_CA_plddt",
            "units": "0_to_100",
            "description": "Mean pLDDT across C-alpha atoms per predicted structure; reflects model confidence, not experimental validation.",
            "successful_predictions": _numeric_summary(plddt),
            "confidence_bins_by_structure_mean": conf_bins,
        },
        "runtime": {
            "per_successful_prediction_seconds": _numeric_summary(runtimes),
            "total_recorded_prediction_seconds": round(float(runtimes.sum()), 3),
            "note": "Sum of individual prediction times; excludes checkpoint download and model startup.",
        },
    }
    metadata_path = output_dir / "metadata_esmfold.json"
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    temp = metadata_path.with_name(metadata_path.name + ".tmp")
    temp.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(temp, metadata_path)
    print(
        f"Metadata saved: {metadata_path} | successful: {len(successes):,}/{len(manifest):,} | PDB files found: {present:,}",
        flush=True,
    )
    return metadata_path


def run(args, predict_fn=None) -> int:
    if args.metadata_only:
        write_metadata(args.output / "structure_summary.csv", args.input, args.output)
        return 0
    data = dataset_table(args.input)
    settings = {"model_id": MODEL_ID, "num_recycles": args.num_recycles}
    summary = create_manifest(data, args.output, settings, overwrite=args.overwrite)
    selected = select_rows(summary, args.limit, args.max_length, args.pilot_balanced, args.seed)
    print(
        f"Dataset: {len(data):,} | canonical: {data.valid_sequence.sum():,} | invalid: {(~data.valid_sequence).sum():,}"
    )
    print(
        f"Already valid: {(summary.status == 'success').sum():,} | pending: {(summary.status == 'pending').sum():,}"
    )
    selected_range = f"{selected.length.min()}–{selected.length.max()} aa" if len(selected) else "none"
    print(f"This run: {len(selected):,} | selected length range: {selected_range}")
    if len(selected):
        print(selected[["sequence_id", "label", "length"]].head(8).to_string(index=False))
    if args.dry_run:
        print("DRY RUN: no model was downloaded, and no files were written.")
        return 0
    structures = args.output / "structures"
    structures.mkdir(parents=True, exist_ok=True)
    summary_path = args.output / "structure_summary.csv"
    (args.output / "manifest.csv").unlink(missing_ok=True)
    atomic_csv(summary, summary_path)
    if not len(selected):
        print("No new sequences selected. Existing outputs were validated.")
        write_metadata(summary_path, args.input, args.output)
        return 0

    if predict_fn is None:
        import torch

        device = configure_device(args.device, args.allow_low_vram, torch)
        tokenizer, model = load_model(device, args.chunk_size, args.threads)
        predict_fn = lambda sequence: run_prediction(sequence, tokenizer, model, device, args.num_recycles)

    succeeded = failed = 0
    try:
        for j, (index, row) in enumerate(selected.iterrows(), 1):
            pdb_path = args.output / row.pdb_file
            tmp = pdb_path.with_suffix(".pdb.tmp")
            start = time.perf_counter()
            try:
                pdb = predict_fn(row.sequence)
                tmp.write_text(pdb, encoding="utf-8")
                plddt = inspect_pdb(tmp, row.sequence)
                os.replace(tmp, pdb_path)
                summary.at[index, "status"] = "success"
                summary.at[index, "mean_plddt"] = plddt
                summary.at[index, "runtime_seconds"] = round(time.perf_counter() - start, 3)
                summary.at[index, "error"] = ""
                succeeded += 1
            except Exception as exc:
                summary.at[index, "status"] = "failed"
                summary.at[index, "error"] = f"{type(exc).__name__}: {exc}"[:500]
                failed += 1
                if tmp.exists():
                    tmp.unlink()
                print(f"Failed {row.sequence_id}: {exc}", file=sys.stderr, flush=True)
                if "out of memory" in str(exc).lower():
                    atomic_csv(summary, summary_path)
                    raise RuntimeError(
                        "Out of memory; results already written are reusable. Reduce length or switch device."
                    ) from exc
            if j == 1 or j % args.save_every == 0:
                atomic_csv(summary, summary_path)
            print(
                f"[{j}/{len(selected)}] {row.sequence_id} ({row.length} aa): "
                f"{summary.at[index, 'status']}, {summary.at[index, 'runtime_seconds']} s",
                flush=True,
            )
    except KeyboardInterrupt:
        print("\nInterrupted; saving manifest for resumption.", file=sys.stderr)
        return 130
    finally:
        atomic_csv(summary, summary_path)
        write_metadata(summary_path, args.input, args.output)
    print(f"Finished: {succeeded} successful, {failed} failed; saved to {summary_path}")
    return 0 if not failed else 1


if __name__ == "__main__":
    try:
        sys.exit(run(parse_args()))
    except (FileNotFoundError, ValueError, RuntimeError, MemoryError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(2)
