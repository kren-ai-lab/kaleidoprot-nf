#!/usr/bin/env python3
# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "biopython==1.88",
#     "matplotlib==3.11.2",
#     "numpy==2.5.5",
#     "scipy==1.18.1",
# ]
# ///
"""Analyze existing Eris structural representations for the PTPAMP case study.

Compare point-cloud and graph coordinates across the dataset, inspect selected
structures, and validate distance/contact matrices against the original PDB
coordinates. This script reads existing PDB and NPZ files; it does not invoke
Eris or overwrite representation artifacts. Only PNG figures are written.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from Bio.PDB import PDBParser
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
from scipy.spatial.distance import pdist, squareform

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STRUCTURES_DIR = PROJECT_ROOT / "data/processed_data/antibacterial_structures/structures"
REPRESENTATIONS_DIR = PROJECT_ROOT / "results_gpu/representations"
FIGURES_DIR = PROJECT_ROOT / "results_gpu/figures"
REPRESENTATIONS = (
    "atom_point_cloud",
    "atom_knn_graph",
    "residue_point_cloud",
    "residue_knn_graph",
    "residue_contact_graph",
    "residue_distogram",
    "residue_distogram_bins",
    "residue_contact_map",
    "residue_contact_map_bins",
    "residue_voxel_grid",
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--structures-dir",
        type=Path,
        default=STRUCTURES_DIR,
        help="Directory containing the predicted PDB structures.",
    )
    parser.add_argument(
        "--representations-dir",
        type=Path,
        default=REPRESENTATIONS_DIR,
        help="KaleidoProt-NF directory containing *_artifacts folders.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=FIGURES_DIR,
        help="Output directory for PNG figures (default: results_gpu/figures).",
    )
    parser.add_argument("--dpi", type=int, default=600, help="PNG resolution (default: 600).")
    parser.add_argument(
        "--sequence-ids",
        nargs=4,
        metavar="ID",
        help="Four ordered example IDs; defaults to the first four sorted PDB IDs with residue KNN graphs.",
    )
    parser.add_argument(
        "--contact-cutoff",
        type=float,
        default=8.0,
        help="Reference contact-map cutoff in angstroms (default: 8.0).",
    )
    args = parser.parse_args()
    if args.dpi <= 0 or not np.isfinite(args.contact_cutoff) or args.contact_cutoff <= 0:
        parser.error("DPI and contact cutoff must be positive.")
    if args.sequence_ids and len(set(args.sequence_ids)) != 4:
        parser.error("Provide four distinct sequence IDs.")
    return args


def artifact_path(root, representation, sequence_id):
    """Resolve the native NPZ layout published by KaleidoProt-NF."""
    return root / f"{representation}_artifacts" / sequence_id / representation / "data.npz"


def artifact_ids(root, representation):
    directory = root / f"{representation}_artifacts"
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    return {p.parent.parent.name for p in directory.glob(f"*/{representation}/data.npz") if p.is_file()}


def select_examples(structures_dir, root, requested_ids):
    pdb_ids = {p.stem for p in structures_dir.glob("*.pdb") if p.is_file()}
    if not pdb_ids:
        raise FileNotFoundError(f"No PDB files found in {structures_dir}")
    available = {rep: artifact_ids(root, rep) for rep in REPRESENTATIONS}
    for rep, ids in available.items():
        if not ids:
            raise ValueError(f"No native NPZ artifacts found for {rep}")
    # Preserve the original notebook's deterministic example selection.
    ids = list(requested_ids) if requested_ids else sorted(pdb_ids & available["residue_knn_graph"])[:4]
    if len(ids) != 4:
        raise ValueError("Four example structures are required.")
    for seq_id in ids:
        if seq_id not in pdb_ids:
            raise FileNotFoundError(structures_dir / f"{seq_id}.pdb")
        for rep in REPRESENTATIONS:
            if seq_id not in available[rep]:
                raise FileNotFoundError(artifact_path(root, rep, seq_id))
    print(f"PDB structures: {len(pdb_ids)}")
    for rep, rep_ids in available.items():
        print(
            f"  {rep}: {len(rep_ids)} artifacts; missing PDB IDs: {len(pdb_ids - rep_ids)}; extra IDs: {len(rep_ids - pdb_ids)}"
        )
    print("Selected sequence IDs:", ", ".join(ids))
    return ids


def save_figure(fig, output_dir, name, dpi):
    path = output_dir / f"analysis_{name}.png"
    try:
        fig.savefig(
            path,
            format="png",
            dpi=dpi,
            bbox_inches="tight",
            pad_inches=0.1,
            facecolor="white",
            transparent=False,
        )
    finally:
        plt.close(fig)
    print(f"Saved: {path}")


def compare_coordinates(root, level):
    """Compare stored point-cloud and KNN graph coordinates for shared IDs."""
    cloud_rep, graph_rep = f"{level}_point_cloud", f"{level}_knn_graph"
    cloud_ids, graph_ids = artifact_ids(root, cloud_rep), artifact_ids(root, graph_rep)
    common_ids = sorted(cloud_ids & graph_ids)
    if not common_ids:
        raise ValueError(f"No shared IDs for {cloud_rep} and {graph_rep}")
    same_shapes = same_coords = 0
    differences = []
    mismatched_ids = []
    for seq_id in common_ids:
        with (
            np.load(artifact_path(root, cloud_rep, seq_id), allow_pickle=False) as pc,
            np.load(artifact_path(root, graph_rep, seq_id), allow_pickle=False) as graph,
        ):
            a, b = pc["pos"], graph["pos"]
            same_shape = a.shape == b.shape
            same_coordinates = same_shape and np.allclose(a, b)
            same_shapes += int(same_shape)
            same_coords += int(same_coordinates)
            if same_shape and a.size:
                differences.append(float(np.max(np.abs(a - b))))
            if not same_coordinates:
                mismatched_ids.append(seq_id)
    print(f"\n{level.capitalize()} point cloud vs. KNN graph")
    print(f"Sequences compared: {len(common_ids)}")
    print(f"Point-cloud-only IDs: {len(cloud_ids - graph_ids)}")
    print(f"Graph-only IDs: {len(graph_ids - cloud_ids)}")
    print(f"Same shape: {same_shapes}")
    print(f"Same coordinates: {same_coords}")
    print(f"Maximum difference: {max(differences, default=float('nan'))}")
    if mismatched_ids:
        print("First mismatched IDs:", ", ".join(mismatched_ids[:10]))


def unique_edges(edge_index):
    """Remove self-loops and collapse directed duplicates for visualization."""
    edges = np.unique(np.sort(edge_index.T, axis=1), axis=0)
    return edges[edges[:, 0] != edges[:, 1]]


def load_positions(path, restore_centroid=False):
    with np.load(path, allow_pickle=False) as data:
        pos = data["pos"].copy()
        if restore_centroid and "centroid" in data.files:
            pos = pos + data["centroid"].reshape(3)
    return pos


def load_graph(path, restore_centroid=False):
    with np.load(path, allow_pickle=False) as data:
        pos = data["pos"].copy()
        if restore_centroid and "centroid" in data.files:
            pos = pos + data["centroid"].reshape(3)
        edges = unique_edges(data["edge_index"])
    return pos, edges


def set_spatial_axes(ax, points, cubic=False):
    points = np.asarray(points)
    low, high = points.min(axis=0), points.max(axis=0)
    span = np.maximum(high - low, 1e-6)
    if cubic:
        span[:] = span.max()
    middle = (low + high) / 2
    half = np.maximum(span * 0.55, 0.5)
    ax.set_xlim(middle[0] - half[0], middle[0] + half[0])
    ax.set_ylim(middle[1] - half[1], middle[1] + half[1])
    ax.set_zlim(middle[2] - half[2], middle[2] + half[2])
    ax.set_box_aspect(half)
    ax.set(xlabel="X (Å)", ylabel="Y (Å)", zlabel="Z (Å)")
    ax.view_init(elev=25, azim=45)


def plot_cloud_vs_graph(root, level, ids, output_dir, dpi):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), subplot_kw={"projection": "3d"})
    for ax, seq_id in zip(axes, ids):
        cloud = load_positions(artifact_path(root, f"{level}_point_cloud", seq_id))
        graph, edges = load_graph(artifact_path(root, f"{level}_knn_graph", seq_id))
        ax.add_collection3d(Line3DCollection(graph[edges], colors="royalblue", linewidths=0.5, alpha=0.3))
        ax.scatter(*cloud.T, s=45, color="darkorange", alpha=0.25, depthshade=False)
        ax.scatter(*graph.T, s=10, color="royalblue", alpha=0.95, depthshade=False)
        set_spatial_axes(ax, np.vstack((cloud, graph)), cubic=True)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_locator(MultipleLocator(5))
        ax.set_title(seq_id, fontsize=12)
    legend = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            color="darkorange",
            label=f"{level.capitalize()} point cloud",
        ),
        Line2D([], [], color="royalblue", label=f"{level.capitalize()} graph edges"),
        Line2D(
            [], [], marker="o", linestyle="none", color="royalblue", label=f"{level.capitalize()} graph nodes"
        ),
    ]
    fig.legend(handles=legend, loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save_figure(fig, output_dir, f"{level}_pointcloud_vs_graph", dpi)


def pdb_model(path):
    return PDBParser(QUIET=True).get_structure("protein", str(path))[0]


def pdb_residue_positions(model, residue_ids):
    """Match PDB C-alpha coordinates to the residue order stored in Eris."""
    residues = {}
    for chain in model:
        for residue in chain:
            if "CA" in residue:
                key = f"{chain.id}:{residue.id[1]}:{residue.id[2].strip()}:{residue.resname.strip()}"
                residues[key] = residue["CA"].coord
    missing = [rid for rid in residue_ids if rid not in residues]
    if missing:
        raise ValueError(f"Residues not found in PDB: {missing[:10]}")
    return np.asarray([residues[rid] for rid in residue_ids])


def add_pdb_reference(ax, model, style, opacity):
    """Draw a C-alpha trace or an atom-position reference, not a molecular cartoon."""
    positions = []
    for chain in model:
        trace = np.asarray([r["CA"].coord for r in chain if "CA" in r])
        if len(trace):
            if style == "trace":
                ax.plot(*trace.T, color="gray", linewidth=2, alpha=opacity)
                positions.append(trace)
            else:
                # Atom positions avoid inventing covalent bonds from graph edges.
                atoms = np.asarray([a.coord for a in chain.get_atoms()])
                if len(atoms):
                    ax.scatter(*atoms.T, s=9, color="gray", alpha=opacity, depthshade=False)
                    positions.append(atoms)
    if not positions:
        raise ValueError("No PDB reference coordinates found.")
    return np.vstack(positions)


def load_voxels(path):
    """Recover occupied voxel centers in the original PDB coordinate frame."""
    with np.load(path, allow_pickle=False) as data:
        occupancy = data["grid"][0]
        occupied = np.argwhere(occupancy > 0)
        origin = data["origin"].reshape(3)
        size = float(data["voxel_size"].reshape(-1)[0])
        centroid = data["centroid"].reshape(3) if "centroid" in data.files else np.zeros(3)
        shape = data["grid"].shape
    centers = origin + (occupied + 0.5) * size + centroid
    print(f"Occupied voxels: {len(centers)}; voxel size: {size} Å; grid shape: {shape}")
    return centers, size


def add_voxels(ax, centers, size, opacity):
    """Render occupied cells as cubes with their stored physical dimensions."""
    offsets = (
        np.array(
            [
                [-1, -1, -1],
                [1, -1, -1],
                [1, 1, -1],
                [-1, 1, -1],
                [-1, -1, 1],
                [1, -1, 1],
                [1, 1, 1],
                [-1, 1, 1],
            ]
        )
        * size
        / 2
    )
    faces = np.array([[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [0, 3, 7, 4]])
    if len(centers):
        corners = centers[:, None, :] + offsets[None, :, :]
        polygons = corners[:, faces, :].reshape(-1, 4, 3)
        ax.add_collection3d(
            Poly3DCollection(
                polygons, facecolors="red", edgecolors="firebrick", linewidths=0.25, alpha=opacity
            )
        )
        return corners.reshape(-1, 3)
    return np.empty((0, 3))


def plot_pdb_overlay(
    model,
    seq_id,
    root,
    output_dir,
    dpi,
    name,
    *,
    style="trace",
    graph_rep=None,
    cloud_rep=None,
    voxels=False,
    pdb_opacity=0.65,
    voxel_opacity=0.9,
):
    """Render a static equivalent of the notebook's interactive PDB overlays."""
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")
    points = [add_pdb_reference(ax, model, style, pdb_opacity)]
    reference_label = "PDB C-alpha trace" if style == "trace" else "PDB atom positions"
    legend = [
        Line2D(
            [],
            [],
            color="gray",
            marker=None if style == "trace" else "o",
            linestyle="-" if style == "trace" else "none",
            label=reference_label,
        )
    ]
    if voxels:
        centers, size = load_voxels(artifact_path(root, "residue_voxel_grid", seq_id))
        points.append(add_voxels(ax, centers, size, voxel_opacity))
        legend.append(Line2D([], [], marker="s", linestyle="none", color="red", label="Occupied voxels"))
    if graph_rep:
        pos, edges = load_graph(artifact_path(root, graph_rep, seq_id), restore_centroid=True)
        ax.add_collection3d(Line3DCollection(pos[edges], colors="darkorange", linewidths=0.7, alpha=0.55))
        color = "royalblue" if cloud_rep else "red"
        ax.scatter(*pos.T, s=18, color=color, alpha=0.9, depthshade=False)
        points.append(pos)
        legend.extend(
            [
                Line2D([], [], color="darkorange", label="Graph edges"),
                Line2D([], [], marker="o", linestyle="none", color=color, label="Graph nodes"),
            ]
        )
        print(f"{graph_rep}: {len(pos)} nodes; {len(edges)} undirected edges")
    if cloud_rep:
        cloud = load_positions(artifact_path(root, cloud_rep, seq_id), restore_centroid=True)
        ax.scatter(*cloud.T, s=9, color="green", depthshade=False)
        points.append(cloud)
        legend.append(Line2D([], [], marker="o", linestyle="none", color="green", label="Point cloud nodes"))
        print(f"{cloud_rep}: {len(cloud)} nodes")
    set_spatial_axes(ax, np.vstack(points))
    ax.set_title(f"{name.replace('_', ' ').capitalize()}\n{seq_id}")
    fig.legend(handles=legend, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    save_figure(fig, output_dir, name, dpi)


def compare_pdb_matrix(model, path, representation, cutoff):
    """Compute independent PDB references using the original notebook's conventions."""
    keys = {
        "residue_distogram": "dist",
        "residue_distogram_bins": "dist_bins",
        "residue_contact_map": "contact",
        "residue_contact_map_bins": "contact_bins",
    }
    with np.load(path, allow_pickle=False) as data:
        stored = data[keys[representation]].copy()
        eris_pos = data["pos"].copy()
        ids = data["residue_ids"].astype(str)
        edges = data["bin_edges"].copy() if representation.endswith("_bins") else None
    pdb_pos = pdb_residue_positions(model, ids)
    distances = squareform(pdist(pdb_pos))
    eris_distances = squareform(pdist(eris_pos))
    print(f"\nPDB vs. {representation}")
    print(f"Residues: {len(ids)}; chains: {sorted({rid.split(':')[0] for rid in ids})}")
    if representation == "residue_distogram":
        reference = distances
        centered_pdb = pdb_pos - pdb_pos.mean(axis=0)
        centered_eris = eris_pos - eris_pos.mean(axis=0)
        print("Coordinates match:", np.allclose(centered_pdb, centered_eris, atol=1e-4))
        print("Distances match:", np.allclose(reference, stored, atol=1e-4))
    else:
        print("Distances match:", np.allclose(distances, eris_distances, atol=1e-4))
        if edges is not None:
            reference = np.digitize(distances, edges).astype(np.uint8)
            reference[distances < edges[0]] = 1
            reference[distances >= edges[-1]] = 0
            print("Bin edges:", edges)
        else:
            reference = (distances < cutoff).astype(np.uint8)
            print(f"Contact cutoff: {cutoff} Å")
        # Distogram bins retain diagonal bin 1; contact encodings exclude self-contacts.
        if representation.startswith("residue_contact_map"):
            np.fill_diagonal(reference, 0)
    if reference.shape != stored.shape:
        raise ValueError(f"Matrix shape mismatch: PDB {reference.shape}, Eris {stored.shape}")
    difference = np.abs(reference.astype(float) - stored.astype(float))
    print("Mean absolute difference:", difference.mean())
    print("Maximum absolute difference:", difference.max())
    if representation != "residue_distogram":
        mismatch = reference != stored
        diagonal = np.count_nonzero(np.diag(mismatch))
        print("Matrices match:", np.array_equal(reference, stored))
        print("Matching entries (%):", 100 * np.mean(~mismatch))
        print("Total differences:", np.count_nonzero(mismatch))
        print("Differences on diagonal:", diagonal)
        print("Differences outside diagonal:", np.count_nonzero(mismatch) - diagonal)
        print("PDB diagonal:", np.unique(np.diag(reference)))
        print("Eris diagonal:", np.unique(np.diag(stored)))
    if representation == "residue_contact_map":
        mask = ~np.eye(len(distances), dtype=bool)
        contacts = distances[(reference == 1) & mask]
        noncontacts = distances[(reference == 0) & mask]
        print("Maximum contact distance:", contacts.max() if contacts.size else None)
        print("Minimum non-contact distance:", noncontacts.min() if noncontacts.size else None)
    return reference, stored, difference, edges


def plot_matrix_comparison(model, root, seq_id, representation, output_dir, dpi, cutoff):
    reference, stored, difference, edges = compare_pdb_matrix(
        model, artifact_path(root, representation, seq_id), representation, cutoff
    )
    is_contact = representation.startswith("residue_contact_map")
    is_bins = edges is not None
    is_binary = is_contact and not is_bins
    title = representation.removeprefix("residue_").replace("_", " ").title()
    label = "Bin index" if is_bins else "Contact" if is_binary else "Distance (Å)"
    vmax = len(edges) - 1 if is_bins else 1 if is_binary else max(reference.max(), stored.max())
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for index, (ax, matrix, panel) in enumerate(
        zip(axes, (reference, stored, difference), (f"PDB {title}", f"Eris {title}", "Absolute Difference"))
    ):
        image = ax.imshow(
            matrix,
            cmap="magma" if index == 2 else "gray_r" if is_contact else "viridis",
            origin="lower",
            interpolation="nearest",
            vmin=0,
            vmax=max(1, difference.max()) if index == 2 and is_contact else None if index == 2 else vmax,
        )
        ax.set(xlabel="Residue index", ylabel="Residue index", title=panel)
        color_label = (
            ("Bin difference" if is_bins else "Difference" if is_binary else label) if index == 2 else label
        )
        fig.colorbar(image, ax=ax, label=color_label, ticks=[0, 1] if is_binary else None)
    fig.suptitle(seq_id)
    fig.tight_layout()
    save_figure(fig, output_dir, f"pdb_vs_{representation}", dpi)


def main():
    args = parse_args()
    structures = args.structures_dir.resolve()
    root = args.representations_dir.resolve()
    output = args.figures_dir.resolve()
    if output == root or root in output.parents or output == structures or structures in output.parents:
        raise ValueError("Figures must be written outside the representation and structure directories.")
    ids = select_examples(structures, root, args.sequence_ids)
    output.mkdir(parents=True, exist_ok=True)
    print(f"Figures directory: {output}")
    for level in ("atom", "residue"):
        compare_coordinates(root, level)
        plot_cloud_vs_graph(root, level, (ids[0], ids[2]), output, args.dpi)

    overlay_id = ids[1]
    model = pdb_model(structures / f"{overlay_id}.pdb")
    overlay_args = (model, overlay_id, root, output, args.dpi)
    # Use the actual graph types from the notebook calls, not their section headings.
    plot_pdb_overlay(*overlay_args, "pdb_trace_vs_residue_contact_graph", graph_rep="residue_contact_graph")
    plot_pdb_overlay(*overlay_args, "pdb_atoms_vs_atom_knn_graph", style="atoms", graph_rep="atom_knn_graph")
    plot_pdb_overlay(
        *overlay_args, "pdb_atoms_vs_residue_contact_graph", style="atoms", graph_rep="residue_contact_graph"
    )

    matrix_id = ids[3]
    matrix_model = pdb_model(structures / f"{matrix_id}.pdb")
    for rep in (
        "residue_distogram",
        "residue_distogram_bins",
        "residue_contact_map",
        "residue_contact_map_bins",
    ):
        plot_matrix_comparison(matrix_model, root, matrix_id, rep, output, args.dpi, args.contact_cutoff)

    plot_pdb_overlay(*overlay_args, "pdb_trace_vs_residue_voxel_grid", voxels=True)
    plot_pdb_overlay(*overlay_args, "pdb_atoms_vs_residue_voxel_grid", style="atoms", voxels=True)
    plot_pdb_overlay(
        *overlay_args,
        "pdb_graph_pointcloud_voxels",
        style="atoms",
        voxels=True,
        graph_rep="residue_knn_graph",
        cloud_rep="residue_point_cloud",
        pdb_opacity=0.55,
        voxel_opacity=0.65,
    )
    print("\nAnalysis completed. Generated 12 PNG figures; no input artifacts were modified.")


if __name__ == "__main__":
    main()
