"""Utilities to build and load canonical RNATOM37-ordered tensors.

For each residue pair, three arrays are stored in a ``.npz`` file alongside
the existing JSON:

- ``coords``     (74, 3)  float32 — local frame coordinates in RNATOM37 order
                                    (residue 0 at rows 0-36, residue 1 at 37-73)
- ``atom_mask``  (74,)    bool    — True where the atom is present
- ``atom_types`` (74,)    uint8   — global atom-name index (0 = empty slot)

The atom-name vocabulary is derived from the union of all names that appear in
RNATOM37 across all residue types, so it is compact and fixed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from RNAcoder.constants import RNATOM37, ATOM_VOCAB, NT_INDEX_TO_ATOM_IDX_TO_RANK, ATOM_FULL_TO_BROAD, UNKNOWN_RESIDUE_TYPE, BACKBONE_ONLY_RNATOM37_RANKS

N_RNATOM37 = 37   # slots per residue


def _residue_arrays(
    heavy_atoms_local: dict[str, list[float]],
    nt_type: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build (37, 3) coords, (37,) mask, (37,) atom_types for one residue.

    :param heavy_atoms_local: ``{atom_name: [x, y, z]}`` in the local frame.
    :param nt_type: Rectified nucleotide type (key into RNATOM37).
    :returns: ``(coords, atom_mask, atom_types)`` each length-37.
    """
    slots      = RNATOM37.get(nt_type, ())
    coords     = np.zeros((N_RNATOM37, 3), dtype=np.float32)
    atom_mask  = np.zeros(N_RNATOM37,     dtype=bool)
    atom_types = np.zeros(N_RNATOM37,     dtype=np.uint8)

    for i, atom_name in enumerate(slots):
        if atom_name is None:
            continue
        xyz = heavy_atoms_local.get(atom_name)
        if xyz is None:
            continue
        coords[i]     = xyz
        atom_mask[i]  = True
        atom_types[i] = ATOM_VOCAB.get(atom_name, 0)

    return coords, atom_mask, atom_types


def build_atom37_arrays(
    graph,
    residue_pair_name: str,
    pair_type: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build flat (74|37, *) arrays for a residue-pair networkx graph.

    Residue order follows the name: ``{res_i}_{res_j}`` → res_i fills rows
    0-36, res_j fills rows 37-73. For ``pair_type == "residues"`` only one
    residue is encoded and the output shape is ``(37, *)``.

    :param graph: Networkx graph with ``heavy_atoms_local`` and
        ``rectified_nt_full`` on each node.
    :param residue_pair_name: e.g. ``"1a9n.Q.0_1a9n.Q.22"`` or ``"1a9n.Q.0"``.
    :param pair_type: One of ``"base_pairs"``, ``"backbone"``, ``"residues"``.
    :returns: ``(coords, atom_mask, atom_types)`` as numpy arrays.
    """
    if pair_type in ("base_pairs", "backbone"):
        id_i, id_j = residue_pair_name.split("_", 1)
        node_ids = [id_i, id_j]
    else:
        node_ids = [residue_pair_name]

    all_coords, all_mask, all_types = [], [], []
    for node_id in node_ids:
        node_data         = graph.nodes[node_id]
        heavy_atoms_local = node_data.get("heavy_atoms_local", {})
        nt_type           = node_data.get("rectified_nt_full", "UNK")
        c, m, t = _residue_arrays(heavy_atoms_local, nt_type)
        all_coords.append(c)
        all_mask.append(m)
        all_types.append(t)

    return (
        np.concatenate(all_coords, axis=0),
        np.concatenate(all_mask,   axis=0),
        np.concatenate(all_types,  axis=0),
    )

def graph_tensors_to_atom37_arrays(pos_flat, x_flat, residue_membership, residue_types, compute_broad_atom_types):
    # infer the number of distinct residues in the residue singleton/residue pair
    n_residues = 1 if residue_membership is None else 2

    # Initialize the coordinates, atom types and mask arrays to return
    coords     = np.zeros((n_residues, N_RNATOM37, 3), dtype=np.float32)
    atom_mask  = np.zeros((n_residues, N_RNATOM37),     dtype=bool)
    atom_types = np.zeros((n_residues, N_RNATOM37),     dtype=np.int64)

    if compute_broad_atom_types:
        broad_atom_types = np.zeros((n_residues, N_RNATOM37),     dtype=np.int64)
    else:
        broad_atom_types = None
    
    # Iterate over the graph nodes (atoms of the residues set)
    for i in range(pos_flat.shape[0]):
        if residue_membership is not None:
            belonging_residue = residue_membership[i].item() # the index of the residue the current atom belongs to (left/right)
            residue_type = residue_types[belonging_residue].item() # the index of the residue type the current atom belongs to
        else:
            belonging_residue = 0
            residue_type = residue_types.item()

        # UNKNOWN_RESIDUE_TYPE marks a residue with no RNATOM37 entry (ResiduePairDataset(nt_types="all")):
        # it has no canonical slot layout, so it's left out of the atom37 view entirely — its atoms are
        # only ever consumed via the flat/graph representation (pos_flat/x_flat), not this dense matrix.
        if residue_type == UNKNOWN_RESIDUE_TYPE:
            continue

        RNATOM37_mapping = NT_INDEX_TO_ATOM_IDX_TO_RANK[residue_type] # the canonical RNATOM37 atom type idx-to-atom type RNATOM37 rank for the considered residue type
        atom_type = x_flat[i].item() # the (full) atom type of the current atom
        if atom_type not in RNATOM37_mapping:
            # Unknown-atom sentinel (or, defensively, any atom with no canonical slot for this
            # residue type): no atom37 rank to place it at, so it's left out of this dense view.
            continue
        RNATOM37_rank = RNATOM37_mapping[atom_type] # the rank of the considered atom in the RNATOM37 canonical order


        coords[belonging_residue, RNATOM37_rank] = pos_flat[i]
        atom_mask[belonging_residue, RNATOM37_rank] = 1 # there is an atom at that specific position

        atom_types[belonging_residue, RNATOM37_rank] = atom_type
        if compute_broad_atom_types: # classical categorical encoding
            broad_atom_types[belonging_residue, RNATOM37_rank] = ATOM_FULL_TO_BROAD[atom_type]

    return coords, atom_mask, atom_types, broad_atom_types


def backbone_only_flat_filter(pos_flat, x_flat, residue_membership, edge_index, residue_types):
    """Restrict flat atom tensors (and the edges between them) to --backbone_only atoms.

    Drops every flat atom whose RNATOM37 rank (for its residue's nucleotide type)
    is not in :data:`BACKBONE_ONLY_RNATOM37_RANKS`, then remaps ``edge_index`` to
    the reduced atom set (edges with a dropped endpoint are dropped too). Applying
    this before both ``pyg_from_flat`` and ``graph_tensors_to_atom37_arrays`` keeps
    the PyG graph and the dense atom37 view consistent for every encoder type.

    :returns: ``(pos_flat, x_flat, residue_membership, edge_index)`` filtered.
    """
    n_atoms = pos_flat.shape[0]
    keep = torch.zeros(n_atoms, dtype=torch.bool)
    for i in range(n_atoms):
        if residue_membership is not None:
            belonging_residue = residue_membership[i].item()
            residue_type = residue_types[belonging_residue].item()
        else:
            belonging_residue = 0
            residue_type = residue_types.item()

        if residue_type == UNKNOWN_RESIDUE_TYPE:
            continue

        RNATOM37_mapping = NT_INDEX_TO_ATOM_IDX_TO_RANK[residue_type]
        atom_type = x_flat[i].item()
        if atom_type not in RNATOM37_mapping:
            continue
        if RNATOM37_mapping[atom_type] in BACKBONE_ONLY_RNATOM37_RANKS:
            keep[i] = True

    keep_idx = keep.nonzero(as_tuple=True)[0]

    remap = torch.full((n_atoms,), -1, dtype=torch.long)
    remap[keep_idx] = torch.arange(keep_idx.shape[0])

    pos_flat_f           = pos_flat[keep_idx]
    x_flat_f             = x_flat[keep_idx]
    residue_membership_f = residue_membership[keep_idx] if residue_membership is not None else None

    src, dst    = edge_index[0], edge_index[1]
    edge_keep   = keep[src] & keep[dst]
    edge_index_f = torch.stack([remap[src[edge_keep]], remap[dst[edge_keep]]], dim=0)

    return pos_flat_f, x_flat_f, residue_membership_f, edge_index_f



def save_atom37_npz(npz_path: Path, coords, atom_mask, atom_types) -> None:
    """Save the three arrays to *npz_path* (overwrites if exists)."""
    np.savez(npz_path, coords=coords, atom_mask=atom_mask, atom_types=atom_types)


def load_atom37_npz(npz_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load arrays from *npz_path*; returns ``(coords, atom_mask, atom_types)``."""
    data = np.load(npz_path, mmap_mode="r")
    return data["coords"], data["atom_mask"], data["atom_types"]
