from __future__ import annotations


import torch

from RNAcoder.constants import RNATOM37_ORDER, ATOM_VOCAB, UNKNOWN_ATOM_TYPE, UNKNOWN_RESIDUE_TYPE

def build_pt(
    graph,
    residue_pair_name: str,
    pair_type: str,
    graph_construction: str = "knn",
    top_k: int = 16,
    threshold: float = 5.0,
) -> dict:
    """Build the plain-tensor bundle for one sample."""

    pos_list, atom_type_list, residue_membership_list = [], [], []
    residue_list = (
        residue_pair_name.split("_") if pair_type != "residues" else [residue_pair_name]
    )
    residue_types_list = [0] if pair_type=="residues" else [0,0]
    for idx, nt_id in enumerate(residue_list):
        ndata       = graph.nodes[nt_id]
        heavy_atoms = ndata["heavy_atoms_local"]
        rectified   = ndata["rectified_nt_full"]
        # rectified is None for a residue with no RNATOM37 entry (ResiduePairDataset(nt_types="all")):
        # it has no atom37 slot layout, so it's tagged with a sentinel instead of a real index.
        residue_type_idx = RNATOM37_ORDER[rectified] if rectified is not None else UNKNOWN_RESIDUE_TYPE
        if pair_type != "residues":
            residue_types_list[idx] = residue_type_idx
        else:
            residue_type = residue_type_idx
        for atom_name, atom_coords in sorted(heavy_atoms.items()):
            if atom_coords is None or any(c is None for c in atom_coords) or atom_name in {"O3P", "OP3"}:
                continue
            pos_list.append(atom_coords)
            # Unrecognized atom names (novel modifications) get tagged "unknown" instead of failing.
            atom_type_list.append(ATOM_VOCAB.get(atom_name, UNKNOWN_ATOM_TYPE))
            if pair_type != "residues":
                residue_membership_list.append(idx)

    pos_flat           = torch.tensor(pos_list, dtype=torch.float)
    atom_type             = torch.tensor(atom_type_list)
    if pair_type == "residues":
        residue_types = torch.tensor(residue_type)
    else:
        residue_membership = torch.tensor(residue_membership_list)
        residue_types = torch.tensor(residue_types_list)

    n_atoms = pos_flat.size(0)
    dm = torch.cdist(pos_flat, pos_flat)
    dm.fill_diagonal_(float("inf"))

    if graph_construction == "knn":
        k = min(top_k, n_atoms - 1)
        _, indices = dm.topk(k, largest=False, dim=1)
        indices, _ = torch.sort(indices, dim=1)
        source     = torch.arange(n_atoms).repeat_interleave(k)
        target     = indices.flatten()
        edge_index = torch.stack([source, target], dim=0)
    else:
        edges      = torch.nonzero(dm < threshold, as_tuple=False)
        edge_index = edges.t().contiguous()
    

    return {
        "pos_flat":           pos_flat,
        "x_flat":             atom_type,
        "residue_membership": residue_membership if pair_type != "residues" else None,
        "residue_types":      residue_types,
        "edge_index":         edge_index,
    }
