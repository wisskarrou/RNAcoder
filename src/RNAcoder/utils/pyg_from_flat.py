"""Assemble a PyG Data object from pre-computed flat tensors in the .pt bundle.

No knn computation — ``edge_index`` is already stored in the bundle.
This is a pure data assembly step costing ~0 ms.
"""

from __future__ import annotations

import torch
from torch_geometric.data import Data

from RNAcoder.constants import ATOM_FULL_TO_BROAD, ATOM_FULL_TO_ATOMIC_NUMBER

def pyg_from_flat(
    pos_flat: torch.Tensor,            # (N, 3)
    x_flat: torch.Tensor,              # (N, d)
    residue_membership: torch.Tensor,  # (N,1)
    edge_index: torch.Tensor,          # (2, E)
    full_atom_type: bool = False,
) -> Data:
    """Assemble a PyG Data object from pre-computed bundle tensors.

    :param pos_flat: Atom positions ``(N, 3)``.
    :param x_flat: One-hot atom features ``(N, d)``.
    :param atomic_number_flat: Atomic numbers ``(N,)``.
    :param edge_index: Pre-computed edge index ``(2, E)``.
    :returns: PyG ``Data`` with fields ``x``, ``atomic_number``, ``pos``,
        ``edge_index``, ``n_atoms``.
    """
    if residue_membership is None:
        residue_membership = torch.zeros(pos_flat.size(0), dtype=torch.long)
    
    atomic_number = torch.zeros_like(x_flat)
    if not full_atom_type:
        x = torch.zeros_like(x_flat)
    for i in range(pos_flat.shape[0]):
        atom_type = x_flat[i].item()
        if not full_atom_type:
            x[i] = ATOM_FULL_TO_BROAD[atom_type]
        atomic_number[i] = ATOM_FULL_TO_ATOMIC_NUMBER[atom_type]

    return Data(
        x=x_flat if full_atom_type else x,
        atomic_number=atomic_number,
        pos=pos_flat,
        edge_index=edge_index,
        n_atoms=pos_flat.size(0),
        residue_membership=residue_membership
    )
