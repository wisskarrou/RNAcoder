"""Typed input container for the TransformerEncoder.

Mirrors the interface of PyG ``Data`` so all encoders share the same
``forward(data)`` signature. The trainer constructs this after moving
tensors to device — no encoder-specific dispatch needed in ``_forward``.
"""

from __future__ import annotations

from dataclasses import dataclass
from torch import Tensor


@dataclass
class TransformerInput:
    """Input bundle for :class:`~RNAcoder.models.encoders.TransformerEncoder`.

    :param coords:     ``(B, n_residues, 37, 3)`` local-frame atom coordinates.
    :param atom_types: ``(B, n_residues, 37)``    long — ATOM_VOCAB indices.
    :param atom_mask:  ``(B, n_residues, 37)``    bool — present atom slots.
    """

    coords:     Tensor
    atom_types: Tensor
    atom_mask:  Tensor

    def to(self, device) -> "TransformerInput":
        """Move all tensors to *device*, mirroring PyG Data.to()."""
        return TransformerInput(
            coords=self.coords.to(device),
            atom_types=self.atom_types.to(device),
            atom_mask=self.atom_mask.to(device),
        )
