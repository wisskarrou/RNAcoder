"""Minimal linear baseline encoder for RNA residue (pairs).

Architectural specificities
----------------------------------------------
- **Single linear projection**: the entire encoder is one ``nn.Linear`` that
  maps the flattened, masked ``(coords, atom-type one-hot)`` features directly
  to the latent vector — no embeddings, attention, message-passing, or
  nonlinearities. It exists to provide a lower-bound baseline: any more
  expressive encoder should outperform a plain linear projection of the raw
  per-atom features.

- **Masked flattening**: absent RNATOM37 slots are zeroed (in both the
  coordinate and one-hot atom-type blocks) before flattening, so the encoder
  sees a fixed-size, residue-composition-aware feature vector per sample.

Input requirements (from the collate batch dict)
------------------------------------------------
- ``coords``      (B, n_residues, 37, 3)   float32 local-frame coordinates
- ``atom_types``  (B, n_residues, 37)      long    ATOM_VOCAB indices
- ``atom_mask``   (B, n_residues, 37)      bool    present atom slots
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from RNAcoder.models.encoders.transformer_input import TransformerInput

N_ATOM_SLOTS = 37  # canonical RNATOM37 slots per residue


class LinearEncoder(nn.Module):
    """One ``nn.Linear`` mapping flattened ``(coords, atom-type one-hot)`` → latent.

    :param latent_dim: Output dimensionality — fed directly into the Decoder.
    :param n_atom_types: ATOM_VOCAB size + 1 (0 = padding/absent slot).
    :param n_residues: Residues per sample (2 for pairs, 1 for single residue).
    """

    def __init__(self, latent_dim: int = 128, n_atom_types: int = 50, n_residues: int = 2):
        super().__init__()
        self.n_residues   = n_residues
        self.n_atom_types = n_atom_types

        flat_dim  = n_residues * N_ATOM_SLOTS * (3 + n_atom_types)
        self.proj = nn.Linear(flat_dim, latent_dim)

    def forward(self, data: TransformerInput) -> torch.Tensor:
        """Encode a batch of residue (pairs) into one global latent vector.

        :param data: :class:`~RNAcoder.models.encoders.transformer_input.TransformerInput`
            with fields ``coords``, ``atom_types``, ``atom_mask``, all on device.
        :returns: ``(B, latent_dim)`` global embedding.
        """
        coords     = data.coords      # (B, R, 37, 3)   float32
        atom_types = data.atom_types  # (B, R, 37)      long
        atom_mask  = data.atom_mask   # (B, R, 37)      bool

        B = coords.shape[0]
        mask_f = atom_mask.unsqueeze(-1).float()  # (B, R, 37, 1)

        coords_flat = (coords * mask_f).reshape(B, -1)  # (B, R*37*3)

        type_onehot = F.one_hot(atom_types, num_classes=self.n_atom_types).float()
        type_flat   = (type_onehot * mask_f).reshape(B, -1)  # (B, R*37*n_atom_types)

        x = torch.cat([coords_flat, type_flat], dim=-1)  # (B, R*37*(3+n_atom_types))
        return self.proj(x)  # (B, latent_dim)
