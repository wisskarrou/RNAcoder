"""Non-equivariant Transformer encoder for RNA residue pairs.

Architectural specificities
----------------------------------------------
- **Residue-membership one-hot**: a binary one-hot vector of size ``n_residues``
  is concatenated to the raw atom features (atom-type embedding + position MLP
  output) before the input projection. This is more parameter-efficient than a
  learned additive embedding and makes the residue signal explicit and
  non-interfering with other feature channels.

- **Input projection**: because the one-hot augments the feature dimension, a
  dedicated ``nn.Linear(d_atom + n_residues, d_model)`` projects the
  concatenated features to the transformer width in one step

- **Minimal input**: atom type + 3-D position + residue membership only.
  Residue type (A/C/G/U) is intentionally excluded to keep the encoder
  agnostic to nucleotide identity — the decoder is responsible for predicting it.

- **atom_mask as src_key_padding_mask**: absent RNATOM37 slots produce
  uninformative zero-projected features. Masking them from attention prevents
  these empty slots from diluting the representation.

- **Single global output vector via masked mean-pool**: all atom embeddings
  (across both residues) are averaged, ignoring absent slots, yielding one
  ``(B, latent_dim)`` vector per sample.

Input requirements (from the collate batch dict)
------------------------------------------------
- ``atom_types``  (B, n_residues, 37)      long    ATOM_VOCAB indices
- ``pos``         (B, n_residues, 37, 3)   float32 local-frame coordinates
- ``atom_mask``   (B, n_residues, 37)      bool    present atom slots
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from RNAcoder.models.encoders.transformer_input import TransformerInput
from RNAcoder.utils import _SwiGLUFFN, _TransformerLayer

N_ATOM_SLOTS = 37  # canonical RNATOM37 slots per residue


class TransformerEncoder(nn.Module):
  """Transformer encoder producing one global latent vector per RNA pair.

  :param latent_dim: Output dimensionality — fed directly into the Decoder.
  :param n_atom_types: ATOM_VOCAB size + 1 (0 = padding/absent slot).
  :param n_residues: Residues per sample (2 for pairs, 1 for single residue).
  :param d_atom: Width of the atom-type embedding before projection.
  :param d_model: Internal transformer width.
  :param nhead: Number of self-attention heads (must divide d_model).
  :param dim_feedforward: FFN hidden dimension inside each transformer layer.
  :param num_layers: Number of TransformerEncoderLayer stacks.
  :param dropout: Dropout rate.
  :param norm_first: Pre-LN (True, more stable) vs post-LN (False).
  """

  def __init__(
    self,
    latent_dim: int = 128,
    n_atom_types: int = 50,
    n_residues: int = 2,
    d_atom: int = 64,
    d_model: int = 256,
    nhead: int = 8,
    dim_feedforward: int = 512,
    num_layers: int = 4,
    dropout: float = 0.0,
    norm_first: bool = True,
    swiglu: bool = False,
  ):
    super().__init__()

    self.n_residues = n_residues
    self.latent_dim = latent_dim
    self.d_model    = d_model

    # ---- Raw feature encoders ---------------------------------------
    # Atom type vocabulary → dense vector
    self.atom_type_embedder = nn.Embedding(n_atom_types, d_atom, padding_idx=0)

    # 3-D local-frame coordinates → d_atom
    self.pos_embedder = nn.Sequential(
        nn.Linear(3, d_atom, bias=False),
        nn.SiLU(),
        nn.Linear(d_atom, d_atom),
    )

    # ---- Input projection -------------------------------------------
    # Concatenation: atom_emb (d_atom) + pos_emb (d_atom) + one_hot (n_residues)
    self.input_proj = nn.Linear(2 * d_atom + n_residues, d_model)

    # ---- Transformer layers -----------------------------------------
    def _make_ffn():
      if swiglu:
        # Dropout applied externally at the residual connection
        return _SwiGLUFFN(d_model, dim_feedforward)
      # For GELU, keep internal dropout for consistency with nn.TransformerEncoderLayer
      return nn.Sequential(
        nn.Linear(d_model, dim_feedforward),
        nn.GELU(approximate="tanh"),
        nn.Dropout(dropout),
        nn.Linear(dim_feedforward, d_model),
      )

    self.layers = nn.ModuleList([
      _TransformerLayer(d_model, nhead, _make_ffn(), dropout, norm_first)
      for _ in range(num_layers)
    ])
    self.norm = nn.LayerNorm(d_model)

    # ---- Global projection to latent space --------------------------
    self.proj = nn.Linear(d_model, latent_dim)

  def forward(self, data: TransformerInput) -> torch.Tensor:
    """Encode a batch of residue (pairs) into one global latent vector.

    :param data: :class:`~RNAcoder.models.encoders.transformer_input.TransformerInput`
        with fields ``atom_types``, ``coords``, ``atom_mask``, all on device.
    :returns: ``(B, latent_dim)`` global embedding.
    """
    atom_types = data.atom_types  # (B, R, 37)      long
    pos        = data.coords      # (B, R, 37, 3)   float32
    atom_mask  = data.atom_mask   # (B, R, 37)      bool

    B, R, S = atom_types.shape

    # ---- Atom-type and position embeddings --------------------------
    atom_emb = self.atom_type_embedder(atom_types)  # (B, R, 37, d_atom)
    pos_emb  = self.pos_embedder(pos)               # (B, R, 37, d_atom)

    # ---- Residue-membership one-hot ---------------------------------
    # residue_idx: (B, R, 37) long — which residue each slot belongs to
    residue_idx = (
        torch.arange(R, device=atom_types.device)
        .view(1, R, 1)
        .expand(B, R, S)
    )
    # one_hot: (B, R, 37, n_residues)
    one_hot = F.one_hot(residue_idx, num_classes=self.n_residues).float()

    # ---- Concatenate and project ------------------------------------
    x = torch.cat([atom_emb, pos_emb, one_hot], dim=-1)  # (B, R, 37, 2*d_atom + R)
    x = self.input_proj(x)                                # (B, R, 37, d_model)

    # ---- Flatten residues × slots into a token sequence -------------
    x         = x.view(B, R * S, self.d_model)   # (B, R*37, d_model)

    flat_mask = atom_mask.view(B, R * S)          # (B, R*37)  bool
    padding_mask = ~flat_mask                                # True = ignore
 
    for layer in self.layers:
      x = layer(x, src_key_padding_mask=padding_mask)
    x = self.norm(x)

    # ---- Global masked mean-pool ------------------------------------
    # Average over all present atom tokens across both residues
    mask_f = flat_mask.unsqueeze(-1).float()              # (B, R*37, 1)
    x = (x * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1)  # (B, d_model)

    return self.proj(x)  # (B, latent_dim)