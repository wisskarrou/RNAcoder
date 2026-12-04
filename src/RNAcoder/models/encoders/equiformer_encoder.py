"""EquiformerV3 encoder wrapper for RNAcoder.

Adapts ``EquiformerV3_OC`` (designed for OC20/OC22 energy prediction) to the
RNAcoder encoder interface:  ``forward(data) -> (B, latent_dim)``

Design choices
--------------
- Bypasses ``generate_graph`` entirely: edge_index, pos and atomic_numbers
  are taken directly from the pre-built PyG batch (assembled by _pyg_collate
  from the .pt bundles). edge_distance and edge_distance_vec are computed
  on-the-fly from pos and edge_index — cheap since the graph already exists.
- Uses only ``_forward_edge``, ``_forward_embedding``, ``_forward_blocks``
  from EquiformerV3_OC, skipping all force/stress/energy heads.
- Sets num_channels = latent_dim (no extra projection layer).
- Supports mean pooling and attention pooling over atoms per graph.
- PBC, forces, stress all disabled.

Input (PyG Batch assembled by _pyg_collate)
-------------------------------------------
  batch.pos             (N_total, 3)    atom positions (all samples concatenated)
  batch.atomic_number   (N_total,)      element indices (H=1, C=6, N=7, O=8, P=15, S=16)
  batch.edge_index      (2, E_total)    pre-computed kNN edges
  batch.batch           (N_total,)      sample index per atom
  batch.n_atoms         (B,)            atoms per sample (used for batch reconstruction)

Output
------
  z   (B, latent_dim)   one vector per sample
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.data import Batch

from RNAcoder.models.encoders.equiformerv3 import EquiformerV3_OC


class EquiformerV3Encoder(nn.Module):
    """Thin encoder wrapper around EquiformerV3_OC.

    :param latent_dim: Output dimensionality (= num_channels internally).
    :param num_layers: Number of EquiformerV3 transformer blocks.
    :param num_heads: Number of attention heads.
    :param lmax: Maximum spherical harmonic degree.
    :param mmax: Maximum spherical harmonic order.
    :param max_neighbors: Maximum edges per atom (used only for graph
        construction in OTF mode — irrelevant here since we bypass
        generate_graph, but required by the constructor).
    :param max_radius: Cutoff radius in Å (controls envelope and RBF range).
    :param num_radial_basis: Number of Gaussian RBF basis functions.
    :param max_num_elements: Size of the atomic-number embedding table.
    :param pooling: ``"mean"`` or ``"attention"``.
    :param attn_hidden_channels: Hidden channels in equivariant attention.
    :param attn_alpha_channels: Alpha channels per attention head.
    :param attn_value_channels: Value channels per attention head.
    :param ffn_hidden_channels: Hidden channels in FFN blocks.
    :param norm_type: Normalization type for EquiformerV3 layers.
    :param dropout: Drop-path rate forwarded to EquiformerV3.
    :param grad_checkpoint: If ``True``, wrap every EquiformerV3 transformer
        block in ``torch.utils.checkpoint`` (activation checkpointing), so
        block activations are recomputed during the backward pass instead of
        being kept alive. Trades ~30% extra compute for a large drop in peak
        GPU memory, which is what lets the batch sizes tuned on 80 GB H100s
        run unchanged on a 16 GB V100.
    """

    def __init__(
        self,
        latent_dim: int = 128,
        num_layers: int = 6,
        num_heads: int = 4,
        lmax: int = 2,
        mmax: int = 1,
        max_neighbors: int = 16,
        max_radius: float = 5.0,
        num_radial_basis: int = 64,
        max_num_elements: int = 128,
        pooling: str = "mean",
        attn_hidden_channels: int = 64,
        attn_alpha_channels: int = 32,
        attn_value_channels: int = 16,
        ffn_hidden_channels: int = 128,
        norm_type: str = "merge_layer_norm",
        dropout: float = 0.0,
        grad_checkpoint: bool = False,
    ):
        super().__init__()
        assert pooling in ("mean", "attention"), \
            f"pooling must be 'mean' or 'attention', got '{pooling}'"
        self.pooling    = pooling
        self.latent_dim = latent_dim

        # EquiformerV3 backbone — all force/stress/energy heads are disabled.
        # num_channels = latent_dim so no extra projection is needed.
        self._eq = EquiformerV3_OC(
            use_pbc=False,
            use_pbc_single=False,
            otf_graph=True,           # irrelevant: we never call generate_graph
            regress_forces=False,
            regress_stress=False,
            direct_prediction=True,   # keeps the simpler forward path
            max_neighbors=max_neighbors,
            max_radius=max_radius,
            num_radial_basis=num_radial_basis,
            max_num_elements=max_num_elements,
            num_layers=num_layers,
            num_channels=latent_dim,  # choice 3B: num_channels = latent_dim
            attn_hidden_channels=attn_hidden_channels,
            num_heads=num_heads,
            attn_alpha_channels=attn_alpha_channels,
            attn_value_channels=attn_value_channels,
            ffn_hidden_channels=ffn_hidden_channels,
            norm_type=norm_type,
            lmax=lmax,
            mmax=mmax,
            drop_path_rate=dropout,
            ffn_drop=dropout,
            alpha_drop=dropout,
            gradient_checkpointing_block_list=(
                [1] * num_layers if grad_checkpoint else None
            ),
        )

        # Residue-membership embedding: 2 values (0=origin, 1=partner residue).
        # Added to the l=0 scalar channel of the node embedding, same as atomic_numbers.
        # This gives the equivariant blocks an invariant signal distinguishing the
        # two residues in a pair without touching the equivariant (l>0) channels.
        self._residue_membership_emb = nn.Embedding(2, latent_dim)

        # Attention pooling: learns a scalar gate per atom from its embedding
        if pooling == "attention":
            self._pool_gate = nn.Sequential(
                nn.Linear(latent_dim, latent_dim // 2),
                nn.Tanh(),
                nn.Linear(latent_dim // 2, 1),
            )

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------

    def forward(self, data: Batch) -> torch.Tensor:
        """Encode a batch of RNA residue (pairs) into global latent vectors.

        :param data: PyG Batch with fields ``pos``, ``atomic_number``,
            ``edge_index``, ``batch``, ``n_atoms``,
            and optionally ``residue_membership`` (long, values 0/1).
        :returns: ``(B, latent_dim)`` embedding tensor.
        """
        pos               = data.pos                    # (N_total, 3)
        atomic_nums       = data.atomic_number.long()   # (N_total,)
        edge_index        = data.edge_index             # (2, E_total)
        batch_vec         = data.batch                  # (N_total,)  sample index per atom
        residue_membership = (
            data.residue_membership.long()              # (N_total,)  0=origin, 1=partner
            if hasattr(data, "residue_membership") and data.residue_membership is not None
            else None
        )

        # ---- Compute edge vectors and distances from pre-built graph --------
        # This is the only geometric computation we do on-the-fly.
        src, tgt         = edge_index[0], edge_index[1]
        edge_distance_vec = pos[tgt] - pos[src]              # (E, 3)
        edge_distance     = edge_distance_vec.norm(dim=1)    # (E,)

        # Set device/dtype on the inner model (required by EquiformerV3_OC)
        self._eq.device = pos.device
        self._eq.dtype  = pos.dtype

        # ---- EquiformerV3 forward (bypass generate_graph + all heads) -------
        edge_distance_rbf, edge_envelope_weight = self._eq._forward_edge(
            edge_distance, edge_distance_vec
        )

        source_atomic_numbers = atomic_nums[src]
        target_atomic_numbers = atomic_nums[tgt]

        x = self._forward_embedding_with_membership(
            atomic_nums, edge_distance_rbf, edge_index,
            edge_envelope_weight, residue_membership
        )

        x_scalar, x_full = self._eq._forward_blocks(
            x,
            source_atomic_numbers,
            target_atomic_numbers,
            edge_distance_rbf,
            edge_index,
            edge_envelope_weight,
            batch_vec,
        )
        # x_scalar: (N_total, latent_dim)  — per-atom scalar (l=0) features
        # x_full:   (N_total, (lmax+1)**2, latent_dim) — full per-atom spherical
        #           tensor, l=0 and higher, before this class discards l>0.

        # ---- Pooling: (N_total, latent_dim) → (B, latent_dim) --------------
        # Use data.num_graphs rather than batch_vec.max()+1: a sample can have
        # zero atoms (e.g. --backbone_only filtering a residue down to none of
        # its backbone atoms resolved), leaving no entries in batch_vec for it.
        # If that sample is last in the batch, batch_vec.max()+1 undercounts B.
        B = data.num_graphs
        pool_weights = self._pool_weights(x_scalar, batch_vec, B)
        z = self._weighted_pool(x_scalar, pool_weights, batch_vec, B)

        return z

    def _forward_embedding_with_membership(
        self,
        atomic_numbers: torch.Tensor,
        edge_distance: torch.Tensor,
        edge_index: torch.Tensor,
        edge_envelope_weight: torch.Tensor,
        residue_membership: torch.Tensor | None,
    ) -> torch.Tensor:
        """Call EquiformerV3 _forward_embedding then inject residue_membership.

        ``residue_membership`` is embedded into a (N, latent_dim) vector and
        added to ``x[:, 0, :]`` — the l=0 scalar channel — exactly where
        ``atomic_numbers`` is embedded. This keeps the l>0 equivariant channels
        untouched and makes the residue identity purely invariant, as intended.
        """
        # Standard EquiformerV3 embedding: atom-type + edge-degree
        x = self._eq._forward_embedding(
            atomic_numbers, edge_distance, edge_index, edge_envelope_weight
        )
        # x shape: (N_total, (lmax+1)^2, num_channels)
        # x[:, 0, :] is the l=0 scalar channel

        if residue_membership is not None:
            membership_emb = self._residue_membership_emb(residue_membership)
            # (N_total, num_channels) — add to scalar channel only
            x[:, 0, :] = x[:, 0, :] + membership_emb

        return x

    def _pool_weights(
        self,
        x: torch.Tensor,      # (N_total, latent_dim) -- scalar features (gate input)
        batch: torch.Tensor,  # (N_total,) int
        B: int,
    ) -> torch.Tensor:
        """Per-atom pooling weight, shared by the scalar and vector pools so
        both are reduced identically (same graph-membership normalisation,
        same learned gate). Computed from ``x`` (l=0, invariant) only, never
        from the l=1 vector features, so weighting a vector sum by it stays
        O(3)-equivariant.

        Mean pooling:
            w_v = 1 / |V_i|         for v in graph i

        Attention pooling:
            w_v = softmax over V_i of MLP(x_v)     (scalar gate)
        """
        if self.pooling == "mean":
            count = torch.zeros(B, device=x.device, dtype=x.dtype)
            count.index_add_(0, batch, torch.ones(x.size(0), device=x.device, dtype=x.dtype))
            return (1.0 / count.clamp(min=1))[batch]

        else:  # attention
            gates  = self._pool_gate(x).squeeze(-1)  # (N_total,)
            # Softmax over each graph's atoms separately
            # Compute per-graph max for numerical stability
            max_g  = torch.full((B,), float('-inf'), device=x.device, dtype=x.dtype)
            max_g.index_reduce_(0, batch, gates, reduce='amax', include_self=True)
            gates_shifted = gates - max_g[batch]
            gates_exp     = gates_shifted.exp()
            denom         = torch.zeros(B, device=x.device, dtype=x.dtype)
            denom.index_add_(0, batch, gates_exp)
            return gates_exp / denom[batch].clamp(min=1e-8)  # (N_total,)

    def _weighted_pool(
        self,
        feat: torch.Tensor,     # (N_total, ...) per-atom feature, any trailing shape
        weights: torch.Tensor,  # (N_total,) from _pool_weights
        batch: torch.Tensor,    # (N_total,) int
        B: int,
    ) -> torch.Tensor:
        """Weighted sum of ``feat`` per graph: ``out_i = sum_{v in V_i} w_v * feat_v``.
        """
        out = torch.zeros((B,) + feat.shape[1:], device=feat.device, dtype=feat.dtype)
        w = weights.view(-1, *([1] * (feat.dim() - 1)))
        out.index_add_(0, batch, feat * w)
        return out