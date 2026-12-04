"""SE(3)-Equivariant Graph Neural Network encoder for RNA residue pairs.

Based on EGNN (Satorras et al., 2021 — https://arxiv.org/abs/2102.09844).

Key properties vs PaiNN
-----------------------
- **No spherical harmonics**: equivariance is achieved purely through relative
  distances and displacement vectors, making the implementation simple and
  the forward pass fast.
- **SE(3)-equivariant**: invariant to rotations and translations (but not
  reflections, unlike E(3)-equivariant models). Appropriate for RNA local
  frames which have a defined handedness.
- **Input**: one-hot element encoding (``data.x``) — no electronic embeddings,
  no learned nuclear embedding, no NuclearEmbedding/zero-init issues.
- **Output**: ``(B, latent_dim)`` global vector via sum-pooling over atom
  embeddings — same interface as PaiNNEncoder so the Decoder is unchanged.

EGNN layer equations (per layer l)
-----------------------------------
    m_ij = φ_e(h_i^l, h_j^l, ||r_ij||², a_ij)          # edge message
    h_i^{l+1} = φ_h(h_i^l, Σ_j m_ij)                   # node update
    x_i^{l+1} = x_i^l + Σ_j (x_i^l - x_j^l) φ_x(m_ij) # coord update (equivariant)

where φ_e, φ_h, φ_x are MLPs and a_ij are optional edge attributes.
Coordinates are updated equivariantly but are not used as output — only
the invariant scalar node embeddings h are pooled into the latent vector.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.utils import scatter


class EGNNLayer(nn.Module):
    """One EGNN message-passing layer.

    :param hidden_dim: Width of node embeddings.
    :param edge_hidden_dim: Width of edge MLP hidden layer.
    :param act: Activation function.
    :param update_coords: If True, update atom coordinates equivariantly.
        Set to False on the last layer since coordinates are not used as output.
    :param residual: If True, add residual connection on node update.
    """

    def __init__(
        self,
        hidden_dim: int,
        edge_hidden_dim: int,
        act: nn.Module,
        update_coords: bool = True,
        residual: bool = True,
    ):
        super().__init__()
        self.update_coords = update_coords
        self.residual      = residual

        # φ_e: (h_i, h_j, d_ij², [optional edge attr]) → m_ij
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim + 1, edge_hidden_dim),
            act,
            nn.Linear(edge_hidden_dim, edge_hidden_dim),
            act,
        )

        # φ_h: (h_i, agg_m_i) → h_i_new
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_dim + edge_hidden_dim, hidden_dim),
            act,
            nn.Linear(hidden_dim, hidden_dim),
        )

        # φ_x: m_ij → scalar weight for displacement (x_i - x_j)
        if update_coords:
            self.coord_mlp = nn.Sequential(
                nn.Linear(edge_hidden_dim, edge_hidden_dim),
                act,
                nn.Linear(edge_hidden_dim, 1),
            )
            # Zero-init ensures coordinate updates start at 0 and grow slowly.
            # Without this, random weights produce ~2-3 Å shifts per layer,
            # corrupting the distance features seen by subsequent layers.
            nn.init.zeros_(self.coord_mlp[-1].weight)
            nn.init.zeros_(self.coord_mlp[-1].bias)

        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        h: Tensor,      # (N, hidden_dim)   node features
        x: Tensor,      # (N, 3)            atom coordinates
        edge_index: Tensor,  # (2, E)
    ) -> tuple[Tensor, Tensor]:
        """
        :returns: Updated ``(h, x)`` of same shape as input.
        """
        src, dst = edge_index  # src = j (source/neighbour), dst = i (center)

        # ---- Edge messages ----------------------------------------------
        diff    = x[dst] - x[src]                          # (E, 3)
        d_sq    = (diff ** 2).sum(dim=-1, keepdim=True)    # (E, 1)  invariant
        e_input = torch.cat([h[dst], h[src], d_sq], dim=-1)  # (E, 2H+1)
        m_ij    = self.edge_mlp(e_input)                   # (E, edge_hidden_dim)

        # ---- Node update ------------------------------------------------
        agg = scatter(m_ij, dst, dim=0, dim_size=h.size(0), reduce="sum")  # (N, edge_hidden_dim)
        h_new = self.node_mlp(torch.cat([h, agg], dim=-1))                 # (N, hidden_dim)
        if self.residual:
            h_new = h_new + h
        h_new = self.norm(h_new)

        # ---- Coordinate update (equivariant) ----------------------------
        if self.update_coords:
            w      = self.coord_mlp(m_ij)                  # (E, 1)  scalar weight
            # Normalise displacements for stability
            norm   = (d_sq + 1e-8).sqrt()                  # (E, 1)
            delta  = scatter(
                w * diff / norm, dst, dim=0,
                dim_size=x.size(0), reduce="sum"
            )                                              # (N, 3)
            x_new  = x + delta
        else:
            x_new = x

        return h_new, x_new


class EGNNEncoder(nn.Module):
    """SE(3)-equivariant encoder based on EGNN.

    :param n_onehot: Size of the one-hot element input vector (``data.x``
        feature dimension). Must match ``ONE_HOT_ENCODING`` vocabulary size.
    :param hidden_dim: Width of node embeddings throughout the network.
    :param latent_dim: Output dimensionality after the final projection.
    :param num_layers: Number of EGNN message-passing layers.
    :param edge_hidden_dim: Width of edge MLP hidden layers. Defaults to
        ``hidden_dim`` if None.
    :param dropout: Dropout applied after each node update (0 = disabled).
    """

    def __init__(
        self,
        n_elements: int = 6,
        hidden_dim: int = 128,
        latent_dim: int = 128,
        num_layers: int = 3,
        edge_hidden_dim: int | None = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.latent_dim  = latent_dim
        edge_hidden_dim  = edge_hidden_dim or hidden_dim
        act              = nn.SiLU()

        # Project atom type input to hidden_dim
        self.embedding = nn.Embedding(n_elements, hidden_dim)
        # Project residue of belonging (left/right) to hidden_dim
        self.residue_embedding = nn.Embedding(2, hidden_dim) 

        # Stack of EGNN layers; disable coord update on last layer
        self.layers = nn.ModuleList([
            EGNNLayer(
                hidden_dim=hidden_dim,
                edge_hidden_dim=edge_hidden_dim,
                act=nn.SiLU(),
                update_coords=(i < num_layers - 1),
                residual=True,
            )
            for i in range(num_layers)
        ])

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # Project pooled embedding to latent space
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, data: Data) -> Tensor:
        """Encode a batch of atom graphs.

        Expects the PyG ``Data`` object produced by ``pyg_from_flat``, with fields:
            - ``data.x``          (N_total,)            atom features
            - ``data.pos``        (N_total, 3)          atom coordinates
            - ``data.edge_index`` (2, E_total)
            - ``data.batch``      (N_total,)            sample index per atom

        :returns: ``(B, latent_dim)`` global embedding.
        """
        h = self.embedding(data.x.long())  # (N, hidden_dim) — atom type

        if hasattr(data, 'residue_membership') and data.residue_membership is not None:
            h = h + self.residue_embedding(data.residue_membership.long())  # (N, hidden_dim)
        x          = data.pos                          # (N, 3)
        edge_index = data.edge_index
        batch      = data.batch                        # (N,)

        for layer in self.layers:
            h, x = layer(h, x, edge_index)
            h    = self.dropout(h)

        # Sum-pool over atoms
        z = scatter(h, batch, dim=0, dim_size=batch.max().item() + 1, reduce="sum")  # (B, hidden_dim)

        return self.output_proj(z)  # (B, latent_dim)
