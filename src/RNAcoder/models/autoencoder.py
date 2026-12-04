from __future__ import annotations
from typing import Optional, Union

import torch
import torch.nn as nn
from typing import Tuple, Optional
from torch import Tensor

from nequip.data import AtomicDataDict
from RNAcoder.models.encoders import PaiNNEncoder, TransformerEncoder, EGNNEncoder, EquiformerV3Encoder, LinearEncoder
from RNAcoder.models.bottleneck import build_bottleneck
from RNAcoder.constants import RNATOM37, ATOM_VOCAB

ATOM_MAPPING = RNATOM37
N_ATOM_MAPPING = len(next(iter(ATOM_MAPPING.values())))

# ---------------------------------------------------------------------------
# Element vocabulary
# ---------------------------------------------------------------------------

ELEMENT_VOCAB = ["C", "N", "O", "P", "S"]
N_ELEMENTS    = len(ELEMENT_VOCAB)
_elem2idx     = {e: i for i, e in enumerate(ELEMENT_VOCAB)}

def element_to_idx(elem: str) -> int:
    return _elem2idx.get(elem.upper())

# ---------------------------------------------------------------------------
# Standard residue → ATOM_MAPPING presence masks
# ---------------------------------------------------------------------------


def standard_mask(residue_type: str) -> Tensor:
    """Boolean (37,) mask for a standard nucleotide."""
    mapping = ATOM_MAPPING
    present = mapping.get(residue_type.upper())
    mask    = torch.zeros(N_ATOM_MAPPING, dtype=torch.bool)
    mask[list(present)] = True
    return mask


# ---------------------------------------------------------------------------
# Decoder
# ---------------------------------------------------------------------------

class Decoder(nn.Module):
    """
    MLP decoder: z → (2, 37, 3) ATOM_MAPPING coordinates + (2, 58) mask logits.
    Always outputs exactly 2 residues (one base pair).
    """
    def __init__(self, latent_dim: int, hidden_dim: int = 256, predict_residue_types = True, n_residues=2):
        super().__init__()
        self.predict_residue_types = predict_residue_types
        self.n_residues = n_residues
        if self.predict_residue_types:
            self.residue_head = nn.Sequential(
                nn.Linear(latent_dim, hidden_dim), nn.GELU(),
                nn.Linear(hidden_dim, self.n_residues * 5),
            )
            self.modified_residue_head = nn.Sequential(
                nn.Linear(latent_dim, hidden_dim), nn.GELU(),
                nn.Linear(hidden_dim, self.n_residues * 19),
            )
        self.atom_type_head = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, self.n_residues * N_ATOM_MAPPING * 41),
        )
        self.coord_head = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, self.n_residues * N_ATOM_MAPPING * 3),
        )

    def forward(self, z: Tensor) -> Tuple[Tensor, Tensor]:
        coords     = self.coord_head(z).view(-1, self.n_residues, N_ATOM_MAPPING, 3)  # (B, n_residues, 37, 3)
        atom_types = self.atom_type_head(z).view(-1, self.n_residues, N_ATOM_MAPPING, 41)  # (B, n_residues, 37, 41)

        if self.predict_residue_types:
            residue_type = self.residue_head(z).view(-1, self.n_residues, 5)  # (B, n_residues, 5)
            modified_residue_type = self.modified_residue_head(z).view(-1, self.n_residues, 19)  # (B, n_residues, 19)
            return coords, residue_type, modified_residue_type, atom_types

        return coords, atom_types


# ---------------------------------------------------------------------------
# Linear baseline decoder
# ---------------------------------------------------------------------------

class LinearDecoder(nn.Module):
    """
    Minimal linear baseline decoder: one ``nn.Linear`` per predicted output
    head, mapping the latent vector ``z`` straight to its target — no hidden
    layers or nonlinearities. Pairs with
    :class:`~RNAcoder.models.encoders.LinearEncoder` to form a fully-linear
    baseline autoencoder (selected via ``encoder_type="linear"``).
    """
    def __init__(self, latent_dim: int, predict_residue_types: bool = True, n_residues: int = 2):
        super().__init__()
        self.predict_residue_types = predict_residue_types
        self.n_residues = n_residues
        if self.predict_residue_types:
            self.residue_head          = nn.Linear(latent_dim, self.n_residues * 5)
            self.modified_residue_head = nn.Linear(latent_dim, self.n_residues * 19)
        self.atom_type_head = nn.Linear(latent_dim, self.n_residues * N_ATOM_MAPPING * 41)
        self.coord_head     = nn.Linear(latent_dim, self.n_residues * N_ATOM_MAPPING * 3)

    def forward(self, z: Tensor) -> Tuple[Tensor, Tensor]:
        coords     = self.coord_head(z).view(-1, self.n_residues, N_ATOM_MAPPING, 3)  # (B, n_residues, 37, 3)
        atom_types = self.atom_type_head(z).view(-1, self.n_residues, N_ATOM_MAPPING, 41)  # (B, n_residues, 37, 41)

        if self.predict_residue_types:
            residue_type = self.residue_head(z).view(-1, self.n_residues, 5)  # (B, n_residues, 5)
            modified_residue_type = self.modified_residue_head(z).view(-1, self.n_residues, 19)  # (B, n_residues, 19)
            return coords, residue_type, modified_residue_type, atom_types

        return coords, atom_types


# ---------------------------------------------------------------------------
# Top-level model
# ---------------------------------------------------------------------------

class Autoencoder(nn.Module):
    """
    Autoencoder for RNA nucleotide pairs.

    Parameters
    ----------
    latent_dim           : bottleneck embedding dimension
    type_names           : names of atom types
    r_max                : neighbourhood cutoff in Å
    l_max                : max spherical harmonic order
    num_enc/dec_layers   : Allegro layers in encoder / decoder

    Required AtomicDataDict fields
    -------------------------------------------------------
    res_index   (N,)       long  — residue index per atom [0, R)
    n_residues  int              — R (number of residues in the graph)
    atom_mask   (R, 58)   bool  — present ATOM_MAPPING slots
    ATOM_MAPPING_pos  (R, 58, 3)      — ground-truth coords (training only)
    """

    def __init__(
        self,
        encoder_type:          str   = "painn",
        framework:             str   = "autoencoder",
        n_atom_basis:          int   = 32,
        latent_dim:            int   = 64,
        num_enc_layers:        int   = 3,
        dec_hidden_dim:        int   = 64,
        predict_residue_types: bool  = True,
        n_residues:            int   = 2,
        sample_type_conditioning: bool = False,
        n_elements:            int   = 6,
        d_atom:                int   = 32,
        d_model:               int   = 128,
        nhead:                 int = 8,
        dim_feedforward:       int = 256,
        dropout:               float = 0.0,
        swiglu:                bool = False,
        backbone_only:         bool = False,
        # EquiformerV3 specific
        eq_pooling:          str   = "mean",
        eq_lmax:             int   = 2,
        eq_mmax:             int   = 1,
        eq_num_heads:        int   = 4,
        eq_attn_hidden:      int   = 64,
        eq_attn_alpha:       int   = 32,
        eq_attn_value:       int   = 16,
        eq_ffn_hidden:       int   = 128,
        eq_max_radius:       float = 5.0,
        eq_num_radial_basis: int   = 64,
        eq_dropout:          float = 0.0,
        eq_grad_checkpoint:  bool  = False,
        # Bottleneck (VQ-VAE) specific — see models/bottleneck.py
        vq_codebook_size:      int   = 20,
        vq_dim:                int   = 2,
        vq_num_codebooks:      int   = 1,
        vq_beta:               float = 0.25,
        vq_ema:                bool  = True,
        vq_ema_decay:          float = 0.99,
        vq_restart_dead_codes: bool  = True,
        fsq_levels:            tuple = (8, 6, 5),
        fsq_input_norm:        bool  = True,
    ):
        super().__init__()
        self.encoder_type = encoder_type
        self.framework = framework
        self.n_atom_basis = n_atom_basis
        self.latent_dim = latent_dim
        self.num_enc_layers = num_enc_layers
        self.dec_hidden_dim = dec_hidden_dim
        self.predict_residue_types = predict_residue_types
        self.n_residues = n_residues
        self.sample_type_conditioning = sample_type_conditioning
        self.n_elements = n_elements
        self.d_atom = d_atom
        self.d_model = d_model
        self.nhead = nhead
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout
        self.swiglu = swiglu
        # True iff this autoencoder was trained on --backbone_only samples (see
        # train.py / ResiduePairDataset.backbone_only). Purely a bookkeeping flag —
        # it doesn't change the model architecture (the decoder still predicts all
        # 37 RNATOM37 slots) — but downstream consumers (e.g.
        # evaluation/embeddings.py) read it to know they must build/subset their
        # dataset with backbone_only=True too, so encoder input matches training.
        self.backbone_only = backbone_only

        # Capture all constructor kwargs so CheckpointSaver can embed them in best.pt
        self._model_config = dict(
            encoder_type=encoder_type,
            framework=framework,
            n_atom_basis=n_atom_basis,
            latent_dim=latent_dim,
            num_enc_layers=num_enc_layers,
            dec_hidden_dim=dec_hidden_dim,
            predict_residue_types=predict_residue_types,
            n_residues=n_residues,
            sample_type_conditioning=sample_type_conditioning,
            n_elements=n_elements,
            d_atom=d_atom,
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            swiglu=swiglu,
            backbone_only=backbone_only,
            eq_pooling=eq_pooling,
            eq_lmax=eq_lmax,
            eq_mmax=eq_mmax,
            eq_num_heads=eq_num_heads,
            eq_attn_hidden=eq_attn_hidden,
            eq_attn_alpha=eq_attn_alpha,
            eq_attn_value=eq_attn_value,
            eq_ffn_hidden=eq_ffn_hidden,
            eq_max_radius=eq_max_radius,
            eq_num_radial_basis=eq_num_radial_basis,
            eq_dropout=eq_dropout,
            vq_codebook_size=vq_codebook_size,
            vq_dim=vq_dim,
            vq_num_codebooks=vq_num_codebooks,
            vq_beta=vq_beta,
            vq_ema=vq_ema,
            vq_ema_decay=vq_ema_decay,
            vq_restart_dead_codes=vq_restart_dead_codes,
            fsq_levels=tuple(fsq_levels),
            fsq_input_norm=fsq_input_norm,
        )

        # Constructor kwargs of the bottleneck alone — stored so encoder-only
        # checkpoints (encoder_best.pt) can rebuild the encoding path, which for
        # 'vae'/'vq_vae' includes the bottleneck.
        self._bottleneck_config = dict(
            framework=framework,
            latent_dim=latent_dim,
            vq_codebook_size=vq_codebook_size,
            vq_dim=vq_dim,
            vq_num_codebooks=vq_num_codebooks,
            vq_beta=vq_beta,
            vq_ema=vq_ema,
            vq_ema_decay=vq_ema_decay,
            vq_restart_dead_codes=vq_restart_dead_codes,
            fsq_levels=tuple(fsq_levels),
            fsq_input_norm=fsq_input_norm,
        )

        if self.encoder_type == "painn":
            if PaiNNEncoder is None:
                raise ImportError(
                    "encoder_type='painn' requires schnetpack, which failed to import "
                    "in this environment (see RNAcoder.models.encoders import warning)."
                )
            self.encoder = PaiNNEncoder(
                n_atom_basis=n_atom_basis,
                nb_layers=num_enc_layers,
                latent_dimension=latent_dim,
            )
        elif self.encoder_type == "transformer":
            self.encoder = TransformerEncoder(
                latent_dim=latent_dim,
                n_atom_types=len(ATOM_VOCAB)+1,
                n_residues=n_residues,
                d_atom=d_atom,
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                num_layers=num_enc_layers,
                dropout=dropout,
                swiglu=swiglu,
            )
        elif self.encoder_type == "egnn":
            self.encoder = EGNNEncoder(
                n_elements=n_elements,
                latent_dim=latent_dim,
                num_layers=num_enc_layers,
            )
        elif self.encoder_type == "equiformerv3":
            self.encoder = EquiformerV3Encoder(
                latent_dim=latent_dim,
                num_layers=num_enc_layers,
                num_heads=eq_num_heads,
                lmax=eq_lmax,
                mmax=eq_mmax,
                pooling=eq_pooling,
                attn_hidden_channels=eq_attn_hidden,
                attn_alpha_channels=eq_attn_alpha,
                attn_value_channels=eq_attn_value,
                ffn_hidden_channels=eq_ffn_hidden,
                max_radius=eq_max_radius,
                num_radial_basis=eq_num_radial_basis,
                dropout=dropout,
                grad_checkpoint=eq_grad_checkpoint,
            )
        elif self.encoder_type == "linear":
            self.encoder = LinearEncoder(
                latent_dim=latent_dim,
                n_atom_types=len(ATOM_VOCAB) + 1,
                n_residues=n_residues,
            )
        else:
            raise ValueError(
                f"Unknown encoder_type '{self.encoder_type}'. "
                "Choose from: 'painn', 'transformer', 'egnn', 'equiformerv3', 'linear'."
            )

        # Latent bottleneck — identity for 'autoencoder', a diagonal-Gaussian
        # posterior for 'vae', a codebook lookup for 'vq_vae'. It maps
        # latent_dim → latent_dim in every case, so the decoder (and every
        # downstream consumer of encode()) is unaffected by the choice.
        self.bottleneck = build_bottleneck(**self._bottleneck_config)

        # The 'linear' baseline pairs its single-layer encoder with an equally
        # minimal single-layer decoder; every other case uses the shared MLP Decoder.
        if self.encoder_type == "linear":
            self.decoder = LinearDecoder(latent_dim=latent_dim, predict_residue_types=predict_residue_types, n_residues=n_residues)
        else:
            self.decoder = Decoder(latent_dim=latent_dim, hidden_dim=dec_hidden_dim, predict_residue_types=predict_residue_types, n_residues=n_residues)

        # Unified encoder: a learned embedding of the sample type
        # (0=residue, 1=base_pair, 2=backbone) added to the latent before
        # decoding. This tells the shared decoder which of its output blocks to
        # populate (self / base-pair partner / backbone partner) for a given
        # input, since a 2-residue graph can be either a base pair or a backbone
        # connection.
        if self.sample_type_conditioning:
            self.sample_type_emb = nn.Embedding(3, latent_dim)

    def forward(
        self,
        data: AtomicDataDict.Type,
        sample_type: Optional[Tensor] = None,
        return_aux: bool = False,
    ) -> Union[Tuple[Tensor, Tensor, Tensor, Tensor], Tuple[Tensor, Tensor]]:
        """Encode, bottleneck, then decode.

        :param return_aux: When True, return ``(outputs, aux)`` instead of just
            ``outputs``, where ``aux`` is the bottleneck's
            :class:`~RNAcoder.models.bottleneck.BottleneckOutput` (regularisation
            loss, metrics, code indices). Off by default so callers that only
            want reconstructions keep the original return signature.
        """
        z = self.encoder(data)  # Residue pair embedding

        z, aux = self.bottleneck(z)

        if self.sample_type_conditioning and sample_type is not None:
            z = z + self.sample_type_emb(sample_type.long())

        decoder_out = self.decoder(z)

        if self.predict_residue_types:
            coords, residue_type, modified_residue_type, atom_types = decoder_out
            out = (coords, residue_type, modified_residue_type, atom_types)
        else:
            out = decoder_out

        return (out, aux) if return_aux else out

    def encode(self, data: AtomicDataDict.Type) -> Tensor:
        """Deterministic latent: posterior mean ('vae'), quantised vector
        ('vq_vae'), or the raw encoder output ('autoencoder')."""
        return self.bottleneck.encode(self.encoder(data))

    def encode_with_codes(
        self, data: AtomicDataDict.Type
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """:meth:`encode` plus the discrete code indices.

        :returns: ``(z, codes)`` where ``codes`` is ``(B, n_codebooks)`` long for
            ``framework="vq_vae"`` and ``None`` for the continuous frameworks.
        """
        z_e = self.encoder(data)
        return self.bottleneck.encode(z_e), self.bottleneck.codes(z_e)

    def decode(self, z: Tensor) -> Tuple[Tensor, Tensor]:
        return self.decoder(z)