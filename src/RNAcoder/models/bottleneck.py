"""Latent bottlenecks: the module sitting between encoder and decoder.

Selected by ``Autoencoder(framework=...)`` / ``train.py --framework``:

===============  ================================  ================================
``framework``    class                             latent
===============  ================================  ================================
``autoencoder``  :class:`IdentityBottleneck`       deterministic, unregularised
``vae``          :class:`GaussianBottleneck`       diagonal-Gaussian posterior
``vq_vae``       :class:`VectorQuantizer`          discrete: index into a codebook
``fsq``          :class:`FiniteScalarQuantizer`    discrete: rounded scalar grid
===============  ================================  ================================

Every bottleneck exposes the same three-method interface, so the rest of the
codebase never branches on the framework:

``forward(z_e)``
    Returns ``(z, aux)`` where ``z`` is what the decoder consumes and ``aux`` is
    a :class:`BottleneckOutput` carrying the regularisation loss (KL for the VAE,
    commitment/codebook for the VQ-VAE), scalar metrics to log, and the discrete
    code indices when there are any.  The stochastic branch (posterior sampling,
    EMA codebook updates) is active only in ``train()`` mode.
``encode(z_e)``
    The deterministic embedding exported downstream — posterior mean for the VAE,
    quantised vector ``z_q`` for the VQ-VAE.  Same shape as ``z_e`` in all cases,
    which is what keeps ``embed.py``, ``evaluation/`` and the GNN token pipeline
    framework-agnostic.
``codes(z_e)``
    The discrete code indices ``(B, n_codebooks)``, or ``None`` for the
    continuous bottlenecks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

# Frameworks accepted by ``build_bottleneck`` / ``train.py --framework``.
FRAMEWORKS = ("autoencoder", "vae", "vq_vae", "fsq")

# Posterior log-variance is clamped to this range for numerical stability.
_LOGVAR_MIN, _LOGVAR_MAX = -30.0, 20.0


@dataclass
class BottleneckOutput:
    """What a bottleneck reports back to the trainer alongside the latent.

    :param loss: Scalar regularisation loss to add to the reconstruction loss.
        ``0`` for the plain autoencoder, the per-sample-mean KL for the VAE, and
        ``beta * commitment (+ codebook)`` for the VQ-VAE.  The trainer applies
        its own weight (``--w_kl`` and its warmup) on top.
    :param metrics: Scalars to log, e.g. ``vq_perplexity`` / ``vq_code_usage``.
    :param codes: ``(B, n_codebooks)`` long tensor of code indices, or ``None``.
    """

    loss: Tensor
    metrics: Dict[str, float] = field(default_factory=dict)
    codes: Optional[Tensor] = None


class IdentityBottleneck(nn.Module):
    """Pass-through bottleneck — reproduces the plain autoencoder exactly."""

    def forward(self, z_e: Tensor) -> Tuple[Tensor, BottleneckOutput]:
        return z_e, BottleneckOutput(loss=z_e.new_zeros(()))

    def encode(self, z_e: Tensor) -> Tensor:
        return z_e

    def codes(self, z_e: Tensor) -> Optional[Tensor]:
        return None


class GaussianBottleneck(nn.Module):
    """Diagonal-Gaussian posterior ``q(z|x) = N(mu, diag(sigma^2))``.

    A single linear layer maps the encoder output to ``2 * latent_dim`` moments
    that are split into mean and log-variance.  Training samples the posterior
    with the reparameterisation trick; evaluation uses the mean, so validation
    and every downstream embedding are deterministic.

    :param latent_dim: Dimension of the encoder output (and of the latent).
    """

    def __init__(self, latent_dim: int):
        super().__init__()
        self.latent_dim = latent_dim
        self.to_moments = nn.Linear(latent_dim, 2 * latent_dim)

    def _posterior(self, z_e: Tensor) -> Tuple[Tensor, Tensor]:
        mean, logvar = torch.chunk(self.to_moments(z_e), 2, dim=-1)
        return mean, logvar.clamp(_LOGVAR_MIN, _LOGVAR_MAX)

    def forward(self, z_e: Tensor) -> Tuple[Tensor, BottleneckOutput]:
        mean, logvar = self._posterior(z_e)
        var = logvar.exp()

        if self.training:
            z = mean + (0.5 * logvar).exp() * torch.randn_like(mean)
        else:
            z = mean

        # KL( N(mu, sigma^2) || N(0, I) ), summed over dims, averaged over batch.
        kl = 0.5 * (mean.pow(2) + var - 1.0 - logvar).sum(dim=-1).mean()

        return z, BottleneckOutput(
            loss=kl,
            metrics={"kl": kl.item(), "posterior_std": (0.5 * logvar).exp().mean().item()},
        )

    def encode(self, z_e: Tensor) -> Tensor:
        return self._posterior(z_e)[0]

    def codes(self, z_e: Tensor) -> Optional[Tensor]:
        return None


class VectorQuantizer(nn.Module):
    """Vector-quantised bottleneck: the latent becomes a discrete code.

    The encoder output is projected to a (typically much smaller) quantisation
    space of dimension ``vq_dim``, split into ``n_codebooks`` equal groups, and
    each group is replaced by its nearest entry in that group's codebook.  The
    quantised vector is projected back to ``latent_dim`` for the decoder, so the
    bottleneck is transparent to everything downstream.  Gradients flow through
    the quantisation step with the straight-through estimator.

    The defaults (``codebook_size=20``, ``vq_dim=2``, ``n_codebooks=1``) give one
    discrete state per sample out of 20, over a 2-D quantisation space — a
    structural alphabet in the spirit of a protein 3Di alphabet, transposed to
    RNA residues / base pairs / dinucleotides.

    :param latent_dim: Dimension of the encoder output.
    :param codebook_size: Number of entries per codebook (alphabet size).
    :param vq_dim: Dimension of the quantisation space.
    :param n_codebooks: Number of independent codebooks the ``vq_dim`` axes are
        split across (product quantisation).  Must divide ``vq_dim``.  ``1``
        means one code per sample; ``k`` multiplies the effective alphabet to
        ``codebook_size ** k`` at the cost of the single-token interpretation.
    :param beta: Commitment cost weighting how hard the encoder is pulled towards
        the code it selected.
    :param ema: Update codebook entries with an exponential moving average of the
        vectors assigned to them (stable, no codebook gradient).  When ``False``,
        entries are learned parameters trained by a codebook loss instead.
    :param ema_decay: EMA decay for cluster sizes and sums.
    :param ema_eps: Laplace-smoothing epsilon for the EMA cluster sizes.
    :param restart_dead_codes: Re-seed entries that stop being selected with
        random encoder outputs from the current batch (EMA mode only).
    :param dead_code_threshold: An entry counts as dead when its EMA cluster size
        falls below this fraction of the uniform per-entry occupancy
        (``batch_size / codebook_size``). Relative rather than absolute so the
        same value behaves the same across batch sizes and alphabet sizes.
    """

    def __init__(
        self,
        latent_dim: int,
        codebook_size: int = 20,
        vq_dim: int = 2,
        n_codebooks: int = 1,
        beta: float = 0.25,
        ema: bool = True,
        ema_decay: float = 0.99,
        ema_eps: float = 1e-5,
        restart_dead_codes: bool = True,
        dead_code_threshold: float = 0.1,
    ):
        super().__init__()
        if vq_dim % n_codebooks != 0:
            raise ValueError(
                f"vq_dim ({vq_dim}) must be divisible by n_codebooks ({n_codebooks})."
            )
        self.latent_dim          = latent_dim
        self.codebook_size       = codebook_size
        self.vq_dim              = vq_dim
        self.n_codebooks         = n_codebooks
        self.code_dim            = vq_dim // n_codebooks
        self.beta                = beta
        self.ema                 = ema
        self.ema_decay           = ema_decay
        self.ema_eps             = ema_eps
        self.restart_dead_codes  = restart_dead_codes
        self.dead_code_threshold = dead_code_threshold

        self.proj_in  = nn.Linear(latent_dim, vq_dim)
        self.proj_out = nn.Linear(vq_dim, latent_dim)

        codebook = torch.randn(n_codebooks, codebook_size, self.code_dim)
        if self.ema:
            # EMA codebooks are buffers, not parameters: they are updated by
            # running statistics rather than by the optimiser.
            self.register_buffer("codebook", codebook)
            self.register_buffer("ema_cluster_size", torch.ones(n_codebooks, codebook_size))
            self.register_buffer("ema_cluster_sum", codebook.clone())
        else:
            self.codebook = nn.Parameter(codebook)

    # -- quantisation --------------------------------------------------------

    def _quantize(self, z_e: Tensor) -> Tuple[Tensor, Tensor]:
        """``(B, vq_dim)`` → ``(z_q (B, n_codebooks, code_dim), indices (B, n_codebooks))``."""
        z_grouped = z_e.view(-1, self.n_codebooks, self.code_dim)          # (B, G, D)
        # Squared L2 distance to every entry of the group's codebook.
        dist = (
            z_grouped.pow(2).sum(-1, keepdim=True)                          # (B, G, 1)
            - 2.0 * torch.einsum("bgd,gkd->bgk", z_grouped, self.codebook)  # (B, G, K)
            + self.codebook.pow(2).sum(-1).unsqueeze(0)                     # (1, G, K)
        )
        indices = dist.argmin(dim=-1)                                       # (B, G)
        z_q = torch.gather(
            self.codebook.unsqueeze(0).expand(indices.size(0), -1, -1, -1),
            2,
            indices[..., None, None].expand(-1, -1, -1, self.code_dim),
        ).squeeze(2)                                                        # (B, G, D)
        return z_q, indices

    @torch.no_grad()
    def _ema_update(self, z_grouped: Tensor, indices: Tensor) -> None:
        """Move codebook entries towards the mean of the vectors assigned to them."""
        onehot = F.one_hot(indices, self.codebook_size).to(z_grouped.dtype)  # (B, G, K)

        cluster_size = onehot.sum(dim=0)                                     # (G, K)
        cluster_sum  = torch.einsum("bgk,bgd->gkd", onehot, z_grouped)       # (G, K, D)

        self.ema_cluster_size.mul_(self.ema_decay).add_(cluster_size, alpha=1 - self.ema_decay)
        self.ema_cluster_sum.mul_(self.ema_decay).add_(cluster_sum, alpha=1 - self.ema_decay)

        # Laplace smoothing keeps rarely-used entries from blowing up.
        n = self.ema_cluster_size.sum(dim=-1, keepdim=True)
        smoothed = (
            (self.ema_cluster_size + self.ema_eps)
            / (n + self.codebook_size * self.ema_eps)
            * n
        )
        self.codebook.copy_(self.ema_cluster_sum / smoothed.unsqueeze(-1))

        if self.restart_dead_codes:
            # Scale the threshold by the occupancy a uniformly-used codebook
            # would give each entry on a batch this size.
            floor = self.dead_code_threshold * z_grouped.size(0) / self.codebook_size
            dead = self.ema_cluster_size < floor                             # (G, K)
            if dead.any():
                # Re-seed each dead entry on a random encoder output of this batch.
                pick = torch.randint(
                    z_grouped.size(0), (self.n_codebooks, self.codebook_size),
                    device=z_grouped.device,
                )
                fresh = z_grouped[pick, torch.arange(self.n_codebooks, device=z_grouped.device)[:, None]]
                self.codebook[dead] = fresh[dead]
                self.ema_cluster_sum[dead] = fresh[dead]
                self.ema_cluster_size[dead] = 1.0

    def forward(self, z_e_latent: Tensor) -> Tuple[Tensor, BottleneckOutput]:
        z_e = self.proj_in(z_e_latent)                                       # (B, vq_dim)
        z_q, indices = self._quantize(z_e)
        z_grouped = z_e.view(-1, self.n_codebooks, self.code_dim)

        if self.ema and self.training:
            # Entries move towards this batch's assignments; z_q above (and the
            # losses below) still reflect the codebook the assignment was made on.
            self._ema_update(z_grouped.detach(), indices)

        commitment = F.mse_loss(z_grouped, z_q.detach())
        loss = self.beta * commitment
        if not self.ema:
            # Without EMA the entries are parameters and need their own gradient.
            loss = loss + F.mse_loss(z_q, z_grouped.detach())

        # Straight-through: decoder sees z_q, encoder gets z_q's gradient.
        z_q_st = z_grouped + (z_q - z_grouped).detach()
        z = self.proj_out(z_q_st.reshape(-1, self.vq_dim))

        with torch.no_grad():
            probs = (
                F.one_hot(indices, self.codebook_size).to(z_e.dtype).mean(dim=0)  # (G, K)
            )
            perplexity = torch.exp(-(probs * (probs + 1e-10).log()).sum(dim=-1)).mean()
            usage = (probs > 0).to(z_e.dtype).sum(dim=-1).mean()

        return z, BottleneckOutput(
            loss=loss,
            metrics={
                "vq_commitment": commitment.item(),
                "vq_perplexity": perplexity.item(),
                "vq_code_usage": usage.item(),
            },
            codes=indices,
        )

    def encode(self, z_e_latent: Tensor) -> Tensor:
        z_q, _ = self._quantize(self.proj_in(z_e_latent))
        return self.proj_out(z_q.reshape(-1, self.vq_dim))

    def codes(self, z_e_latent: Tensor) -> Tensor:
        return self._quantize(self.proj_in(z_e_latent))[1]


class FiniteScalarQuantizer(nn.Module):
    """Finite Scalar Quantization: quantise each latent channel independently.

    The encoder output is projected to ``len(levels)`` scalar channels; channel
    *i* is squashed into a bounded range and rounded to one of ``levels[i]``
    integer values. The implied vocabulary is the Cartesian product of the
    per-channel level sets, so a sample's discrete code is a single index in
    ``[0, prod(levels))`` obtained by mixed-radix composition.

    Compared with :class:`VectorQuantizer` this has no codebook parameters, no
    commitment or codebook loss, no EMA, and no dead codes to restart — rounding
    is the entire quantiser, and gradients pass through it with a
    straight-through estimator. Every code in the vocabulary is reachable by
    construction, which is what makes large vocabularies practical here: the
    codebook-collapse failure mode simply does not exist.

    ``levels`` follows the FSQ design rule of keeping each per-channel count at
    or above five where possible, so the partition stays finer than binary.
    Example configurations and the vocabularies they imply::

        (8, 6, 5)        ->  240 codes   ( 7.91 bits)
        (8, 5, 5, 5)     -> 1000 codes   ( 9.97 bits)
        (7, 5, 5, 5, 5)  -> 4375 codes   (12.09 bits)

    :param latent_dim: Dimension of the encoder output.
    :param levels: Number of quantisation levels per channel. Its length is the
        quantisation dimension and its product is the vocabulary size.
    :param eps: Shrinks the bounding range slightly so ``tanh`` does not have to
        saturate to reach the outermost level.
    :param input_norm: Standardise the projected activations per channel across
        the batch before bounding. **Keep this on.** The grid has unit spacing in
        bounded space, so if the encoder's projected output has a standard
        deviation well below one cell, every sample of the dataset falls in the
        same cell and the quantiser emits a single constant code. That state is a
        fixed point rather than a slow start: inside one cell the decoder output
        is exactly constant, so the true gradient with respect to the spread is
        zero and only the straight-through estimator's (fictitious) gradient
        remains, far too small to ever push a sample across a boundary.
        Normalising the channels makes the working scale independent of whatever
        the encoder happens to output. Training uses batch statistics, so the
        spread is correct from the first step; ``eval()`` uses the running
        statistics, which need a few hundred batches to converge — well inside
        the first epoch here, but it means a mid-epoch eval on a fresh model can
        still look collapsed.

    Reference: Mentzer et al., "Finite Scalar Quantization: VQ-VAE Made Simple",
    ICLR 2024.
    """

    def __init__(self, latent_dim: int, levels: Sequence[int], eps: float = 1e-3,
                 input_norm: bool = True):
        super().__init__()
        levels = tuple(int(v) for v in levels)
        if not levels:
            raise ValueError("fsq levels must be a non-empty sequence.")
        if any(v < 2 for v in levels):
            raise ValueError(f"Every fsq level must be >= 2 (got {levels}).")

        self.levels = levels
        self.n_channels = len(levels)
        self.codebook_size = int(math.prod(levels))
        self.eps = eps

        self.proj_in = nn.Linear(latent_dim, self.n_channels)
        self.proj_out = nn.Linear(self.n_channels, latent_dim)
        self.input_norm = (
            nn.BatchNorm1d(self.n_channels) if input_norm else nn.Identity()
        )

        lv = torch.tensor(levels, dtype=torch.float32)
        self.register_buffer("_lv", lv, persistent=False)
        # Half-width used to renormalise the integer grid to ~[-1, 1].
        self.register_buffer("_half_width", torch.div(lv, 2, rounding_mode="floor"),
                             persistent=False)
        # Mixed-radix place values: [1, L0, L0*L1, ...].
        self.register_buffer(
            "_basis", torch.cat([torch.ones(1), torch.cumprod(lv[:-1], dim=0)]),
            persistent=False,
        )

    # -- quantisation --------------------------------------------------------

    def _project(self, z_e_latent: Tensor) -> Tensor:
        """Encoder latent -> normalised per-channel activations, ready to bound."""
        z = self.proj_in(z_e_latent)
        if self.training and z.shape[0] < 2:
            # BatchNorm1d cannot compute batch statistics from a single sample
            # (a trailing partial batch can hit this); fall back to the running
            # statistics for that step rather than crashing the epoch.
            self.input_norm.eval()
            z = self.input_norm(z)
            self.input_norm.train()
            return z
        return self.input_norm(z)

    def _bound(self, z: Tensor) -> Tensor:
        """Squash *z* so that rounding lands in this channel's level set."""
        half_l = (self._lv - 1) * (1 - self.eps) / 2
        # Even level counts need a half-step offset so the grid stays symmetric.
        offset = torch.where(self._lv % 2 == 0,
                             torch.full_like(self._lv, 0.5),
                             torch.zeros_like(self._lv))
        shift = torch.tan(offset / half_l)
        return torch.tanh(z + shift) * half_l - offset

    def _quantize(self, z: Tensor) -> Tensor:
        """Round to the grid with a straight-through estimator, renormalised."""
        bounded = self._bound(z)
        rounded = bounded + (torch.round(bounded) - bounded).detach()
        return rounded / self._half_width

    def _to_indices(self, z_q: Tensor) -> Tensor:
        """``(B, C)`` grid points -> ``(B, 1)`` mixed-radix code index."""
        levels = (z_q * self._half_width + self._half_width).round()
        levels = levels.clamp(torch.zeros_like(self._lv), self._lv - 1)
        return (levels * self._basis).sum(dim=-1, keepdim=True).long()

    # -- interface -----------------------------------------------------------

    def forward(self, z_e_latent: Tensor) -> Tuple[Tensor, BottleneckOutput]:
        z_q = self._quantize(self._project(z_e_latent))
        z = self.proj_out(z_q)

        with torch.no_grad():
            indices = self._to_indices(z_q)
            counts = torch.bincount(indices.flatten())
            probs = counts[counts > 0].float() / indices.numel()
            perplexity = torch.exp(-(probs * probs.log()).sum())
            # Fraction of each channel's levels that this batch actually visits;
            # a channel stuck on one level is FSQ's analogue of a dead code.
            grid = (z_q * self._half_width + self._half_width).round()
            channel_usage = sum(
                grid[:, c].unique().numel() / self.levels[c]
                for c in range(self.n_channels)
            ) / self.n_channels

        return z, BottleneckOutput(
            # FSQ needs no auxiliary loss at all — rounding is the whole quantiser.
            loss=z.new_zeros(()),
            metrics={
                "fsq_perplexity": perplexity.item(),
                "fsq_channel_usage": float(channel_usage),
            },
            codes=indices,
        )

    def encode(self, z_e_latent: Tensor) -> Tensor:
        return self.proj_out(self._quantize(self._project(z_e_latent)))

    def codes(self, z_e_latent: Tensor) -> Tensor:
        return self._to_indices(self._quantize(self._project(z_e_latent)))


def build_bottleneck(
    framework: str,
    latent_dim: int,
    vq_codebook_size: int = 20,
    vq_dim: int = 2,
    vq_num_codebooks: int = 1,
    vq_beta: float = 0.25,
    vq_ema: bool = True,
    vq_ema_decay: float = 0.99,
    vq_restart_dead_codes: bool = True,
    fsq_levels: Sequence[int] = (8, 6, 5),
    fsq_input_norm: bool = True,
) -> nn.Module:
    """Instantiate the bottleneck matching *framework* (see :data:`FRAMEWORKS`)."""
    if framework == "autoencoder":
        return IdentityBottleneck()
    if framework == "vae":
        return GaussianBottleneck(latent_dim=latent_dim)
    if framework == "fsq":
        return FiniteScalarQuantizer(latent_dim=latent_dim, levels=fsq_levels,
                                     input_norm=fsq_input_norm)
    if framework == "vq_vae":
        return VectorQuantizer(
            latent_dim=latent_dim,
            codebook_size=vq_codebook_size,
            vq_dim=vq_dim,
            n_codebooks=vq_num_codebooks,
            beta=vq_beta,
            ema=vq_ema,
            ema_decay=vq_ema_decay,
            restart_dead_codes=vq_restart_dead_codes,
        )
    raise ValueError(f"Unknown framework '{framework}'. Choose from: {FRAMEWORKS}.")
