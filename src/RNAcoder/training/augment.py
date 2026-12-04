"""Optional denoising input augmentation (``train.py --denoise``).

Corrupts a fraction of the atoms the **encoder sees** while the reconstruction
targets stay clean, so the model is trained to denoise rather than to copy. Two
independent corruptions, following the regularisation recipe of the all-atom
latent-diffusion literature:

* a fraction ``frac`` of atoms have their type replaced by index ``0``;
* an independently drawn fraction ``frac`` of atoms have their coordinates
  perturbed by isotropic Gaussian noise of standard deviation ``sigma``.

Index ``0`` is the absent/unknown slot in every atom vocabulary RNAcoder feeds an
encoder — ``ATOM_VOCAB`` is 1-indexed, the dense embedding uses
``padding_idx=0``, no element has atomic number 0, and broad class 0 is the
"unknown atom" class — so masking to 0 reads as "type withheld" everywhere.

The augmentation is framework-independent: it applies identically under
``--framework autoencoder``, ``vae`` and ``vq_vae``, so switching it on does not
advantage one of them over the others in a benchmark. It is training-only —
the trainer applies it only while ``model.training`` is set.

Nothing here mutates its input. Corrupted fields are written into freshly cloned
tensors, because the dense tensors and graph nodes may be views onto the
in-RAM ``.pt`` cache shared with other batches.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import Tensor

# Vocabulary slot standing for "type withheld"; see module docstring.
MASK_ATOM_TYPE = 0


def _selection_mask(shape, frac: float, device, present: Optional[Tensor] = None) -> Tensor:
    """Bernoulli(*frac*) mask over *shape*, restricted to *present* entries."""
    sel = torch.rand(shape, device=device) < frac
    return sel & present if present is not None else sel


def denoise_dense(
    coords: Tensor,           # (B, n_residues, 37, 3)
    atom_types: Tensor,       # (B, n_residues, 37)  long
    atom_mask: Tensor,        # (B, n_residues, 37)  bool
    frac: float = 0.1,
    sigma: float = 1.0,
    mask_types: bool = True,
) -> Tuple[Tensor, Tensor]:
    """Corrupt the dense (transformer) encoder input.

    Only atoms marked present by *atom_mask* are eligible — perturbing empty
    RNATOM37 slots would be meaningless and could leak through the padding
    embedding.

    :param frac: Fraction of present atoms corrupted, drawn independently for
        the coordinate and the type corruption.
    :param sigma: Standard deviation of the coordinate noise, in Angstrom.
    :param mask_types: Set False to perturb coordinates only.
    :returns: ``(coords_noisy, atom_types_noisy)`` — new tensors; the inputs are
        left untouched so they can still serve as reconstruction targets.
    """
    coords_out = coords.clone()
    if frac > 0.0 and sigma > 0.0:
        sel = _selection_mask(atom_mask.shape, frac, coords.device, atom_mask)
        if sel.any():
            coords_out[sel] += sigma * torch.randn_like(coords_out[sel])

    types_out = atom_types.clone()
    if frac > 0.0 and mask_types:
        sel = _selection_mask(atom_mask.shape, frac, atom_types.device, atom_mask)
        types_out[sel] = MASK_ATOM_TYPE

    return coords_out, types_out


def denoise_graph(
    graph,
    frac: float = 0.1,
    sigma: float = 1.0,
    mask_types: bool = True,
):
    """Corrupt the graph (PaiNN / EGNN / EquiformerV3) encoder input in place.

    Rebinds ``pos`` and — when *mask_types* — the atom-type fields (``x`` for
    PaiNN/EGNN, ``atomic_number`` for EquiformerV3) to freshly corrupted tensors
    on the batch object, which ``_pyg_collate`` rebuilds every iteration.

    ``edge_index`` is left as built from the clean coordinates: the encoder sees
    perturbed geometry over the true neighbourhood rather than a neighbourhood
    that the noise itself rewired.

    :returns: The same batch object, with corrupted fields.
    """
    if frac <= 0.0:
        return graph

    n = graph.pos.size(0)
    device = graph.pos.device

    if sigma > 0.0:
        sel = _selection_mask((n,), frac, device)
        pos = graph.pos.clone()
        if sel.any():
            pos[sel] += sigma * torch.randn_like(pos[sel])
        graph.pos = pos

    if mask_types:
        sel = _selection_mask((n,), frac, device)
        for field in ("x", "atomic_number"):
            value = getattr(graph, field, None)
            if value is None:
                continue
            masked = value.clone()
            # x may be (N,) or (N, 1) depending on how the bundle was written.
            masked[sel] = MASK_ATOM_TYPE
            setattr(graph, field, masked)

    return graph
