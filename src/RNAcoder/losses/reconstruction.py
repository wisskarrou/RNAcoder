from __future__ import annotations

import torch
from torch import Tensor
import torch.nn.functional as F


def kabsch_rmsd_loss(
    coords_pred: Tensor,  # (B, n_residues, 37, 3)
    coords_true: Tensor,  # (B, n_residues, 37, 3)
    atom_mask: Tensor,    # (B, n_residues, 37)   bool
) -> Tensor:
    """Rotation-invariant Kabsch-RMSD loss, averaged over the batch.

    For each sample the predicted point cloud is optimally rotated onto the
    ground-truth cloud (after centring both) using the Kabsch algorithm
    Only atoms present in atom_mask contribute to the alignment and RMSD.

    Returns the mean per-sample RMSD (scalar).
    """
    B = coords_pred.size(0)
    loss_per_sample: list[Tensor] = []

    for b in range(B):
        mask_b = atom_mask[b].reshape(-1)                       # (n_residues*37,)
        p = coords_pred[b].reshape(-1, 3)[mask_b]              # (N, 3)
        q = coords_true[b].reshape(-1, 3)[mask_b]              # (N, 3)

        N = p.size(0)
        if N == 0:
            loss_per_sample.append(coords_pred.new_zeros(()))
            continue

        # Centre both clouds
        p_c = p - p.mean(dim=0)
        q_c = q - q.mean(dim=0)

        # Cross-covariance and SVD
        C = p_c.t() @ q_c          # (3, 3)
        det = torch.det(C)
        V, _S, W = torch.svd(C)    # C = V @ diag(S) @ W.T

        # Reflection-corrected rotation  R = W @ D @ V.T
        eye3 = torch.eye(3, dtype=p.dtype, device=p.device)
        D_flip = eye3.clone(); D_flip[2, 2] = -1.0

        R1 = W @ eye3   @ V.t()    # no reflection
        R2 = W @ D_flip @ V.t()    # flip last axis

        p1 = p_c @ R1
        p2 = p_c @ R2

        if det > 1e-5:
            p_rot = p1
        elif det < -1e-5:
            p_rot = p2
        else:
            # Degenerate case: gradient detached to avoid NaN
            nd1 = torch.norm(p1 - q_c)
            nd2 = torch.norm(p2 - q_c)
            p_rot = p1.detach() if nd1 < nd2 else p2.detach()

        # RMSD = sqrt( sum_atoms( ||p_rot_i - q_c_i||^2 ) / N_atoms )
        rmsd_val = torch.sqrt(((p_rot - q_c) ** 2).sum() / N)
        loss_per_sample.append(rmsd_val)

    return torch.stack(loss_per_sample).mean()


def focal_cross_entropy(
    logits: Tensor,   # (B, C, ...) — standard PyTorch CE layout
    targets: Tensor,  # (B, ...)    — long
    gamma: float = 2.0,
    ignore_index: int = -100,
) -> Tensor:
    """Multi-class focal cross-entropy: -(1 - p_t)^γ * log(p_t).

    At γ=0 this recovers standard cross-entropy.

    References:
        Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017.
        Mukhoti et al., "Calibrating Deep Neural Networks using Focal Loss",
        NeurIPS 2020.

    :param logits: Unnormalised class scores, shape (B, C, *).
    :param targets: Long class indices, shape (B, *).
    :param gamma: Focusing exponent γ.
    :param ignore_index: Target value to skip (masked out of the mean), matching
        the semantics of :func:`torch.nn.functional.cross_entropy`. Used by the
        unified encoder to drop unsupervised output blocks.
    :returns: Scalar loss (mean over the non-ignored elements).
    """
    if gamma == 0.0:
        return F.cross_entropy(logits, targets, ignore_index=ignore_index)

    # Positions to keep in the average
    valid = targets != ignore_index
    # Gather needs valid indices; ignored positions use class 0 as a placeholder
    # and are zeroed out below, so their (bogus) contribution never counts.
    safe_targets = targets.clamp(min=0)
    # log p per class: (B, C, *)
    log_p = F.log_softmax(logits, dim=1)
    # p_t = probability of the correct class
    log_pt = log_p.gather(1, safe_targets.unsqueeze(1)).squeeze(1)   # (B, *)
    pt     = log_pt.exp()

    with torch.no_grad():
        weight = (1.0 - pt).pow(gamma)

    loss = -weight * log_pt
    loss = loss * valid  # drop ignored positions (grad flows only through valid)
    return loss.sum() / valid.sum().clamp(min=1)

# ---------------------------------------------------------------------------
# Residue-type loss
# ---------------------------------------------------------------------------

def residue_type_loss(
    broad_pred: Tensor,     # (B, R, 5)  logits for {A, C, G, U, modified}
    modified_pred: Tensor,  # (B, R, 19) logits over modified-residue sub-classes
    true: Tensor,           # (B, R)     int64 class indices in [0, 22]
    focal: bool = False,
    focal_gamma: float = 2.0,
    ignore_index: int = -100,
) -> Tensor:
    """Hierarchical residue-type NLL over 23 classes.

    P(A/C/G/U)    = softmax(broad)[0:4]
    P(mod_type_j) = softmax(broad)[4] × softmax(modified)[j]

    :param ignore_index: Target value to skip (masked out of the mean). Used by
        the unified encoder to drop unsupervised output blocks.
    """
    broad_probs    = torch.softmax(broad_pred, dim=-1)       # (B, R, 5)
    cond_mod_probs = torch.softmax(modified_pred, dim=-1)    # (B, R, 19)
    residue_probs  = torch.cat([
        broad_probs[:, :, :4],
        broad_probs[:, :, 4:5] * cond_mod_probs,
    ], dim=2)                                                 # (B, R, 23)
    log_residue_probs = torch.log(residue_probs.clamp(min=1e-8)).permute(0, 2, 1)  # (B, 23, R)

    true = true.long()
    if focal:
        valid = true != ignore_index                                       # (B, R)
        safe_true = true.clamp(min=0)
        log_pt = log_residue_probs.gather(1, safe_true.unsqueeze(1)).squeeze(1)  # (B, R)
        pt = log_pt.exp()
        with torch.no_grad():
            weight = (1.0 - pt).pow(focal_gamma)
        loss = -(weight * log_pt) * valid
        return loss.sum() / valid.sum().clamp(min=1)
    else:
        return F.nll_loss(log_residue_probs, true, ignore_index=ignore_index)


# ---------------------------------------------------------------------------
# Combined loss
# ---------------------------------------------------------------------------

def reconstruction_loss_RNATOM37(
    coords_pred: Tensor,    # (B, n_residues, 37, 3)
    coords_true: Tensor,    # (B, n_residues, 37, 3)
    atom_types_pred:  Tensor,    # (B, n_residues, 37, n_types)
    atom_types_true:  Tensor,    # (B, n_residues, 37)  int64 class indices
    broad_residue_types_pred, # (B, n_residues, 5)
    modified_residue_types_pred, # (B, n_residues, 19)
    residue_types_true, # (B, n_residues)    int64 class indices in [0, 22]
    atom_mask:    Tensor,    # (B, n_residues, 37)   bool — ground-truth present slots
    w_coords:       float = 1.0,
    w_atom_type:       float = 0.1,
    w_residue_type:     float = 0.1,
    focal:           bool  = False,
    focal_gamma:     float = 2.0,
    random_atom_mask: bool = False,
    use_kabsch:      bool  = False,
    block_mask:     Tensor | None = None,  # (B, n_residues) bool — supervised output blocks
) -> tuple[Tensor, Tensor, Tensor]:
    """
    total = w_coords * L_coords + w_atom_type * L_atom_type + w_residue_type * L_residue_type

    L_coords : Mean squared error on the coordinates.
    L_atom_type  : Cross-entropy predicting which atom types are present at each position.
    L_residue_type: Cross-entropy predicting the type of nucleotide.

    :param block_mask: Optional ``(B, n_residues)`` boolean mask marking which
        output blocks (residues) are supervised for each sample. Used by the
        unified encoder, whose decoder always emits 3 blocks (self / base-pair
        partner / backbone partner) but where each sample only supervises a
        subset. Unsupervised blocks are excluded from every head: coords via the
        atom mask, atom-type and residue-type via ``ignore_index``. When ``None``
        (single-mode training) every block is supervised, recovering the
        original behaviour exactly.

    Returns (total, fape_loss, mask_loss).
    """
    if random_atom_mask:
        p = atom_mask.float().mean()
        atom_mask = torch.bernoulli(torch.full_like(atom_mask.float(), p)).bool()

    atom_types_true    = atom_types_true.long()
    residue_types_true = residue_types_true.long()

    if block_mask is not None:
        # Restrict every head to the supervised blocks of each sample.
        atom_block_mask = block_mask.unsqueeze(-1).expand_as(atom_mask)          # (B, n_res, 37)
        atom_mask          = atom_mask & atom_block_mask
        atom_types_true    = atom_types_true.masked_fill(~atom_block_mask, -100)
        residue_types_true = residue_types_true.masked_fill(~block_mask, -100)

    coord_mask = atom_mask.unsqueeze(-1).expand_as(coords_pred)   # (B, n_res, 37, 3)

    if use_kabsch:
        L_coords = kabsch_rmsd_loss(coords_pred, coords_true, atom_mask)
    else:
        L_coords = (
            ((coords_pred - coords_true) ** 2 * coord_mask).sum()
            / coord_mask.sum().clamp(min=1)
        )

    at_logits = atom_types_pred.permute(0, 3, 1, 2) # (B, 41, n_residues, 37)

    if focal:
        L_atom_type = focal_cross_entropy(at_logits, atom_types_true, gamma=focal_gamma)
    else:
        L_atom_type = F.cross_entropy(at_logits, atom_types_true)

    if broad_residue_types_pred is not None and modified_residue_types_pred is not None:
        L_residue_type = residue_type_loss(
            broad_residue_types_pred,
            modified_residue_types_pred,
            residue_types_true,
            focal=focal,
            focal_gamma=focal_gamma,
        )
    else:
        L_residue_type = coords_pred.new_zeros(())

    total = w_coords * L_coords + w_atom_type * L_atom_type + w_residue_type * L_residue_type
    
    return total, L_coords, L_atom_type, L_residue_type