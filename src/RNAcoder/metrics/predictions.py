"""Typed container for model predictions passed to metrics.

Using a dataclass instead of positional tensors makes metric ``update``
signatures stable: adding a new prediction head never breaks existing metrics.
Fields that are unavailable (e.g. when ``predict_residue_types=False``) are
``None`` — metrics should guard with ``if self.predictions.coords_pred is not None``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from torch import Tensor


@dataclass
class Predictions:
    """All tensors produced by one forward pass, moved to CPU and detached.

    :param coords_pred:                  ``(B, n_residues, 37, 3)``   float32
    :param atom_types_pred:              ``(B, n_residues, 37, 41)``  float32  logits
    :param broad_residue_types_pred:     ``(B, n_residues, 5)``       float32  logits
    :param modified_residue_types_pred:  ``(B, n_residues, 19)``      float32  logits
        ``None`` when ``predict_residue_types=False``.
    """

    coords_pred:                 Tensor
    atom_types_pred:             Tensor
    broad_residue_types_pred:    Optional[Tensor] = None
    modified_residue_types_pred: Optional[Tensor] = None

    def cpu(self) -> "Predictions":
        """Return a new Predictions with all tensors moved to CPU and detached."""
        return Predictions(
            coords_pred=self.coords_pred.detach().cpu(),
            atom_types_pred=self.atom_types_pred.detach().cpu(),
            broad_residue_types_pred=(
                self.broad_residue_types_pred.detach().cpu()
                if self.broad_residue_types_pred is not None else None
            ),
            modified_residue_types_pred=(
                self.modified_residue_types_pred.detach().cpu()
                if self.modified_residue_types_pred is not None else None
            ),
        )
