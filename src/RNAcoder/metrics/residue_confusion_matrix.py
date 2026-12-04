"""Confusion matrix for residue-type prediction (all 23 classes).

Uses the combined 23-class logits (same construction as ResidueTypeAccuracyMetric)
to show which residues — both standard and modified — get confused with each other.

The metric is epoch-mode only (val / test sets); online mode is a no-op.

``compute()`` returns:
- ``"residue_confusion_matrix"``: a ``wandb.plot.confusion_matrix`` object if W&B
  is available, otherwise ``None``.  The value is intentionally non-scalar so the
  trainer passes it to ``wandb.log`` but skips it when writing ``split_metrics.json``.
"""

from __future__ import annotations

import os
from typing import Dict, List, Any

import torch
from torch import Tensor

from RNAcoder.constants.atom_types import RNATOM37_ORDER
from RNAcoder.metrics.base_metric import Metric
from RNAcoder.metrics.predictions import Predictions

_CLASS_NAMES: List[str] = list(RNATOM37_ORDER.keys())  # length 23
_NUM_CLASSES = len(_CLASS_NAMES)


def _build_res_pred(broad: Tensor, modified: Tensor) -> Tensor:
    """Chain the two heads into a single (B, n_residues) class-index prediction.

    Step 1: argmax(broad) decides A/C/G/U vs "modified".
    Step 2: only if step 1 points to "modified" does argmax(modified) break
    the tie between the 19 modified sub-types.
    """
    broad_argmax = broad.argmax(dim=-1)      # (B, n) in [0,4]
    mod_argmax = modified.argmax(dim=-1)     # (B, n) in [0,18]
    return torch.where(broad_argmax == 4, mod_argmax + 4, broad_argmax)


class ResidueConfusionMatrixMetric(Metric):
    """Full 23-class confusion matrix for residue-type prediction.

    Logged to W&B as an interactive plot.  Epoch mode only.
    """

    def __init__(self):
        self._preds: List[Tensor] = []
        self._true:  List[Tensor] = []

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _extract(self, batch: dict, predictions: Predictions):
        if predictions.broad_residue_types_pred is None:
            return None, None

        preds = _build_res_pred(
            predictions.broad_residue_types_pred,
            predictions.modified_residue_types_pred,
        ).flatten().cpu()  # (B*n_res,)

        true = batch["residue_types"].cpu()
        if true.dim() == 1:
            true = true.unsqueeze(1)
        true = true.flatten().long()

        return preds, true

    # ------------------------------------------------------------------
    # Epoch mode
    # ------------------------------------------------------------------

    def update(self, batch: dict, predictions: Predictions) -> None:
        preds, true = self._extract(batch, predictions)
        if preds is None:
            return
        self._preds.append(preds)
        self._true.append(true)

    def compute(self) -> Dict[str, Any]:
        if not self._preds:
            return {"residue_confusion_matrix": None}

        preds = torch.cat(self._preds).tolist()
        true  = torch.cat(self._true).tolist()

        try:
            import wandb
            if os.environ.get("WANDB_MODE") == "offline":
                plot = None
            else:
                plot = wandb.plot.confusion_matrix(
                    probs=None,
                    y_true=true,
                    preds=preds,
                    class_names=_CLASS_NAMES,
                )
        except Exception:
            plot = None

        return {"residue_confusion_matrix": plot}

    def reset(self) -> None:
        self._preds.clear()
        self._true.clear()

    # ------------------------------------------------------------------
    # Online mode — no-op (confusion matrices are only useful over full sets)
    # ------------------------------------------------------------------

    def update_online(self, batch: dict, predictions: Predictions) -> None:
        pass

    def compute_online(self) -> Dict[str, Any]:
        return {}

    def reset_online(self) -> None:
        pass
