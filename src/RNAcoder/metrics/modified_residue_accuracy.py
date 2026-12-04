"""Balanced accuracy (macro-averaged per-class recall) for modified residue-type prediction.

The modified head predicts 19 classes (the specific type of modified nucleotide,
e.g. A2M, OMC, PSU, …).  This metric is computed **only for nucleotides that are
truly modified** (ground-truth label ≥ 4 in the 23-class RNATOM37 scheme); there
is no ground-truth signal for standard A/C/G/U residues even if the modified head
makes a prediction for them.

Ground-truth class index within the 19-class space = ``residue_type_true - 4``.
Predicted class index = ``argmax(modified_residue_types_pred, dim=-1)``.

Epoch mode  — exact over the full val set.
Online mode — running (correct, total) per class; same formula.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

import torch
from torch import Tensor

from RNAcoder.metrics.base_metric import Metric
from RNAcoder.metrics.predictions import Predictions

_NUM_MODIFIED_CLASSES = 19
_MODIFIED_OFFSET = 4  # first modified label in the 23-class scheme


def _balanced_accuracy(preds: Tensor, true: Tensor) -> float:
    """Macro-averaged per-class recall over classes present in *true*."""
    per_class_recalls = []
    for c in range(_NUM_MODIFIED_CLASSES):
        mask = true == c
        if mask.sum() > 0:
            per_class_recalls.append((preds[mask] == c).float().mean().item())
    return sum(per_class_recalls) / len(per_class_recalls) if per_class_recalls else float("nan")


class ModifiedResidueTypeAccuracyMetric(Metric):
    """Balanced accuracy of the modified residue-type head (19 specific types).

    Only nucleotides whose ground-truth label is ≥ 4 contribute.
    """

    def __init__(self):
        self._preds: List[Tensor] = []
        self._true:  List[Tensor] = []
        self._running: dict[int, list[int]] = defaultdict(lambda: [0, 0])

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _extract(self, batch: dict, predictions: Predictions):
        """Return (preds, modified_true) for modified residues only, or (None, None)."""
        if predictions.modified_residue_types_pred is None:
            return None, None

        true = batch["residue_types"].cpu()
        if true.dim() == 1:
            true = true.unsqueeze(1)
        true = true.flatten().long()  # (B*n_res,)

        modified_mask = true >= _MODIFIED_OFFSET
        if modified_mask.sum() == 0:
            return None, None

        # Ground truth shifted to 0-indexed 19-class space
        true_modified = (true[modified_mask] - _MODIFIED_OFFSET)  # (N_mod,)

        preds = predictions.modified_residue_types_pred.argmax(dim=-1).flatten().cpu()  # (B*n_res,)
        preds_modified = preds[modified_mask]

        return preds_modified, true_modified

    # ------------------------------------------------------------------
    # Epoch mode
    # ------------------------------------------------------------------

    def update(self, batch: dict, predictions: Predictions) -> None:
        preds, true = self._extract(batch, predictions)
        if preds is None:
            return
        self._preds.append(preds)
        self._true.append(true)

    def compute(self) -> Dict[str, float]:
        if not self._preds:
            return {"modified_residue_type_accuracy/balanced": float("nan")}
        preds = torch.cat(self._preds)
        true  = torch.cat(self._true)
        return {"modified_residue_type_accuracy/balanced": _balanced_accuracy(preds, true)}

    def reset(self) -> None:
        self._preds.clear()
        self._true.clear()

    # ------------------------------------------------------------------
    # Online mode
    # ------------------------------------------------------------------

    def update_online(self, batch: dict, predictions: Predictions) -> None:
        preds, true = self._extract(batch, predictions)
        if preds is None:
            return
        for c in range(_NUM_MODIFIED_CLASSES):
            mask = true == c
            n = mask.sum().item()
            if n > 0:
                self._running[c][0] += (preds[mask] == c).sum().item()
                self._running[c][1] += n

    def compute_online(self) -> Dict[str, float]:
        per_class_recalls = [
            correct / total
            for correct, total in self._running.values()
            if total > 0
        ]
        ba = sum(per_class_recalls) / len(per_class_recalls) if per_class_recalls else float("nan")
        return {"modified_residue_type_accuracy/balanced": ba}

    def reset_online(self) -> None:
        self._running.clear()
