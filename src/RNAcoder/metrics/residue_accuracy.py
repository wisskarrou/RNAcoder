"""Balanced accuracy (macro-averaged per-class recall) for residue-type prediction.

Epoch mode  — exact over the full val set.
Online mode — running (correct, total) per class; same formula.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

import torch
from torch import Tensor

from RNAcoder.constants.atom_types import RNATOM37
from RNAcoder.metrics.base_metric import Metric
from RNAcoder.metrics.predictions import Predictions

_NUM_CLASSES = len(RNATOM37)  # 23


def _build_res_pred(broad: Tensor, modified: Tensor) -> Tensor:
    """Chain the two heads into a single (B, n_residues) class-index prediction.

    Step 1: argmax(broad) decides A/C/G/U vs "modified".
    Step 2: only if step 1 points to "modified" does argmax(modified) break
    the tie between the 19 modified sub-types. This matches how
    broad_residue_type_accuracy and modified_residue_type_accuracy are each
    computed independently, so the combined accuracy is consistent with both.
    """
    broad_argmax = broad.argmax(dim=-1)      # (B, n) in [0,4]
    mod_argmax = modified.argmax(dim=-1)     # (B, n) in [0,18]
    return torch.where(broad_argmax == 4, mod_argmax + 4, broad_argmax)


def _balanced_accuracy(preds: Tensor, true: Tensor) -> float:
    """Macro-averaged per-class recall over present classes."""
    per_class_recalls = []
    for c in range(_NUM_CLASSES):
        mask = true == c
        if mask.sum() > 0:
            per_class_recalls.append((preds[mask] == c).float().mean().item())
    return sum(per_class_recalls) / len(per_class_recalls) if per_class_recalls else float("nan")


class ResidueTypeAccuracyMetric(Metric):
    """Balanced accuracy of residue-type prediction (macro-averaged recall)."""

    def __init__(self):
        self._preds: List[Tensor] = []
        self._true:  List[Tensor] = []
        # Online: {class_idx: [n_correct, n_total]}
        self._running: dict[int, list[int]] = defaultdict(lambda: [0, 0])

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _extract(self, batch: dict, predictions: Predictions):
        """Return (preds, true) flattened to 1-D, or (None, None) when head absent."""
        if predictions.broad_residue_types_pred is None or predictions.modified_residue_types_pred is None:
            return None, None
        r_pred = _build_res_pred(
            predictions.broad_residue_types_pred,
            predictions.modified_residue_types_pred,
        ).flatten()               # (B * n_residues,)

        r_true = batch["residue_types"].cpu()
        if r_true.dim() == 1:
            r_true = r_true.unsqueeze(1)
        r_true = r_true.flatten().long()

        return r_pred, r_true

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
            return {"residue_type_accuracy/balanced": float("nan")}
        preds = torch.cat(self._preds)
        true  = torch.cat(self._true)
        return {"residue_type_accuracy/balanced": _balanced_accuracy(preds, true)}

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
        for c in range(_NUM_CLASSES):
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
        return {"residue_type_accuracy/balanced": ba}

    def reset_online(self) -> None:
        self._running.clear()
