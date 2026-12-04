"""Balanced accuracy (macro-averaged per-class recall) for broad residue-type prediction.

The broad head predicts 5 classes: A, C, G, U, and modified (class 4).
Ground-truth labels from ``batch["residue_types"]`` (0–22) are collapsed to
this 5-class scheme: labels 0–3 stay as-is; labels ≥ 4 become class 4.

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

_NUM_BROAD_CLASSES = 5  # A, C, G, U, modified
_BROAD_CLASS_NAMES = ["A", "C", "G", "U", "modified"]


def _collapse_to_broad(true: Tensor) -> Tensor:
    """Collapse 23-class labels to 5-class: labels ≥ 4 → 4 (modified)."""
    return true.clamp(max=4)


def _balanced_accuracy(preds: Tensor, true: Tensor) -> float:
    """Macro-averaged per-class recall over classes present in *true*."""
    per_class_recalls = []
    for c in range(_NUM_BROAD_CLASSES):
        mask = true == c
        if mask.sum() > 0:
            per_class_recalls.append((preds[mask] == c).float().mean().item())
    return sum(per_class_recalls) / len(per_class_recalls) if per_class_recalls else float("nan")


class BroadResidueTypeAccuracyMetric(Metric):
    """Balanced accuracy of the broad residue-type head (A / C / G / U / modified)."""

    def __init__(self):
        self._preds: List[Tensor] = []
        self._true:  List[Tensor] = []
        self._running: dict[int, list[int]] = defaultdict(lambda: [0, 0])

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _extract(self, batch: dict, predictions: Predictions):
        """Return (preds, broad_true) flattened to 1-D, or (None, None) when head absent."""
        if predictions.broad_residue_types_pred is None:
            return None, None

        preds = predictions.broad_residue_types_pred.argmax(dim=-1).flatten().cpu()  # (B*n_res,)

        true = batch["residue_types"].cpu()
        if true.dim() == 1:
            true = true.unsqueeze(1)
        true = _collapse_to_broad(true.flatten().long())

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

    def compute(self) -> Dict[str, float]:
        if not self._preds:
            return {"broad_residue_type_accuracy/balanced": float("nan")}
        preds = torch.cat(self._preds)
        true  = torch.cat(self._true)
        return {"broad_residue_type_accuracy/balanced": _balanced_accuracy(preds, true)}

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
        for c in range(_NUM_BROAD_CLASSES):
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
        return {"broad_residue_type_accuracy/balanced": ba}

    def reset_online(self) -> None:
        self._running.clear()
