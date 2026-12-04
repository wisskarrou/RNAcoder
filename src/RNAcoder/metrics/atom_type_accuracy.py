"""Balanced accuracy (macro-averaged per-class recall) for atom-type prediction.

Only atom positions where atom_mask == 1 are counted.  Classes not present in
the evaluation set are excluded from the average (same convention as
ResidueTypeAccuracyMetric).

Epoch mode  — exact over the full val/test set.
Online mode — running (correct, total) per class; same formula.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

import torch
from torch import Tensor

from RNAcoder.metrics.base_metric import Metric
from RNAcoder.metrics.predictions import Predictions


def _balanced_accuracy(preds: Tensor, true: Tensor) -> float:
    """Macro-averaged per-class recall over classes present in *true*."""
    classes = true.unique()
    per_class_recalls = []
    for c in classes:
        mask = true == c
        if mask.sum() > 0:
            per_class_recalls.append((preds[mask] == c).float().mean().item())
    return sum(per_class_recalls) / len(per_class_recalls) if per_class_recalls else float("nan")


class AtomTypeAccuracyMetric(Metric):
    """Balanced accuracy of atom-type prediction (macro-averaged recall).

    Evaluates only on atom positions present in the ground truth
    (``atom_mask == 1``).
    """

    def __init__(self, broad=False):
        self._preds: List[Tensor] = []
        self._true:  List[Tensor] = []
        self._running: dict[int, list[int]] = defaultdict(lambda: [0, 0])
        self.broad = broad
    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _extract(self, batch: dict, predictions: Predictions):
        """Return (preds_flat, true_flat) over masked atom positions."""
        atom_mask = batch["atom_mask"].cpu().bool()          # (B, n_res, 37)
        at_pred   = predictions.atom_types_pred.argmax(dim=-1).cpu()  # (B, n_res, 37)
        at_true   = batch[f"{'broad_' if self.broad else ''}atom_types"].cpu()                # (B, n_res, 37)
        return at_pred[atom_mask], at_true[atom_mask]

    # ------------------------------------------------------------------
    # Epoch mode
    # ------------------------------------------------------------------

    def update(self, batch: dict, predictions: Predictions) -> None:
        preds, true = self._extract(batch, predictions)
        self._preds.append(preds)
        self._true.append(true)

    def compute(self) -> Dict[str, float]:
        if not self._preds:
            return {"atom_type_accuracy/balanced": float("nan")}
        preds = torch.cat(self._preds)
        true  = torch.cat(self._true)
        return {"atom_type_accuracy/balanced": _balanced_accuracy(preds, true)}

    def reset(self) -> None:
        self._preds.clear()
        self._true.clear()

    # ------------------------------------------------------------------
    # Online mode
    # ------------------------------------------------------------------

    def update_online(self, batch: dict, predictions: Predictions) -> None:
        preds, true = self._extract(batch, predictions)
        classes = true.unique()
        for c in classes:
            mask = true == c
            n = mask.sum().item()
            if n > 0:
                self._running[c.item()][0] += (preds[mask] == c).sum().item()
                self._running[c.item()][1] += n

    def compute_online(self) -> Dict[str, float]:
        per_class_recalls = [
            correct / total
            for correct, total in self._running.values()
            if total > 0
        ]
        ba = sum(per_class_recalls) / len(per_class_recalls) if per_class_recalls else float("nan")
        return {"atom_type_accuracy/balanced": ba}

    def reset_online(self) -> None:
        self._running.clear()
