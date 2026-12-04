"""RMSD metric with epoch (val) and online (train) modes.

Epoch mode  — exact RMSD per partition over the full val set.
Online mode — running sum-of-squared-errors + atom count per partition,
              RMSD = sqrt(sum_sq / n_atoms) over log_every batches.
              No tensor lists; O(n_partitions) memory.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List

import torch
from torch import Tensor
from collections import defaultdict

from RNAcoder.metrics.indexed_metric import IndexedMetric
from RNAcoder.metrics.predictions import Predictions


def _masked_rmsd(
    coords_pred: Tensor, coords_true: Tensor, atom_mask: Tensor
) -> float:
    if coords_pred.size(0) == 0:
        return float("nan")
    mask_exp  = atom_mask.unsqueeze(-1).expand_as(coords_pred)
    sq_err    = ((coords_pred - coords_true) ** 2 * mask_exp).sum()
    n_present = mask_exp.sum().clamp(min=1)
    return math.sqrt((sq_err / n_present).item())


class RMSDMetric(IndexedMetric):
    """RMSD broken down by modification status and LW/context class."""

    def __init__(self, sampling_index_path: str | Path, mode: str):
        super().__init__(sampling_index_path, mode)
        # Epoch mode storage
        self._coords_pred: List[Tensor] = []
        self._coords_true: List[Tensor] = []
        self._atom_mask:   List[Tensor] = []
        # Online mode running stats: {partition_key: [sum_sq_err, n_atoms]}
        self._running: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])

    # ---- Epoch mode -----------------------------------------------------

    def _accumulate(self, batch: dict, predictions: Predictions) -> None:
        self._coords_pred.append(predictions.coords_pred)
        self._coords_true.append(batch["coords"].cpu())
        self._atom_mask.append(batch["atom_mask"].cpu())

    def _compute_from_partitions(
        self, partitions: dict[str, list[int]]
    ) -> Dict[str, float]:
        pred = torch.cat(self._coords_pred, dim=0)
        true = torch.cat(self._coords_true, dim=0)
        mask = torch.cat(self._atom_mask,   dim=0)

        prefix      = "rmsd/lw" if self.mode == "base_pairs" else "rmsd/context"
        metrics     = {}
        class_rmsds = {}

        for pname, idxs in partitions.items():
            sl = idxs if idxs else []
            r  = _masked_rmsd(pred[sl], true[sl], mask[sl]) if sl else float("nan")
            if pname == "all":
                metrics["rmsd/global"] = r
            elif pname in ("modified", "non_modified"):
                metrics[f"rmsd/{pname}"] = r
            else:
                cls = pname.split("/", 1)[1]
                metrics[f"{prefix}/{cls}"] = r
                class_rmsds[cls] = r

        valid = [v for v in class_rmsds.values() if not math.isnan(v)]
        metrics["rmsd/balanced"] = sum(valid) / len(valid) if valid else float("nan")
        return metrics

    def _reset_storage(self) -> None:
        self._coords_pred.clear()
        self._coords_true.clear()
        self._atom_mask.clear()

    # ---- Online mode ----------------------------------------------------

    def _accumulate_online(
        self,
        batch: dict,
        predictions: Predictions,
        labels: dict[str, list],
    ) -> None:
        coords_pred = predictions.coords_pred          # (B, n_res, 37, 3)
        coords_true = batch["coords"].cpu()
        atom_mask   = batch["atom_mask"].cpu()         # (B, n_res, 37)
        mask_exp    = atom_mask.unsqueeze(-1)           # (B, n_res, 37, 1)
        sq_err_per  = ((coords_pred - coords_true) ** 2 * mask_exp).sum(dim=(1, 2, 3))  # (B,)
        n_atoms_per = mask_exp.sum(dim=(1, 2, 3))      # (B,)

        B = coords_pred.size(0)
        # All-samples partition
        self._running["all"][0] += sq_err_per.sum().item()
        self._running["all"][1] += n_atoms_per.sum().item()

        for i in range(B):
            sq  = sq_err_per[i].item()
            n   = n_atoms_per[i].item()
            mod_key = labels["modified"][i]             # "modified" or "non_modified"
            cls_key = f"class/{labels['class'][i]}"
            self._running[mod_key][0] += sq;  self._running[mod_key][1] += n
            self._running[cls_key][0] += sq;  self._running[cls_key][1] += n

    def _compute_from_running(self) -> Dict[str, float]:
        prefix      = "rmsd/lw" if self.mode == "base_pairs" else "rmsd/context"
        metrics     = {}
        class_rmsds = {}

        for key, (sq, n) in self._running.items():
            r = math.sqrt(sq / n) if n > 0 else float("nan")
            if key == "all":
                metrics["rmsd/global"] = r
            elif key in ("modified", "non_modified"):
                metrics[f"rmsd/{key}"] = r
            else:
                cls = key.split("/", 1)[1]
                metrics[f"{prefix}/{cls}"] = r
                class_rmsds[cls] = r

        valid = [v for v in class_rmsds.values() if not math.isnan(v)]
        metrics["rmsd/balanced"] = sum(valid) / len(valid) if valid else float("nan")
        return metrics

    def _reset_running(self) -> None:
        self._running.clear()