"""Per-class and per-modification loss breakdown metric.

Epoch mode  — exact per-partition CE/MSE over the full val set.
Online mode — running (sum_loss, count) per partition per head,
              mean loss = sum / count over log_every batches. O(n_partitions) memory.
"""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch import Tensor

from RNAcoder.losses.reconstruction import kabsch_rmsd_loss, residue_type_loss
from RNAcoder.metrics.indexed_metric import IndexedMetric
from RNAcoder.metrics.predictions import Predictions


def _masked_mse(pred: Tensor, true: Tensor, mask: Tensor) -> float:
    if pred.size(0) == 0:
        return float("nan")
    mask_exp = mask.unsqueeze(-1).expand_as(pred)
    return ((pred - true) ** 2 * mask_exp).sum().item() / mask_exp.sum().clamp(min=1).item()


def _kabsch_rmsd_metric(pred: Tensor, true: Tensor, mask: Tensor) -> float:
    if pred.size(0) == 0:
        return float("nan")
    with torch.no_grad():
        return kabsch_rmsd_loss(pred, true, mask).item()


def _cross_entropy(logits: Tensor, targets: Tensor) -> float:
    targets = targets.long()
    if logits.size(0) == 0:
        return float("nan")
    if logits.dim() == 4:        # (N, n_res, 37, C) → (N, C, n_res, 37)
        logits = logits.permute(0, 3, 1, 2)
    elif logits.dim() == 3:      # (N, n_res, C) → (N, C, n_res)
        logits = logits.permute(0, 2, 1)
    return nn.CrossEntropyLoss()(logits, targets).item()


class LossMetric(IndexedMetric):
    """Per-class breakdown of coord, atom-type, and residue-type losses."""

    def __init__(self, sampling_index_path: str | Path, mode: str, use_kabsch: bool = False):
        super().__init__(sampling_index_path, mode)
        self.use_kabsch = use_kabsch
        # Epoch mode
        self._coords_pred:    List[Tensor]          = []
        self._coords_true:    List[Tensor]          = []
        self._atom_mask:      List[Tensor]          = []
        self._at_pred:        List[Tensor]          = []
        self._at_true:        List[Tensor]          = []
        self._broad_pred:     List[Optional[Tensor]] = []
        self._modified_pred:  List[Optional[Tensor]] = []
        self._res_true:       List[Tensor]          = []
        # Online mode: {partition_key: {head: [sum_loss, count]}}
        self._running: dict[str, dict[str, list]] = defaultdict(
            lambda: {"coords": [0.0, 0], "atom_type": [0.0, 0], "residue_type": [0.0, 0]}
        )

    # ---- Epoch mode -----------------------------------------------------

    def _accumulate(self, batch: dict, predictions: Predictions) -> None:
        self._coords_pred.append(predictions.coords_pred)
        self._coords_true.append(batch["coords"].cpu())
        self._atom_mask.append(batch["atom_mask"].cpu())
        self._at_pred.append(predictions.atom_types_pred)
        self._at_true.append(batch["atom_types"].cpu())
        self._broad_pred.append(predictions.broad_residue_types_pred)
        self._modified_pred.append(predictions.modified_residue_types_pred)
        self._res_true.append(batch["residue_types"].cpu() if batch["residue_types"].cpu().dim()==2 else batch["residue_types"].cpu().unsqueeze(1))

    def _compute_from_partitions(
        self, partitions: dict[str, list[int]]
    ) -> Dict[str, float]:
        c_pred = torch.cat(self._coords_pred, dim=0)
        c_true = torch.cat(self._coords_true, dim=0)
        a_mask = torch.cat(self._atom_mask,   dim=0)
        at_p   = torch.cat(self._at_pred,     dim=0)
        at_t   = torch.cat(self._at_true,     dim=0)
        r_true = torch.cat(self._res_true,    dim=0)

        has_res     = self._broad_pred[0] is not None
        broad_all    = torch.cat(self._broad_pred,    dim=0) if has_res else None
        modified_all = torch.cat(self._modified_pred, dim=0) if has_res else None

        prefix  = "lw" if self.mode == "base_pairs" else "context"
        metrics: Dict[str, float] = {}

        for pname, idxs in partitions.items():
            tag = "global" if pname == "all" else pname.replace("class/", f"{prefix}/")
            sl  = idxs if idxs else []
            if self.use_kabsch:
                metrics[f"loss_breakdown/coords/{tag}"] = _kabsch_rmsd_metric(c_pred[sl], c_true[sl], a_mask[sl]) if sl else float("nan")
            else:
                metrics[f"loss_breakdown/coords/{tag}"] = _masked_mse(c_pred[sl], c_true[sl], a_mask[sl]) if sl else float("nan")
            metrics[f"loss_breakdown/atom_type/{tag}"] = _cross_entropy(at_p[sl], at_t[sl]) if sl else float("nan")
            if has_res:
                metrics[f"loss_breakdown/residue_type/{tag}"] = (
                    residue_type_loss(broad_all[sl], modified_all[sl], r_true[sl]).item()
                    if sl else float("nan")
                )

        return metrics

    def _reset_storage(self) -> None:
        for lst in (self._coords_pred, self._coords_true, self._atom_mask,
                    self._at_pred, self._at_true, self._broad_pred,
                    self._modified_pred, self._res_true):
            lst.clear()

    # ---- Online mode ----------------------------------------------------

    def _accumulate_online(
        self,
        batch: dict,
        predictions: Predictions,
        labels: dict[str, list],
    ) -> None:
        c_pred = predictions.coords_pred
        c_true = batch["coords"].cpu()
        a_mask = batch["atom_mask"].cpu()
        at_p   = predictions.atom_types_pred
        at_t   = batch["atom_types"].cpu()
        r_true = batch["residue_types"].cpu()
        if r_true.dim() == 1:
            r_true = r_true.unsqueeze(1)

        has_res      = predictions.broad_residue_types_pred is not None
        broad_pred   = predictions.broad_residue_types_pred
        modified_pred = predictions.modified_residue_types_pred

        B = c_pred.size(0)
        # Per-sample coord loss
        if self.use_kabsch:
            # Per-sample Kabsch-RMSD; accumulate as (sum_rmsd, n_samples)
            coord_val_per = torch.stack([
                kabsch_rmsd_loss(c_pred[i:i+1], c_true[i:i+1], a_mask[i:i+1])
                for i in range(B)
            ])                                                                  # (B,)
            n_coord_per = torch.ones(B)                                         # 1 per sample
        else:
            # Per-sample sum of squared distances; accumulate as (sum_sq, n_atoms)
            mask_exp = a_mask.unsqueeze(-1).expand_as(c_pred)
            coord_val_per = ((c_pred - c_true) ** 2 * mask_exp).sum(dim=(1, 2, 3))  # (B,)
            n_coord_per   = mask_exp.sum(dim=(1, 2, 3)).clamp(min=1)                 # (B,)

        # Atom-type CE per sample — compute with batch CE on single-sample slices
        # (slightly less efficient but avoids a custom per-sample CE loop)
        at_ce_per = torch.stack([
            torch.tensor(_cross_entropy(at_p[i:i+1], at_t[i:i+1])) for i in range(B)
        ])

        if has_res:
            r_ce_per = torch.stack([
                residue_type_loss(broad_pred[i:i+1], modified_pred[i:i+1], r_true[i:i+1])
                for i in range(B)
            ])

        partition_keys_per_sample = [
            ["all", labels["modified"][i], f"class/{labels['class'][i]}"]
            for i in range(B)
        ]

        for i, pkeys in enumerate(partition_keys_per_sample):
            cv = coord_val_per[i].item()
            cn = n_coord_per[i].item()
            at = at_ce_per[i].item()
            for pk in pkeys:
                self._running[pk]["coords"][0]    += cv; self._running[pk]["coords"][1]    += cn
                self._running[pk]["atom_type"][0] += at; self._running[pk]["atom_type"][1] += 1
                if has_res:
                    self._running[pk]["residue_type"][0] += r_ce_per[i].item()
                    self._running[pk]["residue_type"][1] += 1

    def _compute_from_running(self) -> Dict[str, float]:
        prefix  = "lw" if self.mode == "base_pairs" else "context"
        metrics: Dict[str, float] = {}

        for pk, heads in self._running.items():
            tag = "global" if pk == "all" else pk.replace("class/", f"{prefix}/")
            for head, (s, n) in heads.items():
                val = (s / n) if n > 0 else float("nan")
                # Non-Kabsch coords: accumulated as sum-of-squared-distances / n_atoms → take sqrt
                # Kabsch coords: already mean RMSD per sample → no sqrt needed
                if head == "coords" and not self.use_kabsch:
                    val = math.sqrt(val) if not math.isnan(val) else float("nan")
                metrics[f"loss_breakdown/{head}/{tag}"] = val

        return metrics

    def _reset_running(self) -> None:
        self._running.clear()