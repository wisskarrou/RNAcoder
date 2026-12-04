"""Routes unified-encoder predictions to per-type metric stacks.

The unified encoder emits a fixed 3-block prediction for every sample, but each
sample belongs to exactly one type (residues / base_pair / backbone). To obtain
residues-wide, base-pair-wide and backbone-wide numbers that are directly
comparable to the single-mode autoencoders, this router:

1. splits each batch by ``sample_type``,
2. slices the relevant output blocks back into that type's standard layout
   (residues -> block 0; base_pair -> blocks [0, 1]; backbone -> blocks [0, 2]),
3. feeds the slice to a per-type :class:`MetricAccumulator` built from that
   type's own ``sampling_index.json`` (so ``LW`` vs ``secondary_element`` class
   keys are handled exactly as in single-mode training),
4. re-emits every metric prefixed with the type name (``residues/…``,
   ``base_pairs/…``, ``backbone/…``).

Existing metrics are reused unchanged. The router exposes the same
``update`` / ``compute`` / ``reset`` / ``online`` surface as
:class:`MetricAccumulator`, so the trainer treats it as a drop-in accumulator.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

from RNAcoder.dataset.unified_dataset import BLOCK_MAP, SAMPLE_TYPE_ID
from RNAcoder.metrics import build_metric_accumulator
from RNAcoder.metrics.predictions import Predictions

# Keys carrying a per-block dimension that must be sliced to the type's blocks.
_BLOCK_KEYS = ("coords", "atom_mask", "atom_types", "broad_atom_types", "residue_types")


class UnifiedMetricRouter:
    """Per-type metric dispatcher for the unified encoder.

    :param unified_dataset: The :class:`UnifiedDataset` being evaluated (provides
        the streams, their ``sampling_index.json`` paths and block maps).
    :param metric_names: Metric names to build for every type.
    :param online: Build the per-type accumulators in online (train) mode.
    :param use_kabsch: Forwarded to ``loss_breakdown``.
    """

    def __init__(self, unified_dataset, metric_names, online: bool = False,
                 use_kabsch: bool = False):
        self.online = online
        self.routes = []
        for s in unified_dataset.streams:
            pair_type = s["pair_type"]
            path = Path(s["dataset"].residue_pair_dataset_path) / "sampling_index.json"
            acc = build_metric_accumulator(
                metric_names, str(path), pair_type,
                online=online, use_kabsch=use_kabsch,
            )
            self.routes.append({
                "type_id": SAMPLE_TYPE_ID[pair_type],
                "blocks":  BLOCK_MAP[pair_type],
                "prefix":  pair_type,
                "acc":     acc,
            })

    # ------------------------------------------------------------------

    @staticmethod
    def _slice_batch(batch: dict, sel, blocks) -> dict:
        sel_list = sel.tolist()
        sub = {}
        for k in _BLOCK_KEYS:
            v = batch.get(k)
            sub[k] = None if v is None else v[sel][:, blocks]
        sub["graph_path"] = [batch["graph_path"][i] for i in sel_list]
        return sub

    @staticmethod
    def _slice_pred(predictions: Predictions, sel, blocks) -> Predictions:
        def _s(t):
            return None if t is None else t[sel][:, blocks]
        return Predictions(
            coords_pred=_s(predictions.coords_pred),
            atom_types_pred=_s(predictions.atom_types_pred),
            broad_residue_types_pred=_s(predictions.broad_residue_types_pred),
            modified_residue_types_pred=_s(predictions.modified_residue_types_pred),
        )

    def update(self, batch: dict, predictions: Predictions) -> None:
        sample_type = batch["sample_type"]
        for route in self.routes:
            sel = (sample_type == route["type_id"]).nonzero(as_tuple=True)[0]
            if sel.numel() == 0:
                continue
            sub_batch = self._slice_batch(batch, sel, route["blocks"])
            sub_pred = self._slice_pred(predictions, sel, route["blocks"])
            route["acc"].update(sub_batch, sub_pred)

    def compute(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for route in self.routes:
            for k, v in route["acc"].compute().items():
                out[f"{route['prefix']}/{k}"] = v
        return out

    def reset(self) -> None:
        for route in self.routes:
            route["acc"].reset()
