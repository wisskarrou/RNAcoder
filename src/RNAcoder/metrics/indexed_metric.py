"""Shared base for metrics needing per-class and per-modification breakdowns.

Epoch mode  — accumulates full lists of tensors + names, partitions at compute time.
Online mode — accumulates lightweight running stats (sum, count) per partition,
              computes from those directly, no tensor lists stored between windows.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List


from RNAcoder.metrics.base_metric import Metric
from RNAcoder.metrics.predictions import Predictions


class IndexedMetric(Metric):
    """Base class for metrics requiring per-class and per-modification partitions.

    Subclasses implement:
    - ``_accumulate``               — store tensors for epoch mode
    - ``_compute_from_partitions``  — compute from index partitions (epoch mode)
    - ``_reset_storage``            — clear tensor lists (epoch mode)
    - ``_accumulate_online``        — update running stats for one batch (online)
    - ``_compute_from_running``     — compute from running stats (online)
    - ``_reset_running``            — clear running stats (online)

    :param sampling_index_path: Path to ``sampling_index.json``.
    :param mode: One of ``"base_pairs"``, ``"backbone"``, ``"residues"``.
    """

    def __init__(self, sampling_index_path: str | Path, mode: str):
        self.mode      = mode
        self.class_key = "LW" if mode == "base_pairs" else "secondary_element"

        with open(sampling_index_path) as f:
            self._index: dict = json.load(f)

        self._names: List[str] = []

    # ------------------------------------------------------------------
    # Epoch mode
    # ------------------------------------------------------------------

    def update(self, batch: dict, predictions: Predictions) -> None:
        for p in batch["graph_path"]:
            self._names.append(Path(p).stem if p is not None else "")
        self._accumulate(batch, predictions)

    def compute(self) -> Dict[str, float]:
        names = self._names
        N     = len(names)
        mod_idx     = [i for i in range(N)
                       if self._index.get(names[i], {}).get("is_modified", False)]
        non_mod_idx = [i for i in range(N)
                       if not self._index.get(names[i], {}).get("is_modified", False)]
        class_indices: dict[str, list[int]] = defaultdict(list)
        for i, name in enumerate(names):
            cls = self._index.get(name, {}).get(self.class_key, "unknown")
            class_indices[cls].append(i)
        partitions = {
            "all":          list(range(N)),
            "modified":     mod_idx,
            "non_modified": non_mod_idx,
            **{f"class/{cls}": idxs for cls, idxs in sorted(class_indices.items())},
        }
        return self._compute_from_partitions(partitions)

    def reset(self) -> None:
        self._names.clear()
        self._reset_storage()

    # ------------------------------------------------------------------
    # Online mode — lightweight running stats, no tensor accumulation
    # ------------------------------------------------------------------

    def update_online(self, batch: dict, predictions: Predictions) -> None:
        """Update running stats for the current log window."""
        names = [
            Path(p).stem if p is not None else ""
            for p in batch["graph_path"]
        ]
        # Per-sample partition labels for this batch
        labels = {
            "all":        ["all"] * len(names),
            "modified":   [
                "modified" if self._index.get(n, {}).get("is_modified", False)
                else "non_modified"
                for n in names
            ],
            "class": [
                self._index.get(n, {}).get(self.class_key, "unknown")
                for n in names
            ],
        }
        self._accumulate_online(batch, predictions, labels)

    def compute_online(self) -> Dict[str, float]:
        return self._compute_from_running()

    def reset_online(self) -> None:
        self._reset_running()

    # ------------------------------------------------------------------
    # Subclass hooks — epoch mode
    # ------------------------------------------------------------------

    def _accumulate(self, batch: dict, predictions: Predictions) -> None:
        raise NotImplementedError

    def _compute_from_partitions(
        self, partitions: dict[str, list[int]]
    ) -> Dict[str, float]:
        raise NotImplementedError

    def _reset_storage(self) -> None:
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Subclass hooks — online mode
    # ------------------------------------------------------------------

    def _accumulate_online(
        self,
        batch: dict,
        predictions: Predictions,
        labels: dict[str, list],
    ) -> None:
        """Update running stats for one batch.

        :param labels: Per-sample classification:
            ``labels["all"]``      — always ``"all"``
            ``labels["modified"]`` — ``"modified"`` or ``"non_modified"``
            ``labels["class"]``    — LW or context label per sample
        """
        raise NotImplementedError

    def _compute_from_running(self) -> Dict[str, float]:
        raise NotImplementedError

    def _reset_running(self) -> None:
        raise NotImplementedError