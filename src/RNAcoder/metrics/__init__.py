"""Metric registry for RNAcoder.

To register a new metric
------------------------
1. Create ``RNAcoder/src/RNAcoder/metrics/my_metric.py``, subclass
   :class:`~RNAcoder.metrics.indexed_metric.IndexedMetric` (or :class:`Metric`).
2. Add one entry to ``METRIC_REGISTRY``:
       "my_metric": lambda path, mode: MyMetric(path, mode)
3. Pass ``--metrics my_metric`` on the command line.
"""

from __future__ import annotations

from typing import Callable, Dict

from RNAcoder.metrics.predictions import Predictions
from RNAcoder.metrics.base_metric import Metric
from RNAcoder.metrics.indexed_metric import IndexedMetric
from RNAcoder.metrics.metric_accumulator import MetricAccumulator
from RNAcoder.metrics.rmsd import RMSDMetric
from RNAcoder.metrics.loss_metric import LossMetric
from RNAcoder.metrics.residue_accuracy import ResidueTypeAccuracyMetric
from RNAcoder.metrics.atom_type_accuracy import AtomTypeAccuracyMetric
from RNAcoder.metrics.broad_residue_accuracy import BroadResidueTypeAccuracyMetric
from RNAcoder.metrics.modified_residue_accuracy import ModifiedResidueTypeAccuracyMetric
from RNAcoder.metrics.residue_confusion_matrix import ResidueConfusionMatrixMetric

MetricFactory = Callable[[str, str], Metric]

METRIC_REGISTRY: Dict[str, MetricFactory] = {
    "rmsd":                           lambda path, mode: RMSDMetric(path, mode),
    "loss_breakdown":                 lambda path, mode: LossMetric(path, mode),
    "residue_type_accuracy":          lambda path, mode: ResidueTypeAccuracyMetric(),
    "broad_atom_type_accuracy":       lambda path, mode: AtomTypeAccuracyMetric(broad=True),
    "full_atom_type_accuracy":        lambda path, mode: AtomTypeAccuracyMetric(broad=False),
    "broad_residue_type_accuracy":    lambda path, mode: BroadResidueTypeAccuracyMetric(),
    "modified_residue_type_accuracy": lambda path, mode: ModifiedResidueTypeAccuracyMetric(),
    "residue_confusion_matrix":       lambda path, mode: ResidueConfusionMatrixMetric(),
}


def build_metric_accumulator(
    metric_names: list[str],
    sampling_index_path: str,
    mode: str,
    online: bool = False,
    use_kabsch: bool = False,
) -> MetricAccumulator:
    """Instantiate a :class:`MetricAccumulator` from a list of metric names.

    :param metric_names: Names to look up in :data:`METRIC_REGISTRY`.
    :param sampling_index_path: Path to ``sampling_index.json``.
    :param mode: One of ``"base_pairs"``, ``"backbone"``, ``"residues"``.
    :param online: If True, build in online mode (train); else epoch mode (val).
    :param use_kabsch: If True, ``loss_breakdown`` uses Kabsch-RMSD for coords.
    :raises ValueError: If any name is not in the registry.
    """
    unknown = [n for n in metric_names if n not in METRIC_REGISTRY]
    if unknown:
        raise ValueError(
            f"Unknown metric(s): {unknown}. "
            f"Available: {sorted(METRIC_REGISTRY)}"
        )
    metrics = []
    for name in metric_names:
        if name == "loss_breakdown":
            metrics.append(LossMetric(sampling_index_path, mode, use_kabsch=use_kabsch))
        else:
            metrics.append(METRIC_REGISTRY[name](sampling_index_path, mode))
    return MetricAccumulator(metrics, online=online)


__all__ = [
    "Predictions",
    "Metric",
    "IndexedMetric",
    "MetricAccumulator",
    "RMSDMetric",
    "LossMetric",
    "ResidueTypeAccuracyMetric",
    "AtomTypeAccuracyMetric",
    "BroadResidueTypeAccuracyMetric",
    "ModifiedResidueTypeAccuracyMetric",
    "ResidueConfusionMatrixMetric",
    "METRIC_REGISTRY",
    "build_metric_accumulator",
]