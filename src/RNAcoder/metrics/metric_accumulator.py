"""MetricAccumulator — dispatches to Metric instances in epoch or online mode."""

from __future__ import annotations

from typing import Dict, List

from RNAcoder.metrics.base_metric import Metric
from RNAcoder.metrics.predictions import Predictions


class MetricAccumulator:
    """Owns a list of :class:`Metric` instances and dispatches updates.

    :param metrics: Instantiated metrics.
    :param online: If True, use online mode (``update_online`` / ``compute_online`` /
        ``reset_online``). If False, use epoch mode (``update`` / ``compute`` / ``reset``).
    """

    def __init__(self, metrics: List[Metric], online: bool = False):
        self.metrics = metrics
        self.online  = online

    def update(self, batch: dict, predictions: Predictions) -> None:
        if self.online:
            for m in self.metrics:
                m.update_online(batch, predictions)
        else:
            for m in self.metrics:
                m.update(batch, predictions)

    def compute(self) -> Dict[str, float]:
        results: Dict[str, float] = {}
        if self.online:
            for m in self.metrics:
                results.update(m.compute_online())
        else:
            for m in self.metrics:
                results.update(m.compute())
        return results

    def reset(self) -> None:
        if self.online:
            for m in self.metrics:
                m.reset_online()
        else:
            for m in self.metrics:
                m.reset()