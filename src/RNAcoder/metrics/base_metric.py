"""Base class for all RNAcoder evaluation metrics.

Two accumulation modes
----------------------
**Epoch mode** (val set, exact):
    ``update`` is called every batch; ``compute`` is called once at epoch end.

**Online mode** (train set, every log_every batches):
    ``update_online`` is called every batch and accumulates a lightweight
    running state. ``compute_online`` is called every ``log_every`` batches
    and returns partial results, then ``reset_online`` clears the window.

Subclasses may implement one or both modes. The default implementations of
``update_online`` / ``compute_online`` / ``reset_online`` delegate to the
epoch-mode methods so simple metrics get online mode for free (at the cost
of storing tensors for ``log_every`` batches rather than a full epoch).
Subclasses that want a truly lightweight online path should override them.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict

from RNAcoder.metrics.predictions import Predictions


class Metric(ABC):
    """Abstract base class for an evaluation metric."""

    # ------------------------------------------------------------------
    # Epoch mode (val — exact)
    # ------------------------------------------------------------------

    @abstractmethod
    def update(self, batch: dict, predictions: Predictions) -> None:
        """Accumulate state from one batch (epoch mode)."""

    @abstractmethod
    def compute(self) -> Dict[str, float]:
        """Return metric_name → float after a full epoch."""

    @abstractmethod
    def reset(self) -> None:
        """Clear epoch-mode state."""

    # ------------------------------------------------------------------
    # Online mode (train — every log_every batches)
    # ------------------------------------------------------------------

    def update_online(self, batch: dict, predictions: Predictions) -> None:
        """Accumulate state for the current log window (online mode).

        Default: delegates to ``update`` so subclasses that don't need a
        separate online path get it for free.
        """
        self.update(batch, predictions)

    def compute_online(self) -> Dict[str, float]:
        """Return partial results for the current log window.

        Default: delegates to ``compute``.
        """
        return self.compute()

    def reset_online(self) -> None:
        """Clear online-mode window state.

        Default: delegates to ``reset``.
        """
        self.reset()