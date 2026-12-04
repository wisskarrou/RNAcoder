"""W&B logging abstraction for RNAcoder training runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import wandb


class WandbLogger:
    """Thin wrapper around :mod:`wandb` for RNAcoder training.

    :param project: W&B project name.
    :param run_name: Human-readable name for the run (optional).
    :param config: Hyper-parameter dict logged at run init.
    :param tags: List of string tags.
    :param disabled: If True, all calls are no-ops (useful for debugging).
    :param run_id: W&B run ID to resume (e.g. from a checkpoint's
        ``wandb_run_id``). When given, the run is resumed with
        ``resume="must"`` instead of starting a new one.
    """

    def __init__(
        self,
        entity: str,
        project: str = "RNAcoder",
        run_name: str | None = None,
        config: dict | None = None,
        tags: list[str] | None = None,
        disabled: bool = False,
        run_id: str | None = None,
    ):
        self.disabled = disabled
        if not disabled:
            self.run = wandb.init(
                project=project,
                entity=entity,
                name=run_name,
                config=config or {},
                tags=tags or [],
                id=run_id,
                resume="must" if run_id else None,
            )
            # Define metric groupings and x-axis so W&B charts are meaningful
            # out of the box without any manual UI configuration.
            wandb.define_metric("epoch")
            for prefix in ("train", "val", "test"):
                wandb.define_metric(f"{prefix}/*", step_metric="epoch")
            wandb.define_metric("lr", step_metric="epoch")
        else:
            self.run = None

    # ------------------------------------------------------------------
    # Core logging
    # ------------------------------------------------------------------

    def log(self, metrics: dict[str, Any], epoch: int) -> None:
        """Log a dict of scalar metrics for one epoch.

        Always uses ``epoch`` as the x-axis via ``wandb.define_metric`` so
        W&B never drops calls due to a non-monotonic internal step counter.

        :param metrics: ``{metric_name: value}`` mapping. Keys should follow
            the ``train/<name>`` / ``val/<name>`` convention so W&B groups
            them automatically.
        :param epoch: Current epoch index (used as x-axis).
        """
        
        if not self.disabled:
            wandb.log({"epoch": epoch, **metrics})

    def log_model(self, checkpoint_path: str | Path, name: str = "checkpoint") -> None:
        """Upload a checkpoint file as a W&B Artifact.

        :param checkpoint_path: Path to the ``.pt`` file.
        :param name: Artifact name shown in the W&B UI.
        """
        if self.disabled:
            return
        artifact = wandb.Artifact(name=name, type="model")
        artifact.add_file(str(checkpoint_path))
        self.run.log_artifact(artifact)

    def finish(self) -> None:
        """Mark the W&B run as finished."""
        if not self.disabled:
            wandb.finish()

    @property
    def run_id(self) -> str | None:
        return self.run.id if self.run else None