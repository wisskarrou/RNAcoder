"""Training callbacks: early stopping, checkpointing, LR scheduling."""

from __future__ import annotations

from pathlib import Path

import torch


class EarlyStopping:
    """Stop training when validation loss stops improving.

    :param patience: Epochs to wait for improvement before stopping.
    :param min_delta: Minimum decrease in val loss to count as improvement.
    """

    def __init__(self, patience: int = 10, min_delta: float = 1e-4):
        self.patience   = patience
        self.min_delta  = min_delta
        self._best      = float("inf")
        self._counter   = 0
        self.should_stop = False

    def step(self, val_loss: float) -> bool:
        """Call after each validation epoch.

        :returns: True if training should stop.
        """
        if val_loss < self._best - self.min_delta:
            self._best    = val_loss
            self._counter = 0
        else:
            self._counter += 1
            if self._counter >= self.patience:
                self.should_stop = True
        return self.should_stop


class CheckpointSaver:
    """Save the best and latest model checkpoints.

    Saved dict keys: ``model``, ``optimizer``, ``scheduler``, ``epoch``, ``val_loss``.

    :param save_dir: Directory where ``.pt`` files are written.
    :param save_latest: If True also save a ``latest.pt`` on every epoch.
    """

    def __init__(self, save_dir: str | Path, save_latest: bool = True):
        self.save_dir    = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.save_latest = save_latest
        self._best_loss  = float("inf")

    def step(
        self,
        val_loss: float,
        epoch: int,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler=None,
        wandb_run_id: str | None = None,
    ) -> Path | None:
        """Persist state. Returns path to best checkpoint if a new best was saved.

        :param val_loss: Current validation loss.
        :param epoch: Current epoch index.
        :param model: Model whose weights to save.
        :param optimizer: Optimizer state to persist.
        :param scheduler: LR scheduler state (optional).
        :param wandb_run_id: W&B run ID so a crashed run can be resumed with
            ``wandb.init(id=..., resume="must")``.
        :returns: Path of saved best checkpoint, or None.
        """
        state = {
            "epoch":        epoch,
            "val_loss":     val_loss,
            "model":        model.state_dict(),
            "model_config": getattr(model, "_model_config", {}),
            "optimizer":    optimizer.state_dict(),
            "scheduler":    scheduler.state_dict() if scheduler is not None else None,
            "wandb_run_id": wandb_run_id,
        }

        if self.save_latest:
            torch.save(state, self.save_dir / "latest.pt")

        if val_loss < self._best_loss:
            self._best_loss = val_loss
            best_path = self.save_dir / "best.pt"
            torch.save(state, best_path)
            return best_path

        return None

    def save_encoder(self, model: torch.nn.Module, tag: str = "best") -> Path:
        """Save only the encoding path to ``<save_dir>/encoder_<tag>.pt``.

        Produces a lightweight file containing only
        ``{encoder_type, encoder_state_dict, bottleneck_*}`` — no optimizer or
        scheduler state. Used as the source for downstream embedding inference.

        The bottleneck is saved alongside the encoder because for
        ``framework="vae"`` / ``"vq_vae"`` it is part of the encoding path
        (posterior mean / codebook lookup), not of the decoder.

        :param model: The full :class:`~RNAcoder.models.Autoencoder`.
        :param tag: File suffix, e.g. ``"best"`` or ``"epoch42"``.
        :returns: Path to the saved file.
        """
        path = self.save_dir / f"encoder_{tag}.pt"
        torch.save(
            {
                "encoder_type":       model.encoder_type,
                "encoder_state_dict": model.encoder.state_dict(),
                "framework":          getattr(model, "framework", "autoencoder"),
                "bottleneck_config":  getattr(model, "_bottleneck_config", {}),
                "bottleneck_state_dict": (
                    model.bottleneck.state_dict() if hasattr(model, "bottleneck") else {}
                ),
                "n_atom_basis": model.n_atom_basis,
                "latent_dim": model.latent_dim,
                "num_enc_layers": model.num_enc_layers,
                "predict_residue_types": model.predict_residue_types,
                "n_residues": model.n_residues,
                "n_elements": model.n_elements,
                "d_atom": model.d_atom,
                "d_model": model.d_model,
                "nhead": model.nhead,
                "dim_feedforward": model.dim_feedforward,
                "dropout": model.dropout,
                "swiglu": model.swiglu,
                "backbone_only": model.backbone_only,
                # Full constructor kwargs (incl. the eq_* EquiformerV3 hyper-parameters
                # the fields above lack), so embed.load_encoder can rebuild the exact
                # architecture.
                "model_config": getattr(model, "_model_config", {}),
            },
            path,
        )
        return path


class LRSchedulerCallback:
    """Wrap a PyTorch LR scheduler so it plugs into the Trainer callback API.

    :param scheduler: Any ``torch.optim.lr_scheduler`` instance.
    :param monitor: ``"val"`` to step on val loss, ``"train"`` for train loss.
    """

    def __init__(self, scheduler, monitor: str = "val"):
        self.scheduler = scheduler
        self.monitor   = monitor

    def step(self, train_loss: float, val_loss: float) -> None:
        """Step the scheduler with the appropriate loss.

        Handles both metric-aware schedulers (e.g. ``ReduceLROnPlateau``)
        and epoch-based ones transparently.
        """
        loss = val_loss if self.monitor == "val" else train_loss
        try:
            self.scheduler.step(loss)   # ReduceLROnPlateau
        except TypeError:
            self.scheduler.step()       # CosineAnnealingLR, StepLR, …