"""Main Trainer for RNAcoder autoencoders.

Handles train / val loops, integrates the weighted sampler, W&B logging,
early stopping, checkpointing, and LR scheduling.

Usage example
-------------
>>> from RNAcoder.dataset import ResiduePairDataset
>>> from RNAcoder.models import Autoencoder
>>> from RNAcoder.training import Trainer
>>> dataset = ResiduePairDataset(pair_type="base_pairs")
>>> model   = Autoencoder()
>>> trainer = Trainer(model=model, train_dataset=dataset, mode="base_pairs")
>>> trainer.fit()
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Optional

import time
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np

from RNAcoder.dataset import ResiduePairDataset
from RNAcoder.dataset import build_dataloader, _pyg_collate
from RNAcoder.losses import reconstruction_loss_RNATOM37
from RNAcoder.training import CheckpointSaver, EarlyStopping, LRSchedulerCallback
from RNAcoder.training import WandbLogger
from RNAcoder.training.augment import denoise_dense, denoise_graph
from RNAcoder.metrics import build_metric_accumulator, METRIC_REGISTRY
from RNAcoder.metrics.predictions import Predictions
from RNAcoder.models.encoders.transformer import TransformerInput

# Valid autoencoder operating modes
AutoencoderMode = Literal["residues", "base_pairs", "backbone", "unified_encoder"]

# Quantiser-collapse guard (see Trainer._check_quantiser_collapse). A discrete
# bottleneck that maps every sample to the same handful of codes carries almost
# no information, and — for FSQ especially — that state is a fixed point it
# cannot train its way out of, so the run is dead on arrival and should be
# stopped rather than left to burn its whole wall-clock budget.
_COLLAPSE_PERPLEXITY = 2.0    # effective codes per batch below which we complain
_COLLAPSE_USAGE      = 0.3    # fraction of levels/codes visited, below which too
_COLLAPSE_PATIENCE   = 3      # consecutive epochs before the warning fires

import pynvml, threading, time

class GPUUtilSampler:
    def __init__(self, device_idx=0, interval=0.05):
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(device_idx)
        self.interval = interval
        self._samples = []
        self._stop = threading.Event()

    def start(self):
        self._stop.clear()
        self._t = threading.Thread(target=self._sample, daemon=True)
        self._t.start()

    def stop(self):
        self._stop.set()
        self._t.join()
        return sum(self._samples) / len(self._samples) if self._samples else 0.0

    def _sample(self):
        while not self._stop.is_set():
            r = pynvml.nvmlDeviceGetUtilizationRates(self.handle)
            self._samples.append(r.gpu)
            time.sleep(self.interval)

class Trainer:
    """Train / validate an :class:`~RNAcoder.models.Autoencoder`.

    :param model: The autoencoder to train.
    :param train_dataset: Training :class:`~RNAcoder.dataset.ResiduePairDataset`.
    :param mode: Which autoencoder to train — one of ``"residues"``,
        ``"base_pairs"``, or ``"backbone"``. Controls which fields are expected
        in the batch and which loss branches are active.
    :param val_dataset: Validation dataset (optional; disables early stopping if absent).
    :param lr: Initial learning rate.
    :param batch_size: Mini-batch size.
    :param num_workers: DataLoader worker processes.
    :param max_epochs: Maximum training epochs.
    :param checkpoint_dir: Where to write ``.pt`` checkpoints.
    :param patience: Early stopping patience (epochs).
    :param logger: A :class:`~RNAcoder.training.logger.WandbLogger` instance.
        Pass ``None`` to disable W&B logging.
    :param device: ``"cuda"`` or ``"cpu"``; auto-detected if not given.
    :param loss_weights: ``dict`` with optional keys ``w_coords``, ``w_atom_type``,
        ``w_residue_type`` forwarded to the reconstruction loss.
    """

    def __init__(
        self,
        model: nn.Module,
        train_dataset: ResiduePairDataset,
        mode: AutoencoderMode = "base_pairs",
        val_dataset: Optional[ResiduePairDataset] = None,
        test_dataset: Optional[ResiduePairDataset] = None,
        lr: float = 1e-3,
        batch_size: int = 32,
        num_workers: int = 4,
        max_epochs: int = 100,
        checkpoint_dir: str | Path = "checkpoints",
        patience: int = 10,
        logger: Optional[WandbLogger] = None,
        device: str | None = None,
        loss_weights: dict | None = None,
        focal: bool = False,
        focal_gamma: float = 2.0,
        log_every: int = 50,
        timed: bool = False,
        weighted_sampling: bool = True,
        num_train_samples: int | None = None,
        num_val_samples: int | None = None,
        num_test_samples: int | None = None,
        epoch_size: int | None = None,
        val_epoch_size: int | None = None,
        test_epoch_size: int | None = None,
        metric_names: list[str] | None = None,
        intra_epoch_logs: bool = False,
        persistent_workers: bool = False,
        prefetch_factor: int = 2,
        no_training: bool = False,
        input_full_atom_type: bool = False,
        output_broad_atom_type: bool = False,
        random_atom_mask: bool = False,
        use_kabsch: bool = False,
        seed: int = 42,
        framework: str = "autoencoder",
        w_kl: float = 1e-4,
        kl_warmup_epochs: int = 0,
        denoise: bool = False,
        denoise_frac: float = 0.1,
        denoise_coord_sigma: float = 1.0,
        denoise_mask_types: bool = True,
        resume_state: dict | None = None,
        resume_best_val_loss: float | None = None,
    ):
        assert mode in ("residues", "base_pairs", "backbone", "unified_encoder"), (
            f"Unsupported mode '{mode}'. Choose from: 'residues', 'base_pairs', "
            "'backbone', 'unified_encoder'."
        )
        self.model        = model
        self.mode         = mode
        self.max_epochs   = max_epochs
        self.loss_weights = loss_weights or {}
        self.logger       = logger
        self.log_every    = log_every
        self.timed = timed
        self.intra_epoch_logs = intra_epoch_logs
        self.no_training = no_training
        self.input_full_atom_type = input_full_atom_type
        self.output_broad_atom_type = output_broad_atom_type
        self.random_atom_mask = random_atom_mask
        self.focal = focal
        self.focal_gamma = focal_gamma
        self.use_kabsch = use_kabsch

        # Bottleneck regularisation (see models/bottleneck.py). The VAE's KL is
        # scaled by --w_kl (optionally linearly warmed up over the first
        # kl_warmup_epochs epochs); the VQ-VAE's commitment/codebook loss already
        # carries its own beta and enters the total at weight 1.
        self.framework        = framework
        self.w_kl             = w_kl
        self.kl_warmup_epochs = kl_warmup_epochs
        # Suffix used in logged/serialised loss keys: loss_kl or loss_vq.
        self._bottleneck_tag  = {"vae": "kl", "vq_vae": "vq", "fsq": "fsq"}.get(framework)
        # Consecutive epochs the discrete bottleneck has looked collapsed.
        self._collapse_streak = 0

        # Denoising input augmentation (see training/augment.py). Applies to the
        # encoder input only, during training only, and identically for every
        # framework so it can't tilt an autoencoder/VAE/VQ-VAE comparison.
        self.denoise             = denoise
        self.denoise_frac        = denoise_frac
        self.denoise_coord_sigma = denoise_coord_sigma
        self.denoise_mask_types  = denoise_mask_types

        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model.to(self.device)

        # Store dataloader params for test evaluation
        self._batch_size         = batch_size
        self._num_workers        = num_workers
        self._persistent_workers = persistent_workers
        self._prefetch_factor    = prefetch_factor
        self._seed               = seed

        print("start building dataloaders")

        # DataLoaders — weighted sampling only for training
        print(f"len(train_dataset)={len(train_dataset)}")
        self.train_loader = build_dataloader(
            train_dataset, mode=mode, batch_size=batch_size, num_workers=num_workers,
            weighted_sampling=weighted_sampling, num_samples=num_train_samples, target_epoch_size=epoch_size, persistent_workers=persistent_workers, prefetch_factor=prefetch_factor if num_workers > 0 else None,
            seed=seed,
        )
        print("train dataloader built")
        self.val_loader = (
            build_dataloader(val_dataset, mode=mode, batch_size=batch_size, num_workers=num_workers, weighted_sampling=weighted_sampling, num_samples=num_val_samples, target_epoch_size=val_epoch_size, persistent_workers=persistent_workers, prefetch_factor=prefetch_factor if num_workers > 0 else None,
            seed=seed)
            if val_dataset is not None
            else None
        )
        print("val dataloader built")
        self.test_loader = (
            build_dataloader(test_dataset, mode=mode, batch_size=batch_size, num_workers=num_workers, weighted_sampling=weighted_sampling, num_samples=num_test_samples, target_epoch_size=test_epoch_size, persistent_workers=persistent_workers, prefetch_factor=prefetch_factor if num_workers > 0 else None,
            seed=seed)
            if test_dataset is not None
            else None
        )
        print("test dataloader built")
        # Optimiser + scheduler
        self.optimizer = AdamW(model.parameters(), lr=lr)
        _scheduler     = ReduceLROnPlateau(self.optimizer, patience=patience // 2)
        self.lr_cb     = LRSchedulerCallback(_scheduler, monitor="val")

        # Callbacks
        self.early_stopping   = EarlyStopping(patience=patience) if val_dataset is not None else None
        self.checkpoint_saver = CheckpointSaver(checkpoint_dir)
        # Metric accumulators — computed end of each epoch for both train and val.
        # Metrics are resolved from metric_names via METRIC_REGISTRY.
        _metric_names = metric_names or list(METRIC_REGISTRY)

        def _make_accumulator(dataset, online: bool):
            if dataset is None:
                return None
            if mode == "unified_encoder":
                # Per-type routing: residue-, base-pair- and backbone-wide metrics.
                from RNAcoder.metrics.unified_router import UnifiedMetricRouter
                return UnifiedMetricRouter(dataset, _metric_names, online=online, use_kabsch=use_kabsch)
            p = Path(dataset.residue_pair_dataset_path) / "sampling_index.json"
            return build_metric_accumulator(_metric_names, p, mode, online=online, use_kabsch=use_kabsch) if p.exists() else None

        self.train_metric_accumulator = _make_accumulator(train_dataset, online=True)
        self.val_metric_accumulator   = _make_accumulator(val_dataset,   online=False)
        self.test_metric_accumulator  = _make_accumulator(test_dataset,  online=False)

        # Val metrics at the best epoch — populated in fit() when best.pt is saved
        self._best_epoch:       int | None  = None
        self._best_val_losses:  dict | None = None
        self._best_val_metrics: dict        = {}

        # Resume from a previously saved checkpoint (see train.py's --resume).
        # resume_state is the loaded latest.pt dict (model/optimizer/scheduler/
        # epoch); resume_best_val_loss is the best val loss seen so far
        # (from best.pt, when it exists) so the checkpoint saver and early
        # stopping don't treat a worse `latest` epoch as a new best.
        self._start_epoch = 0
        if resume_state is not None:
            self.model.load_state_dict(resume_state["model"])
            self.optimizer.load_state_dict(resume_state["optimizer"])
            if resume_state.get("scheduler") is not None:
                self.lr_cb.scheduler.load_state_dict(resume_state["scheduler"])
            self._start_epoch = resume_state["epoch"] + 1
            if resume_best_val_loss is not None:
                self.checkpoint_saver._best_loss = resume_best_val_loss
                if self.early_stopping is not None:
                    self.early_stopping._best = resume_best_val_loss
            print(f"Resumed training state: model/optimizer/scheduler restored, "
                  f"starting at epoch {self._start_epoch} "
                  f"(best val_loss so far: {resume_best_val_loss})")

        print("init finished")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self) -> None:
        """Run the full training loop up to ``max_epochs``.

        Starts at ``self._start_epoch`` (0, unless a checkpoint was passed
        via ``resume_state`` in the constructor).
        """
        for epoch in range(self._start_epoch, self.max_epochs):
            print(f"Entering epoch {epoch}")
            train_losses = self._run_epoch(self.train_loader, train=not self.no_training,  epoch=epoch, timed=self.timed,
                                            metric_accumulator=self.train_metric_accumulator)
            print(f"Ended running epoch on train. Switching to val")
            val_losses   = self._run_epoch(self.val_loader,   train=False, epoch=epoch, timed=self.timed,
                                            metric_accumulator=self.val_metric_accumulator) if self.val_loader else train_losses
            print(f"Ended running epoch on val")
 
            self._check_quantiser_collapse(train_losses, epoch)

            self.lr_cb.step(train_losses["total"], val_losses["total"])

            # ---- Metrics (train + val, end of epoch) ----------------------
            def _collect_metrics(accumulator, prefix):
                if accumulator is None:
                    return {}
                result = {f"{prefix}/{k}": v for k, v in accumulator.compute().items()}
                accumulator.reset()
                return result

            extra_metrics = {
                **_collect_metrics(self.train_metric_accumulator, "train"),
                **_collect_metrics(self.val_metric_accumulator,   "val"),
            }
 
            best_path = self.checkpoint_saver.step(
                val_losses["total"], epoch,
                self.model, self.optimizer, self.lr_cb.scheduler,
                wandb_run_id=self.logger.run_id if self.logger else None,
            )

            metrics = {
                "train/loss":         train_losses["total"],
                "train/loss_coords":  train_losses["coords"],
                "train/loss_atom":    train_losses["atom_type"],
                "train/loss_residue": train_losses["residue_type"],
                "val/loss":           val_losses["total"],
                "val/loss_coords":    val_losses["coords"],
                "val/loss_atom":      val_losses["atom_type"],
                "val/loss_residue":   val_losses["residue_type"],
                "lr": self.optimizer.param_groups[0]["lr"],
                **self._bottleneck_metrics(train_losses, "train"),
                **self._bottleneck_metrics(val_losses,   "val"),
                **extra_metrics,
            }
            if best_path is not None:
                self.checkpoint_saver.save_encoder(self.model, tag="best")
                # Snapshot val metrics at the best epoch for split_metrics.json
                self._best_epoch      = epoch
                self._best_val_losses = val_losses.copy()
                self._best_val_metrics = {
                    k[len("val/"):]: v
                    for k, v in extra_metrics.items()
                    if k.startswith("val/")
                }

            if self.logger:
                self.logger.log(metrics, epoch=epoch)
                if best_path is not None:
                    self.logger.log_model(best_path, name=f"best_epoch{epoch}")
            else:
                print(
                    f"[{epoch:04d}] "
                    f"train={train_losses['total']:.4f} "
                    f"(coords={train_losses['coords']:.4f} "
                    f"atom={train_losses['atom_type']:.4f} "
                    f"res={train_losses['residue_type']:.4f})  "
                    f"val={val_losses['total']:.4f}"
                )
 
            if self.early_stopping and self.early_stopping.step(val_losses["total"]):
                print(f"Early stopping at epoch {epoch}.")
                break

        if self.test_loader is not None:
            self._write_split_metrics()

        if self.logger:
            self.logger.finish()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _check_quantiser_collapse(self, losses: dict, epoch: int) -> None:
        """Warn when a discrete bottleneck has collapsed onto a constant code.

        Both quantisers report an effective-vocabulary metric per batch
        (``fsq_perplexity`` / ``vq_perplexity``) and a utilisation fraction
        (``fsq_channel_usage`` / ``vq_code_usage``). A perplexity of ~1 means
        every sample in the batch received the same code, so the decoder sees a
        constant and the run can only reproduce the dataset mean.

        For FSQ this is unrecoverable without intervention: inside one
        quantisation cell the decoder output is exactly constant, so the true
        gradient w.r.t. the latent spread is zero and only the straight-through
        estimator's fictitious gradient remains. Catching it in the first epochs
        saves the rest of the wall-clock budget.
        """
        if self.framework not in ("fsq", "vq_vae"):
            return
        tag = "fsq" if self.framework == "fsq" else "vq"
        perplexity = losses.get(f"{tag}_perplexity")
        usage = losses.get("fsq_channel_usage" if tag == "fsq" else "vq_code_usage")
        if perplexity is None:
            return
        # vq_code_usage counts codes, not a fraction — normalise it to compare.
        if tag == "vq" and usage is not None:
            codebook_size = getattr(self.model.bottleneck, "codebook_size", None)
            usage = usage / codebook_size if codebook_size else None

        collapsed = perplexity < _COLLAPSE_PERPLEXITY or (
            usage is not None and usage < _COLLAPSE_USAGE
        )
        self._collapse_streak = self._collapse_streak + 1 if collapsed else 0

        if self._collapse_streak == _COLLAPSE_PATIENCE:
            usage_str = f"{usage:.3f}" if usage is not None else "n/a"
            print(
                "\n" + "!" * 72 +
                f"\n[{self.framework} COLLAPSE] epoch {epoch}: perplexity={perplexity:.2f} "
                f"(effective codes per batch), utilisation={usage_str}."
                f"\n  The quantiser has been emitting essentially one code for "
                f"{_COLLAPSE_PATIENCE} epochs, so the decoder sees a constant and this run "
                "can only\n  learn the dataset mean. It will not recover on its own."
                + ("\n  Fix: keep --fsq_input_norm on (it standardises the projected "
                   "activations per\n  channel, which is what keeps samples spread across "
                   "quantisation cells)."
                   if self.framework == "fsq" else
                   "\n  Fix: raise --codebook_size, or check --vq_beta and "
                   "--vq_restart_dead_codes.")
                + "\n" + "!" * 72 + "\n",
                flush=True,
            )
            if self.logger:
                self.logger.log({f"{tag}_collapsed": 1}, epoch=epoch)

    def _bottleneck_metrics(self, losses: dict, prefix: str) -> dict:
        """``{prefix}/loss_kl|loss_vq`` plus bottleneck diagnostics from *losses*.

        Empty for ``framework="autoencoder"``, so the logged metric set is
        unchanged for plain autoencoder runs.
        """
        if self._bottleneck_tag is None:
            return {}
        out = {f"{prefix}/loss_{self._bottleneck_tag}": losses["bottleneck"]}
        for key in ("kl", "posterior_std", "vq_commitment", "vq_perplexity", "vq_code_usage",
                    "fsq_perplexity", "fsq_channel_usage"):
            if key in losses:
                out[f"{prefix}/{key}"] = losses[key]
        return out

    def _write_split_metrics(self) -> None:
        """Evaluate on the test set (best checkpoint) and write split_metrics.json.

        Uses the best model weights saved to disk so test metrics reflect the
        optimal checkpoint, not the last epoch.  Val metrics were captured
        in fit() when best.pt was first written.
        """
        print("\n" + "=" * 58)
        print("  Test set evaluation (best checkpoint)")
        print("=" * 58)

        # Restore best model weights
        best_path = self.checkpoint_saver.save_dir / "best.pt"
        if best_path.exists():
            ckpt = torch.load(best_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt["model"])
            print(f"  Loaded best model from epoch {ckpt.get('epoch', '?')} "
                  f"(val_loss={ckpt.get('val_loss', float('nan')):.6f})")
        else:
            print("  WARN: best.pt not found — evaluating with current model weights")

        # Run test pass
        test_losses = self._run_epoch(
            self.test_loader, train=False, epoch=-1,
            metric_accumulator=self.test_metric_accumulator,
        )
        test_metrics: dict = {}
        if self.test_metric_accumulator is not None:
            test_metrics = self.test_metric_accumulator.compute()
            self.test_metric_accumulator.reset()

        # Print
        print(
            f"  loss={test_losses['total']:.4f}  "
            f"coords={test_losses['coords']:.4f}  "
            f"atom={test_losses['atom_type']:.4f}  "
            f"res={test_losses['residue_type']:.4f}"
        )
        for k, v in sorted(test_metrics.items()):
            if isinstance(v, float):
                print(f"  {k}: {v:.4f}")

        # Log to W&B
        if self.logger:
            self.logger.log(
                {
                    "test/loss":         test_losses["total"],
                    "test/loss_coords":  test_losses["coords"],
                    "test/loss_atom":    test_losses["atom_type"],
                    "test/loss_residue": test_losses["residue_type"],
                    **self._bottleneck_metrics(test_losses, "test"),
                    **{f"test/{k}": v for k, v in test_metrics.items()},
                },
                epoch=self.max_epochs,
            )

        # Build split_metrics.json — skip non-JSON-serializable values (e.g. wandb plots)
        _scalar = (int, float, str, bool, type(None))

        def _bottleneck_block(losses: dict) -> dict:
            """``loss/kl``|``loss/vq`` + diagnostics; empty for plain autoencoders."""
            if self._bottleneck_tag is None:
                return {}
            block = {f"loss/{self._bottleneck_tag}": losses["bottleneck"]}
            for key in ("kl", "posterior_std", "vq_commitment", "vq_perplexity", "vq_code_usage",
                    "fsq_perplexity", "fsq_channel_usage"):
                if key in losses:
                    block[key] = losses[key]
            return block

        val_block: dict = {}
        if self._best_val_losses is not None:
            val_block = {
                "loss/total":        self._best_val_losses["total"],
                "loss/coords":       self._best_val_losses["coords"],
                "loss/atom_type":    self._best_val_losses["atom_type"],
                "loss/residue_type": self._best_val_losses["residue_type"],
                **_bottleneck_block(self._best_val_losses),
                **{k: v for k, v in self._best_val_metrics.items() if isinstance(v, _scalar)},
            }

        test_block: dict = {
            "loss/total":        test_losses["total"],
            "loss/coords":       test_losses["coords"],
            "loss/atom_type":    test_losses["atom_type"],
            "loss/residue_type": test_losses["residue_type"],
            **_bottleneck_block(test_losses),
            **{k: v for k, v in test_metrics.items() if isinstance(v, _scalar)},
        }

        out = {
            "best_epoch": self._best_epoch,
            "val":        val_block,
            "test":       test_block,
        }

        out_path = self.checkpoint_saver.save_dir / "split_metrics.json"
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)
        print(f"  Split metrics written to {out_path}")
        print("=" * 58)

        self._save_test_embeddings()

    @torch.no_grad()
    def _save_test_embeddings(self) -> Path | None:
        """Encode the test set (best checkpoint already loaded) and save embeddings.

        Saves to ``embeddings/test_set_<run_name>/<rna_name>/<mode>.pt`` using the
        same per-RNA dict format as embed.py / reconstruct_complete.py.
        """
        if self.test_loader is None:
            return None

        test_dataset = self.test_loader.dataset
        if not hasattr(test_dataset, "all_residue_pairs"):
            print("  WARN: test_dataset has no all_residue_pairs — skipping test embedding save")
            return None

        run_name = self.checkpoint_saver.save_dir.name
        embeddings_dir = Path("embeddings") / f"test_set_{run_name}"
        embeddings_dir.mkdir(parents=True, exist_ok=True)

        from torch.utils.data import DataLoader as _DataLoader

        loader = _DataLoader(
            test_dataset,
            batch_size=self._batch_size,
            shuffle=False,
            num_workers=self._num_workers,
            collate_fn=_pyg_collate,
            persistent_workers=False,
        )

        all_names = list(test_dataset.all_residue_pairs.keys())
        name_iter = iter(all_names)
        embeddings_by_rna: dict[str, dict[str, torch.Tensor]] = {}
        # VQ-VAE only: the discrete code indices behind each embedding, written
        # alongside as <mode>_codes.pt for alphabet-level analysis.
        codes_by_rna: dict[str, dict[str, torch.Tensor]] = {}

        self.model.eval()
        for batch in loader:
            B = batch["coords"].shape[0]
            batch_names = [next(name_iter) for _ in range(B)]

            coords           = batch["coords"].to(self.device)
            atom_mask        = batch["atom_mask"].to(self.device)
            atom_types       = batch["atom_types"].to(self.device)
            broad_atom_types = batch["broad_atom_types"]
            if broad_atom_types is not None:
                broad_atom_types = broad_atom_types.to(self.device)

            if self.model.encoder_type in ("painn", "egnn", "equiformerv3"):
                enc_input = batch["graph"].to(self.device)
            else:
                enc_input = TransformerInput(
                    coords=coords,
                    atom_types=atom_types if self.input_full_atom_type else broad_atom_types,
                    atom_mask=atom_mask,
                )

            z, codes = self.model.encode_with_codes(enc_input)
            z = z.cpu()
            codes = codes.cpu() if codes is not None else None

            for i, pair_name in enumerate(batch_names):
                # Unified names are "<pair_type>::<local_name>"; strip the prefix
                # before deriving the RNA (PDB-ID) the sample belongs to.
                local_name = pair_name.split("::", 1)[1] if self.mode == "unified_encoder" else pair_name
                rna_name = local_name.split(".")[0]
                embeddings_by_rna.setdefault(rna_name, {})[pair_name] = z[i]
                if codes is not None:
                    codes_by_rna.setdefault(rna_name, {})[pair_name] = codes[i]

        for rna_name, emb_dict in embeddings_by_rna.items():
            out_dir = embeddings_dir / rna_name
            out_dir.mkdir(parents=True, exist_ok=True)
            torch.save(emb_dict, out_dir / f"{self.mode}.pt")
            if rna_name in codes_by_rna:
                torch.save(codes_by_rna[rna_name], out_dir / f"{self.mode}_codes.pt")

        print(f"  Test set embeddings saved to {embeddings_dir} ({len(all_names)} samples)")
        return embeddings_dir

    def _run_epoch(self, loader, *, train: bool, epoch: int = 0, timed=False, metric_accumulator=None) -> dict:
        """Run one epoch; returns mean loss over batches."""
        if loader is None:
            return float("nan")

        self.model.train(train)
        accum = {"total": 0.0, "coords": 0.0, "atom_type": 0.0, "residue_type": 0.0, "bottleneck": 0.0}
        window       = {"total": 0.0, "coords": 0.0, "atom_type": 0.0, "residue_type": 0.0, "bottleneck": 0.0}
        # Bottleneck diagnostics (KL magnitude, VQ perplexity/usage), summed here
        # and averaged over batches at the end alongside the losses.
        aux_accum: dict[str, float] = {}
        n_batches    = len(loader)

        ctx = torch.enable_grad() if train else torch.no_grad()

        # if timed:
        #     sampler = GPUUtilSampler()
        #     sampler.start()
        #     t_epoch_start = time.perf_counter()

        with ctx:
            if timed:
                t_batch_start = time.perf_counter()
                batch_wall_list = []
            for batch_idx, batch in enumerate(loader):
                if timed:
                    batch_wall_ms = (time.perf_counter() - t_batch_start) * 1000
                    batch_wall_list.append(batch_wall_ms)
                    if batch_idx%100==1:
                        print(f"Average batch time for batches {max(0,batch_idx-100)} to {batch_idx}:{np.mean(batch_wall_list)}")
                        batch_wall_list = []
                    t_batch_start = time.perf_counter()
                (total, l_coords, l_atom, l_res, l_bottleneck), predictions, aux_metrics = \
                    self._forward(batch, epoch=epoch)

                # Feed predictions to metrics — no second forward pass
                # Update metric accumulator every batch.
                # Train: online mode (resets every log_every batches above).
                # Val:   epoch mode (resets once at end of epoch in fit()).
                if metric_accumulator is not None:
                    metric_accumulator.update(batch, predictions.cpu())

                if train:
                    self.optimizer.zero_grad()
                    total.backward()
                    self.optimizer.step()


                _tv, _lc, _la, _lr = total.item(), l_coords.item(), l_atom.item(), l_res.item()
                _lb = l_bottleneck.item()

                for d in [accum, window]:
                    d["total"]        += _tv
                    d["coords"]       += _lc
                    d["atom_type"]    += _la
                    d["residue_type"] += _lr
                    d["bottleneck"]   += _lb

                for k, v in aux_metrics.items():
                    aux_accum[k] = aux_accum.get(k, 0.0) + v

                # # ── Step the profiler once per batch ─────────────────────────────
                # if timed and prof is not None:
                #     prof.step()

                # ---- Intra-epoch logging every log_every batches -----------
                if self.intra_epoch_logs and (batch_idx + 1) % self.log_every == 0:
                    phase = "train" if train else "val"
                    w = self.log_every
                    global_step = epoch * n_batches + batch_idx
                    step_metrics = {
                        f"{phase}/loss":         window["total"]        / w,
                        f"{phase}/loss_coords":  window["coords"]       / w,
                        f"{phase}/loss_atom":    window["atom_type"]    / w,
                        f"{phase}/loss_residue": window["residue_type"] / w,
                        "lr": self.optimizer.param_groups[0]["lr"],
                        "real_epoch": epoch,
                    }
                    if self._bottleneck_tag is not None:
                        step_metrics[f"{phase}/loss_{self._bottleneck_tag}"] = (
                            window["bottleneck"] / w
                        )
                    if self.logger:
                        self.logger.log(step_metrics, epoch=global_step)
                    else:
                        print(
                            f"  [{epoch:04d} | {phase} | {batch_idx+1:>5}/{n_batches}] "
                            f"loss={step_metrics[f'{phase}/loss']:.4f}  "
                            f"coords={step_metrics[f'{phase}/loss_coords']:.4f}  "
                            f"atom={step_metrics[f'{phase}/loss_atom']:.4f}  "
                            f"res={step_metrics[f'{phase}/loss_residue']:.4f}"
                        )
                    # Compute + log online metrics, then reset window
                    if metric_accumulator is not None and metric_accumulator.online:
                        online_metrics = metric_accumulator.compute()
                        metric_accumulator.reset()
                        prefixed = {f"{phase}/{k}": v for k, v in online_metrics.items()}
                        if self.logger:
                            self.logger.log({**prefixed, "real_epoch": epoch}, epoch=global_step)
                        else:
                            for k, v in prefixed.items():
                                print(f"    {k}={v:.4f}")
                    window = {"total": 0.0, "coords": 0.0, "atom_type": 0.0, "residue_type": 0.0, "bottleneck": 0.0}

        # if timed:
        #     torch.cuda.synchronize()
        #     wall_ms = (time.perf_counter() - t_epoch_start) * 1000
        #     avg_util = sampler.stop()
        #     print(f"Epoch {epoch}: Wall={wall_ms:.1f}ms  GPU Util={avg_util:.1f}%")

        n = max(len(loader), 1)

        return {
            **{k: v / n for k, v in accum.items()},
            **{k: v / n for k, v in aux_accum.items()},
        }

    def _bottleneck_weight(self, epoch: int) -> float:
        """Weight applied to the bottleneck's regularisation loss at *epoch*.

        ``--w_kl`` for the VAE, linearly warmed up from 0 over the first
        ``--kl_warmup_epochs`` epochs when that is non-zero. The VQ-VAE's loss is
        already scaled by its commitment cost beta, so it enters at weight 1.
        Negative epochs (the test pass) always use the fully warmed-up weight.
        """
        if self.framework == "vae":
            if self.kl_warmup_epochs > 0 and epoch >= 0:
                return self.w_kl * min(1.0, (epoch + 1) / self.kl_warmup_epochs)
            return self.w_kl
        if self.framework == "vq_vae":
            return 1.0
        return 0.0

    def _forward(self, batch: dict, epoch: int = 0):
        """Run one forward pass and compute all losses.

        Returns predictions alongside losses so callers can feed them
        directly into metrics without a second forward call.

        :param epoch: Current epoch, used only for the KL warmup schedule.
        :returns: ``(losses, predictions, aux_metrics)`` where ``losses`` is a
            tuple ``(total, l_coords, l_atom, l_res, l_bottleneck)``,
            ``predictions`` is a
            :class:`~RNAcoder.metrics.predictions.Predictions` dataclass
            holding all model outputs on the model device, and ``aux_metrics``
            is the bottleneck's dict of scalars to log (empty for the plain
            autoencoder).
        """
        # Build encoder input — each encoder type gets its own typed
        # container so forward() always has a single argument.
        coords_true        = batch["coords"].to(self.device)
        atom_mask          = batch["atom_mask"].to(self.device)
        atom_types_true    = batch["atom_types"].to(self.device)
        broad_atom_types   = batch["broad_atom_types"]
        if broad_atom_types is not None:
            broad_atom_types = broad_atom_types.to(self.device)
        residue_types_true = batch["residue_types"].to(self.device)

        if residue_types_true.dim() == 1:
            residue_types_true = residue_types_true.unsqueeze(1)

        # Unified encoder: per-sample type id (drives conditioning) and the
        # block-supervision mask (drives which output blocks the loss scores).
        sample_type = batch.get("sample_type")
        if sample_type is not None:
            sample_type = sample_type.to(self.device)
        block_mask = batch.get("block_mask")
        if block_mask is not None:
            block_mask = block_mask.to(self.device)

        # Denoising augmentation corrupts only what the encoder sees; the *_true
        # tensors above stay clean and remain the reconstruction targets.
        denoise = self.denoise and self.model.training

        if self.model.encoder_type in ("painn", "egnn", "equiformerv3"):
            data = batch["graph"].to(self.device)
            if denoise:
                data = denoise_graph(
                    data,
                    frac=self.denoise_frac,
                    sigma=self.denoise_coord_sigma,
                    mask_types=self.denoise_mask_types,
                )

        else:  # transformer
            enc_coords = coords_true
            enc_types  = atom_types_true if self.input_full_atom_type else broad_atom_types
            if denoise:
                enc_coords, enc_types = denoise_dense(
                    coords_true, enc_types, atom_mask,
                    frac=self.denoise_frac,
                    sigma=self.denoise_coord_sigma,
                    mask_types=self.denoise_mask_types,
                )
            data = TransformerInput(
                coords = enc_coords,
                atom_types = enc_types,
                atom_mask = atom_mask,
            )  # already on device — no .to() needed

        model_out, bottleneck_out = self.model(
            data, sample_type=sample_type, return_aux=True
        )

        coords_pred = model_out[0]  # always first output

        if self.model.predict_residue_types:
            _, residue_types_pred, modified_residue_types_pred, atom_types_pred = model_out
            losses = reconstruction_loss_RNATOM37(
                coords_pred=coords_pred,
                coords_true=coords_true,
                atom_types_pred=atom_types_pred,
                atom_types_true=broad_atom_types if self.output_broad_atom_type else atom_types_true,
                broad_residue_types_pred=residue_types_pred,
                modified_residue_types_pred=modified_residue_types_pred,
                residue_types_true=residue_types_true,
                atom_mask=atom_mask,
                focal=self.focal,
                focal_gamma=self.focal_gamma,
                random_atom_mask=self.random_atom_mask,
                use_kabsch=self.use_kabsch,
                block_mask=block_mask,
                **self.loss_weights,
            )
        else:
            _, atom_types_pred = model_out
            residue_types_pred = None
            modified_residue_types_pred = None
            losses = reconstruction_loss_RNATOM37(
                coords_pred=coords_pred,
                coords_true=coords_true,
                atom_types_pred=atom_types_pred,
                atom_types_true=atom_types_true,
                broad_residue_types_pred=None,
                modified_residue_types_pred=None,
                residue_types_true=residue_types_true,
                atom_mask=atom_mask,
                focal=self.focal,
                focal_gamma=self.focal_gamma,
                random_atom_mask=self.random_atom_mask,
                use_kabsch=self.use_kabsch,
                block_mask=block_mask,
                **self.loss_weights,
            )

        # Fold the bottleneck's regularisation term into the total that is
        # backpropagated, early-stopped and checkpointed on.
        total, l_coords, l_atom, l_res = losses
        l_bottleneck = bottleneck_out.loss
        total = total + self._bottleneck_weight(epoch) * l_bottleneck

        predictions = Predictions(
            coords_pred=coords_pred,
            atom_types_pred=atom_types_pred,
            broad_residue_types_pred=(
                residue_types_pred if self.model.predict_residue_types else None
            ),
            modified_residue_types_pred=(
                modified_residue_types_pred if self.model.predict_residue_types else None
            ),
        )
        return (total, l_coords, l_atom, l_res, l_bottleneck), predictions, bottleneck_out.metrics