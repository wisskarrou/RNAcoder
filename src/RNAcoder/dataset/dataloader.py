"""DataLoader factory for ResiduePairDataset."""

from __future__ import annotations

import random

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch_geometric.data import Batch

from RNAcoder.dataset.sampler import build_sampler


def _make_worker_init_fn(base_seed: int):
    def worker_init_fn(worker_id: int) -> None:
        seed = base_seed + worker_id
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
    return worker_init_fn


def _pyg_collate(batch: list[dict]) -> dict:
    """Collate a list of residue-pair dicts."""
    keys = batch[0].keys()
    out = {}
    for k in keys:
        samples = [item[k] for item in batch]
        if samples[0] is None:                       # graph=None (transformer encoder)
            out[k] = None
        elif hasattr(samples[0], "edge_index"):      # PyG Data
            out[k] = Batch.from_data_list(samples)
        elif isinstance(samples[0], torch.Tensor):  # coords, atom_mask, …
            out[k] = torch.stack(samples, dim=0)
        else:                                        # strings, paths, graphs
            out[k] = samples
    return out


def build_dataloader(
    dataset,
    mode: str,
    batch_size: int = 32,
    num_workers: int = 4,
    weighted_sampling: bool = True,
    num_samples: int | None = None,
    seed: int = 42,
    target_epoch_size: int | None = None,
    **loader_kwargs,
) -> DataLoader:
    """Return a DataLoader for *dataset*.

    :param dataset: A :class:`~RNAcoder.dataset.ResiduePairDataset` instance.
    :param mode: One of ``"residues"``, ``"backbone"``, ``"base_pairs"``.
        Forwarded to :func:`~RNAcoder.dataset.sampler.build_sampler`.
    :param batch_size: Samples per batch.
    :param num_workers: Worker processes for data loading.
    :param weighted_sampling: If True, attach the weighted sampler. Applied to
        training, validation, and test splits to keep the class distribution
        consistent across phases.
    :param num_samples: Passed to :func:`~RNAcoder.dataset.sampler.build_sampler`;
        defaults to ``len(dataset)``.
    :param target_epoch_size: Wanted number of samples per epoch. The sampler inverts the
        quota rule to hit it (see :func:`~RNAcoder.dataset.sampler._solve_n_total`), which is
        what ``--epoch_size`` uses; overrides *num_samples* when set.
    :param loader_kwargs: Extra kwargs forwarded to DataLoader.
    :returns: A ready-to-iterate :class:`~torch.utils.data.DataLoader`.
    """
    if mode == "unified_encoder":
        # Unified dataset: interleave the three per-stream stratified samplers.
        from RNAcoder.dataset.unified_sampler import UnifiedSampler
        sampler = UnifiedSampler(
            dataset,
            weighted_sampling=weighted_sampling,
            num_samples=num_samples,
            seed=seed,
        )
        generator = torch.Generator().manual_seed(seed)
        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=_pyg_collate,
            pin_memory=False,
            generator=generator,
            worker_init_fn=_make_worker_init_fn(seed) if num_workers > 0 else None,
            **loader_kwargs,
        )

    use_sampler = (weighted_sampling
                   or (num_samples is not None and num_samples < len(dataset))
                   or target_epoch_size is not None)
    if use_sampler:
        # StratifiedQuotaSampler handles both weighted (ENS/context quotas) and
        # unweighted (guaranteed modified + uniform phase 2) modes.
        sampler = build_sampler(
            dataset, mode=mode,
            num_samples=num_samples,
            weighted_sampling=weighted_sampling,
            seed=seed,
            target_epoch_size=target_epoch_size,
        )
    else:
        sampler = None

    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=num_workers,
        collate_fn=_pyg_collate,
        pin_memory=False,      # pin_memory blocks main thread on copy; only useful with non_blocking=.to(), which we don't use
        generator=generator,
        worker_init_fn=_make_worker_init_fn(seed) if num_workers > 0 else None,
        **loader_kwargs,
    )