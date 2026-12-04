"""Sampler for the unified (residues + base-pair + backbone) dataset.

Reuses each stream's :class:`~RNAcoder.dataset.sampler.StratifiedQuotaSampler`
(so every type keeps its own modified-guarantee + word2vec/context balancing),
then interleaves the three streams according to ``type_balance``:

- ``"equal"``        — same number of samples drawn per type each epoch.
- ``"proportional"`` — per-type counts proportional to each stream's natural
                       stratified quota.
- ``"concat"``       — every stream's full stratified draw, concatenated.

Local per-stream indices are offset to the unified dataset's global index space
and globally shuffled before yielding.
"""

from __future__ import annotations

import torch
from torch.utils.data import Sampler

from RNAcoder.dataset.sampler import build_sampler


class UnifiedSampler(Sampler):
    """Interleave the per-stream stratified samplers of a :class:`UnifiedDataset`.

    :param unified_dataset: A :class:`~RNAcoder.dataset.unified_dataset.UnifiedDataset`.
    :param weighted_sampling: Forwarded to each stream's ``build_sampler``.
    :param num_samples: Total samples per epoch. ``None`` uses natural per-stream
        quotas (for ``"equal"``, the minimum across streams).
    :param type_balance: ``"equal"`` (default), ``"proportional"`` or ``"concat"``.
    :param seed: Base RNG seed.
    """

    def __init__(
        self,
        unified_dataset,
        weighted_sampling: bool = True,
        num_samples: int | None = None,
        type_balance: str = "equal",
        seed: int = 0,
    ):
        super().__init__()
        assert type_balance in ("equal", "proportional", "concat"), (
            f"Unsupported type_balance '{type_balance}'."
        )
        self.streams = unified_dataset.streams
        self.type_balance = type_balance
        self._rng = torch.Generator()
        self._rng.manual_seed(seed)

        self.sub_samplers = []
        self.offsets = []
        for i, s in enumerate(self.streams):
            mode = s["pair_type"]
            self.sub_samplers.append(
                build_sampler(
                    s["dataset"], mode=mode,
                    num_samples=None, weighted_sampling=weighted_sampling,
                    seed=seed + i + 1,
                )
            )
            self.offsets.append(s["offset"])

        lens = [len(ss) for ss in self.sub_samplers]
        n_streams = len(self.sub_samplers)

        if type_balance == "equal":
            T = (num_samples // n_streams) if num_samples is not None else min(lens)
            self.targets = [T] * n_streams
        elif type_balance == "proportional":
            if num_samples is not None:
                total = sum(lens) or 1
                self.targets = [max(1, round(num_samples * l / total)) for l in lens]
            else:
                self.targets = list(lens)
        else:  # concat
            self.targets = list(lens)

        self._length = sum(self.targets)

    def __len__(self) -> int:
        return self._length

    def __iter__(self):
        chunks = []
        for ss, off, tgt in zip(self.sub_samplers, self.offsets, self.targets):
            local = torch.tensor(list(iter(ss)), dtype=torch.long)
            n = local.numel()
            if n == 0 or tgt <= 0:
                continue
            if tgt <= n:
                sel = local[torch.randperm(n, generator=self._rng)[:tgt]]
            else:
                # Draw the remainder with replacement to hit the target count.
                extra = local[torch.randint(n, (tgt - n,), generator=self._rng)]
                sel = torch.cat([local, extra])
            chunks.append(sel + off)

        if not chunks:
            return
        combined = torch.cat(chunks)
        perm = torch.randperm(combined.numel(), generator=self._rng)
        yield from combined[perm].tolist()
