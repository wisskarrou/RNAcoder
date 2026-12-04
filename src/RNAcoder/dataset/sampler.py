"""Stratified quota sampler for ResiduePairDataset (in base_pair mode only).

Sampling strategy
-----------------
Modified residues
    Always selected once per epoch (phase 1, guaranteed).

Non modified residues
    Subsampling of frequent base pair families
    Subsampling technique inspired by word2vec 
    Reference: Distributed Representations of Words and Phrases and their Compositionality
    Mikolov et al. NeurIPS 2013. arXiv:1310.4546 
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import threading
import torch
from torch.utils.data import Sampler

# ---- Hyperparameters --------------------------------------------------------

t: float = 1e-2 # Frequency threshold (subsampling of families with frequency above t)

# Extra downsampling multiplier for 'stem' in backbone/residue modes.
# Stems have highly regular Watson-Crick geometry: at equal dataset count they contribute
# far less geometric diversity than non-stem elements. Factor < 1 reduces their quota on
# top of the word2vec frequency penalty. Motivated by the Effective Number of Samples
# concept (Cui et al., CVPR 2019): in repetitive classes, marginal diversity per sample
# is lower, so fewer samples are needed to cover the class geometry.
stem_difficulty_factor: float = 0.5


# ---- Quota computation ------------------------------------------------------

def _compute_lw_quotas(
    class_indices: dict[str, list[int]],
    modified_class_indices: dict[str, list[int]],
    n_total: int
) -> dict[str, int]:
    """Compute per-class draw quotas using Subsampling of frequent base pair families.
    Inspired by subsampling of frequent words introduced in word2vec (Mikolov et al., 2013).

    Discarding probability (from word2vec): 1 - sqrt(t/f_c) (where f_c is the frequency of class c and t a hyperparameter)
    Total number of samples to sample: round(N_c * sqrt(t/f_c))
    Therefore, number of nonmodified base pairs to sample: Quota_c = round(N_c * sqrt(t/f_c)) - N_modified_c
    where f_c = N_c/N_total
    Therefore, Quota_c = round(sqrt(t*N_c*N_total)
    Quota_c = round(sqrt(t*N_c*N_total)) - N_modified_c
    (capped at the total number of nonmodified base pairs N_nonmodified_c)

    :param class_indices: dictionary mapping base pair families labels to the list of the indices of base pairs belonging to that class.
    :param modified_class_indices: dictionary mapping base pair families labels to the list of the indices of base pairs belonging to that class.
    :param n_total: total number of base pairs
    :returns: ``{lw_label: quota}`` — exact number of samples to draw per class.
    """
    # Dictionary of the effectives of residues in each class
    total_eff = {lw: len(idxs) for lw, idxs in class_indices.items()}
    modified_eff = {lw: len(idxs) for lw, idxs in modified_class_indices.items()}
    quotas = {
        lw: min(int(round(math.sqrt(t*total_eff[lw]*n_total))) - modified_eff[lw], total_eff[lw] - modified_eff[lw])
        for lw in total_eff
    }
    return quotas


def _compute_secondary_element_quotas(
    class_indices: dict[str, list[int]],
    modified_class_indices: dict[str, list[int]],
    n_total: int,
) -> dict[str, int]:
    """Compute per-class draw quotas for backbone/residues modes.

    Two-factor strategy:

    1. **Word2vec frequency subsampling** (same formula as :func:`_compute_lw_quotas`):
       ``quota_c = round(sqrt(t * N_c * N_total))``
       Reference: Mikolov et al., NeurIPS 2013. arXiv:1310.4546

    2. **Stem difficulty multiplier**: stems have regular Watson-Crick geometry, so equal
       dataset count brings less geometric diversity than non-stem elements. The base
       word2vec quota is multiplied by ``stem_difficulty_factor`` (< 1) for the ``"stem"``
       class. Motivated by the Effective Number of Samples (Cui et al., CVPR 2019):
       in highly repetitive classes, each additional sample adds less unique information.
       This ensures stems are downsampled more aggressively than a Leontis-Westhof family
       of equal frequency would be.

    Entries with ``secondary_element=None`` must be excluded from *class_indices* before
    calling this function (they are skipped during index construction in
    :func:`build_sampler`).

    :param class_indices: ``{secondary_element: list of dataset indices}`` (None excluded).
    :param modified_class_indices: same, restricted to modified residues.
    :param n_total: total number of samples used as normaliser in the word2vec formula.
    :returns: ``{secondary_element: quota}``
    """
    total_eff    = {se: len(idxs) for se, idxs in class_indices.items()}
    modified_eff = {se: len(idxs) for se, idxs in modified_class_indices.items()}

    quotas = {}
    for se in total_eff:
        base_quota = int(round(math.sqrt(t * total_eff[se] * n_total)))
        if se == "stem":
            base_quota = int(round(stem_difficulty_factor * base_quota))
        n_mod  = modified_eff.get(se, 0)
        quota  = min(base_quota - n_mod, total_eff[se] - n_mod)
        quotas[se] = max(quota, 0)

    return quotas


# ---- Sampler ----------------------------------------------------------------

class StratifiedQuotaSampler(Sampler):
    """Two-phase stratified sampler with exact per-class quotas.
 
    Phase 1 — guaranteed: all modified indices, shuffled.
    Phase 2 — stratified: for each class, draw exactly ``quota_c`` indices
    uniformly at random without replacement via ``torch.randperm``.
    All drawn indices are then globally shuffled before yielding.
 
    :param class_indices: ``{class_label: tensor_of_dataset_indices}``.
    :param quotas: ``{class_label: n_to_draw}`` — must be ≤ class size.
        Ignored when ``uniform_phase2=True``.
    :param modified_indices: Dataset indices of modified samples (phase 1).
    :param num_samples: Total indices yielded per epoch.
    :param uniform_phase2: If True, phase 2 draws uniformly from all non-modified
        indices instead of using per-class quotas. Used for backbone/residues
        with ``weighted_sampling=False``.
    """
 
    def __init__(
        self,
        class_indices: dict[str, torch.Tensor],
        quotas: dict[str, int],
        modified_indices: list[int],
        num_samples: int,
        uniform_phase2: bool = False,
        seed: int = 0,
    ):
        super().__init__()
        self.class_indices    = class_indices
        self.quotas           = quotas
        self.modified_indices = torch.tensor(modified_indices, dtype=torch.long)
        self.num_samples      = num_samples
        self.uniform_phase2   = uniform_phase2
        # Dedicated RNG: seeded once, never reset — advances monotonically across
        # epochs. Using the global CPU generator inside a daemon thread is unsafe
        # when training on CUDA: the CPU RNG never advances during forward passes,
        # so every prefetch thread would fork the same state and produce the same
        # permutation every epoch.
        self._rng = torch.Generator()
        self._rng.manual_seed(seed)
        # Flat pool of all non-modified indices — used when uniform_phase2=True
        if uniform_phase2:
            all_nonmod = torch.cat(list(class_indices.values()))
            self._nonmod_pool = all_nonmod[torch.randperm(len(all_nonmod), generator=self._rng)]
        else:
            self._nonmod_pool = None
        self._prefetch_indices: list[int] | None = None
        self._prefetch_thread: threading.Thread | None = None
        # Pre-compute the first epoch's indices immediately in background
        self._start_prefetch()
 
    def _compute_indices(self) -> list[int]:
        """Build the full shuffled index list for one epoch."""
        # Phase 1: all modified indices, shuffled
        perm       = torch.randperm(len(self.modified_indices), generator=self._rng)
        guaranteed = self.modified_indices[perm].tolist()

        n_phase2 = self.num_samples - len(guaranteed)

        if self.uniform_phase2:
            # Phase 2: uniform random draw from all non-modified, no class weighting
            pool  = self._nonmod_pool
            drawn = pool[torch.randperm(len(pool), generator=self._rng)[:n_phase2]]
            phase2_list = drawn.tolist()
        else:
            # Phase 2: per-class quota draw
            phase2 = []
            for cls, indices in self.class_indices.items():
                quota = self.quotas.get(cls, 0)
                if quota <= 0:
                    continue
                drawn = indices[torch.randperm(len(indices), generator=self._rng)[:quota]]
                phase2.append(drawn)
            if phase2:
                phase2_list = torch.cat(phase2).tolist()
            else:
                phase2_list = []

        # Globally shuffle phase 1 and phase 2 together so modified residues are
        # not always clustered at the front of every epoch.
        combined = guaranteed + phase2_list
        perm = torch.randperm(len(combined), generator=self._rng)
        return torch.tensor(combined, dtype=torch.long)[perm].tolist()
 
    def _start_prefetch(self) -> None:
        """Launch background thread to prepare next epoch's indices."""
        def _run():
            self._prefetch_indices = self._compute_indices()
        self._prefetch_thread = threading.Thread(target=_run, daemon=True)
        self._prefetch_thread.start()
 
    def __iter__(self):
        # Wait for prefetch to finish (should already be done)
        if self._prefetch_thread is not None:
            self._prefetch_thread.join()
        indices = self._prefetch_indices
        # Start prefetching next epoch's indices while GPU trains on current
        self._start_prefetch()
        yield from indices
 
    def __len__(self) -> int:
        return self.num_samples


# ---- Builder ----------------------------------------------------------------

_SAMPLING_INDEX_CACHE: dict[str, dict] = {}


def _load_sampling_index(path: Path) -> dict:
    """Parse ``sampling_index.json`` once per path, then serve it from memory.

    :class:`~RNAcoder.training.trainer.Trainer` builds three dataloaders (train, val, test)
    from the same dataset folder, and each one calls :func:`build_sampler`. Re-parsing the
    file each time costs real startup minutes on the nucleotide-pair datasets, whose index is
    ~0.9 GB of JSON. The parsed object is read-only here, so one copy is shared.

    :param path: Path to the dataset's sampling_index.json.
    :returns: The parsed index.
    """
    key = str(path.resolve())
    if key not in _SAMPLING_INDEX_CACHE:
        with open(path) as f:
            _SAMPLING_INDEX_CACHE[key] = json.load(f)
    return _SAMPLING_INDEX_CACHE[key]


def _compute_quotas(
    class_indices_raw: dict[str, list[int]],
    modified_class_indices_raw: dict[str, list[int]],
    mode: str,
    uniform_phase2: bool,
    n_total: int,
    n_mod: int,
) -> tuple[dict[str, int], int]:
    """Per-class quotas and the resulting phase-2 size for one value of *n_total*.

    Single source of truth for the quota dispatch, so :func:`_solve_n_total` searches over
    exactly the computation :func:`build_sampler` will then perform.

    :returns: ``(quotas, actual_n_phase2)``.
    """
    if uniform_phase2:
        quotas = {cls: 0 for cls in class_indices_raw}  # unused
        actual_n_phase2 = min(n_total - n_mod, sum(len(v) for v in class_indices_raw.values()))
    elif mode == "base_pairs":
        quotas = _compute_lw_quotas(class_indices_raw, modified_class_indices_raw, n_total)
        actual_n_phase2 = sum(quotas.values())
    else:
        quotas = _compute_secondary_element_quotas(class_indices_raw, modified_class_indices_raw, n_total)
        actual_n_phase2 = sum(quotas.values())
    return quotas, actual_n_phase2


def _solve_n_total(
    class_indices_raw: dict[str, list[int]],
    modified_class_indices_raw: dict[str, list[int]],
    mode: str,
    uniform_phase2: bool,
    n_mod: int,
    target_epoch_size: int,
) -> int:
    """Smallest ``n_total`` whose epoch is at least *target_epoch_size*.

    ``n_total`` is not the number of samples an epoch yields: it is the normaliser in the
    word2vec quota rule ``quota_c = min(round(sqrt(t * N_c * n_total)), N_c) - mod_c``, so the
    epoch it produces is ``sum_c min(round(sqrt(t * N_c * n_total)), N_c)`` -- a sum over
    classes that, with many classes, exceeds ``n_total`` itself (a factor ~1.5 on the
    75-class nucleotide-pair datasets). That makes the value impossible to set by hand and is
    why ``--epoch_size`` asks for the epoch and inverts the relation here. The function is
    monotone non-decreasing in ``n_total``, so a bisection is exact.

    :param target_epoch_size: Wanted number of samples per epoch.
    :returns: The ``n_total`` to hand the quota computation.
    :raises ValueError: if the target is below the guaranteed (modified) floor or above what
        the split can supply even with every class drawn whole.
    """
    def epoch(n_total: int) -> int:
        return n_mod + _compute_quotas(
            class_indices_raw, modified_class_indices_raw, mode, uniform_phase2, n_total, n_mod
        )[1]

    class_total = sum(len(v) for v in class_indices_raw.values())
    if target_epoch_size < n_mod:
        raise ValueError(
            f"--epoch_size {target_epoch_size} is below the {n_mod} modified-residue samples "
            f"phase 1 draws unconditionally; an epoch cannot be smaller than that."
        )
    # Every class saturates once n_total >= max(N_c)/t, so this bounds the search.
    hi = max(int(math.ceil(max((len(v) for v in class_indices_raw.values()), default=1) / t)),
             target_epoch_size, n_mod + 1)
    if epoch(hi) < target_epoch_size:
        raise ValueError(
            f"--epoch_size {target_epoch_size} exceeds what this split can supply "
            f"({epoch(hi)} with every class drawn whole, {class_total} samples available)."
        )
    lo = n_mod + 1
    while lo < hi:
        mid = (lo + hi) // 2
        if epoch(mid) < target_epoch_size:
            lo = mid + 1
        else:
            hi = mid
    return lo


def build_sampler(
    dataset,
    mode: str,
    num_samples: int | None = None,
    weighted_sampling: bool = True,
    seed: int = 0,
    target_epoch_size: int | None = None,
) -> StratifiedQuotaSampler:
    """Build a :class:`StratifiedQuotaSampler` for *dataset*.

    Reads ``sampling_index.json`` once to partition indices into per-class
    lists, then computes exact draw quotas.

    :param dataset: A :class:`~RNAcoder.dataset.ResiduePairDataset` instance.
    :param mode: One of ``"residues"``, ``"backbone"``, ``"base_pairs"``.
    :returns: A ready-to-use :class:`StratifiedQuotaSampler`.
    """
    assert mode in ("residues", "backbone", "base_pairs"), (
        f"Unsupported mode '{mode}'."
    )

    sampling_index_path = Path(dataset.residue_pair_dataset_path) / "sampling_index.json"
    sampling_index = _load_sampling_index(sampling_index_path)

    class_key = "LW" if mode == "base_pairs" else "secondary_element"

    modified_indices:              list[int]        = []
    class_indices_raw: dict[str, list[int]]         = defaultdict(list)
    modified_class_indices_raw: dict[str, list[int]]         = defaultdict(list)

    for idx, name in dataset.all_residue_pairs.inv.items():
        entry = sampling_index[name]
        is_mod = entry["is_modified"]

        if is_mod:
            modified_indices.append(idx)

        # nucleotide_pairs data (trained via mode="base_pairs") may carry a "sample_class" field that
        # overrides "LW" for entries where LW == "": either a real FR3D
        # interaction type the original rnaglib graph never annotated (e.g.
        # BPh/BR), or a "geom_cluster_<k>" label from unsupervised geometric
        # clustering of the remaining, genuinely unannotated pairs (see
        # analyze_nucleotide_pair_clustering.py). Datasets without this field
        # (base_pairs/backbone/residues) are unaffected — falls back to LW.
        bp_family = entry.get("sample_class", entry.get("LW")) if class_key == "LW" else entry.get(class_key)
        if bp_family is None:
            # secondary_element=None (rare, ~0.1 %): exclude from class partitions but
            # still count modified ones in phase-1 (guaranteed) above.
            continue

        class_indices_raw[bp_family].append(idx)
        if is_mod:
            modified_class_indices_raw[bp_family].append(idx)
    
    for bp_family in class_indices_raw.keys():
        if bp_family not in modified_class_indices_raw.keys():
            modified_class_indices_raw[bp_family] = []

    # Convert to tensors for efficient randperm indexing
    class_indices = {
        bp_family: torch.tensor(idxs, dtype=torch.long)
        for bp_family, idxs in class_indices_raw.items()
    }
    modified_class_indices = {
        bp_family: torch.tensor(idxs, dtype=torch.long)
        for bp_family, idxs in modified_class_indices_raw.items()
    }

    n_mod     = len(modified_indices)
    uniform_phase2 = (mode != "base_pairs") and (not weighted_sampling)

    if target_epoch_size is not None:
        n_total = _solve_n_total(class_indices_raw, modified_class_indices_raw,
                                 mode, uniform_phase2, n_mod, target_epoch_size)
        achieved = n_mod + _compute_quotas(
            class_indices_raw, modified_class_indices_raw, mode, uniform_phase2, n_total, n_mod
        )[1]
        # The epoch size is quantised -- it steps by more than 1 as n_total grows -- so an
        # exact target is not always reachable and the solve lands on the smallest value at or
        # above it. Report what was actually achieved rather than what was asked for.
        print(f"  --epoch_size {target_epoch_size:,} -> quota normaliser n_total={n_total:,}, "
              f"epoch = {achieved:,} samples"
              + (f" (+{achieved - target_epoch_size}, exact target unreachable)"
                 if achieved != target_epoch_size else " (exact)")
              + f"; split holds {len(dataset):,}")
    else:
        n_total = num_samples or len(dataset)

    if n_mod > n_total:
        raise ValueError(
            f"Number of modified residues ({n_mod}) exceeds num_samples ({n_total})."
        )

    quotas, actual_n_phase2 = _compute_quotas(
        class_indices_raw, modified_class_indices_raw, mode, uniform_phase2, n_total, n_mod
    )

    if not uniform_phase2:
        _print_class_summary(class_indices_raw, modified_class_indices, quotas, mode)

    return StratifiedQuotaSampler(
        class_indices=class_indices,
        quotas=quotas,
        modified_indices=modified_indices,
        num_samples=n_mod + actual_n_phase2,
        uniform_phase2=uniform_phase2,
        seed=seed,
    )


def _print_class_summary(
    class_indices_raw: dict[str, list[int]],
    modified_class_indices: dict[str, int],
    quotas: dict[str, int],
    mode: str,
) -> None:
    """Print class counts and quotas at sampler construction time."""
    label = "LW/sample_class" if mode == "base_pairs" else "context"
    print(f"\n{'─'*58}")
    print(f"  Stratified quota sampler ({mode} mode)  |  key: {label}")
    print(f"{'─'*58}")
    print(f"  {'Class':<10} {'n_total':>10}  {'quota':>10} {'modified':>10} {'ratio':>7}")
    print(f"  {'':─<10} {'':─>10}  {'':─>10}  {'':─>7}")
    for bp_family, idxs in sorted(class_indices_raw.items(), key=lambda x: -len(x[1])):
        n = len(idxs)
        q = quotas[bp_family]
        m = len(modified_class_indices[bp_family])
        print(f"  {bp_family:<10} {n:>10,}  {q:>10,} {m:>10} {(q+m)/n:>6.1%}")
    print(f"{'─'*58}")
    print(f"  {'TOTAL phase 2':<10} {sum(len(v) for v in class_indices_raw.values()):>10,}  "
          f"{sum(quotas.values()):>10,}")
    print(f"{'─'*58}\n")