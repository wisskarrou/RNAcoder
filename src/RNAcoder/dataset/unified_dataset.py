"""Unified dataset for the joint (residues + base-pair + backbone) autoencoder.

The unified encoder is trained jointly on three sample types, each feeding the
shared equivariant encoder a different atom graph:

- ``residues``   — one residue's atoms (single-residue graph).
- ``base_pairs`` — two residues forming a Leontis-Westhof base pair.
- ``backbone``   — two residues connected along the backbone (B35 edge).

Every ground-truth sample is repacked into a fixed ``(3, 37, ...)`` layout with
three output blocks:

- ``block 0`` — the *self* / left residue          (supervised for all types).
- ``block 1`` — the *base-pair* partner            (supervised for base_pairs).
- ``block 2`` — the *backbone* partner             (supervised for backbone).

A per-sample ``block_mask (3,)`` marks which blocks are supervised so the loss
and metrics can ignore the rest. A per-sample ``sample_type`` int (0=residues,
1=base_pair, 2=backbone) drives the model's sample-type conditioning and the
per-type metric routing.

All three source datasets are expected to be built in the **base-pair frame** so
that block 0 (self) is a single, consistent residue-reconstruction target across
every sample type.

This class is a thin wrapper: it does not touch the ``.pt`` caches. It simply
delegates ``__getitem__`` to the appropriate underlying
:class:`~RNAcoder.dataset.residue_pair_dataset.ResiduePairDataset` and reshapes
the returned tensors.
"""

from __future__ import annotations

from typing import List, Tuple

import torch
from torch.utils.data import Dataset
from bidict import bidict

# Sample type -> integer id used by the model's sample-type embedding and by the
# metric router.
SAMPLE_TYPE_ID = {"residues": 0, "base_pairs": 1, "backbone": 2}

# For each pair type, the destination output-block index of each source block.
#   residues   : source block 0            -> block 0 (self)
#   base_pairs : source blocks (0, 1)      -> blocks (0, 1) (self, bp partner)
#   backbone   : source blocks (0, 1)      -> blocks (0, 2) (self, bb partner)
BLOCK_MAP = {
    "residues":   [0],
    "base_pairs": [0, 1],
    "backbone":   [0, 2],
}

N_BLOCKS = 3
N_RNATOM37 = 37


class UnifiedDataset(Dataset):
    """Concatenate three :class:`ResiduePairDataset` streams into one 3-block dataset.

    :param streams: List of ``(pair_type, dataset)`` tuples, where ``pair_type``
        is one of ``"residues"``, ``"base_pairs"``, ``"backbone"`` and
        ``dataset`` is a (already split) :class:`ResiduePairDataset`.
    """

    def __init__(self, streams: List[Tuple[str, "object"]]):
        assert len(streams) > 0, "UnifiedDataset needs at least one stream"
        self.streams = []
        self.sub_datasets: dict[str, object] = {}
        offset = 0
        for pair_type, dataset in streams:
            assert pair_type in BLOCK_MAP, f"Unsupported pair_type '{pair_type}'"
            size = len(dataset)
            self.streams.append(
                {"pair_type": pair_type, "dataset": dataset,
                 "offset": offset, "size": size}
            )
            self.sub_datasets[pair_type] = dataset
            offset += size
        self._total = offset

        # Global name bidict (unique across streams) so generic dataset code
        # (e.g. embedding export) can address every sample by name.
        names: dict[str, int] = {}
        gidx = 0
        for s in self.streams:
            inv = s["dataset"].all_residue_pairs.inv
            for local_idx in range(s["size"]):
                names[f"{s['pair_type']}::{inv[local_idx]}"] = gidx
                gidx += 1
        self.all_residue_pairs = bidict(names)

    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return self._total

    def _locate(self, gidx: int) -> Tuple[dict, int]:
        """Map a global index to ``(stream, local_index)``."""
        for s in self.streams:
            if gidx < s["offset"] + s["size"]:
                return s, gidx - s["offset"]
        raise IndexError(gidx)

    def __getitem__(self, gidx: int) -> dict:
        if gidx >= self._total:
            raise IndexError(gidx)
        stream, local_idx = self._locate(gidx)
        pair_type = stream["pair_type"]
        item = stream["dataset"][local_idx]

        coords_src = item["coords"]            # (n_src, 37, 3)
        mask_src   = item["atom_mask"]         # (n_src, 37)
        types_src  = item["atom_types"]        # (n_src, 37)
        broad_src  = item["broad_atom_types"]  # (n_src, 37) or None
        res_src    = item["residue_types"].reshape(-1)  # (n_src,)

        coords3 = torch.zeros(N_BLOCKS, N_RNATOM37, 3, dtype=coords_src.dtype)
        mask3   = torch.zeros(N_BLOCKS, N_RNATOM37, dtype=mask_src.dtype)
        types3  = torch.zeros(N_BLOCKS, N_RNATOM37, dtype=types_src.dtype)
        res3    = torch.zeros(N_BLOCKS, dtype=res_src.dtype)
        block_mask = torch.zeros(N_BLOCKS, dtype=torch.bool)
        broad3  = (torch.zeros(N_BLOCKS, N_RNATOM37, dtype=broad_src.dtype)
                   if broad_src is not None else None)

        for src_block, dst_block in enumerate(BLOCK_MAP[pair_type]):
            coords3[dst_block] = coords_src[src_block]
            mask3[dst_block]   = mask_src[src_block]
            types3[dst_block]  = types_src[src_block]
            res3[dst_block]    = res_src[src_block]
            if broad3 is not None:
                broad3[dst_block] = broad_src[src_block]
            block_mask[dst_block] = True

        return {
            "graph_path":       item["graph_path"],
            "coords":           coords3,
            "atom_mask":        mask3,
            "atom_types":       types3,
            "broad_atom_types": broad3,
            "residue_types":    res3,
            "graph":            item["graph"],
            "block_mask":       block_mask,
            "sample_type":      torch.tensor(SAMPLE_TYPE_ID[pair_type], dtype=torch.long),
        }
