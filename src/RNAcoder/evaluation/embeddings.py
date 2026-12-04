"""Encode datasets to latent embeddings and save them to disk.

Covers three embedding sources:

- Test-set embeddings (from ``checkpoints/<mode>/<model_name>/splits.txt``),
  used as the primary source for visualization and benchmarking.
- GNN-tasks embeddings (complete RNAs from rna_site + rna_prot task RNAs).
- Ribosome embeddings (base_pairs mode only, used for isostericity evolution).

The latter two share an identical streaming encode-and-save loop, factored
into ``_encode_dataset_streaming`` (one ``.pt`` per RNA). ``_encode_dataset_to_consolidated``
runs the same loop but merges results directly into a single ``consolidated_<mode>.pt``,
skipping the per-RNA files entirely.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from RNAcoder.dataset import ResiduePairDataset, _pyg_collate
from RNAcoder.models.encoders import TransformerInput


def _encode_batch(model, enc_input) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Encode one batch, returning ``(z, codes)`` on CPU.

    ``codes`` holds the discrete code indices ``(B, n_codebooks)`` for a
    ``framework="vq_vae"`` checkpoint and is ``None`` for every other framework
    (and for checkpoints saved before ``--framework`` existed).
    """
    if hasattr(model, "encode_with_codes"):
        z, codes = model.encode_with_codes(enc_input)
        return z.cpu(), (codes.cpu() if codes is not None else None)
    return model.encode(enc_input).cpu(), None


def _load_test_rna_names_from_splits(splits_path: Path) -> list[str]:
    """Return RNA names from the [test] section of splits.txt."""
    result = []
    in_test = False
    for line in splits_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            in_test = (line == "[test]")
        elif in_test:
            result.append(line)
    return result


@torch.no_grad()
def _compute_and_save_test_embeddings(
    args,
    dataset: ResiduePairDataset,
    model,
    device: torch.device,
    test_embeddings_dir: Path,
    emb_mode: str | None = None,
) -> bool:
    """Compute test-set embeddings from splits.txt and save to *test_embeddings_dir*.

    Returns True on success, False if splits.txt is missing or has no test RNAs.

    *emb_mode* names the per-RNA output file (``<emb_mode>.pt``) and defaults to
    ``args.mode``. Pass it explicitly for the unified encoder, where the
    checkpoint (``args.mode`` = ``unified_encoder``) drives the splits path but
    the per-aspect embedding file must be named after the aspect being
    evaluated (e.g. ``base_pairs.pt``).
    """
    emb_mode = emb_mode if emb_mode is not None else args.mode
    splits_path = Path("checkpoints") / args.mode / args.model_name / "splits.txt"
    if not splits_path.exists():
        print(f"[Test embeddings] splits.txt not found at {splits_path} — skipping")
        return False

    test_rna_names = set(_load_test_rna_names_from_splits(splits_path))
    if not test_rna_names:
        print("[Test embeddings] No [test] section found in splits.txt")
        return False

    test_names = [n for n in dataset.all_residue_pairs.keys()
                  if n.split(".")[0] in test_rna_names]
    if not test_names:
        print("[Test embeddings] No test samples found in dataset")
        return False

    if args.debug:
        test_names = test_names[:20]
        print(f"[Test embeddings][DEBUG] Truncated to {len(test_names)} samples")

    print(f"[Test embeddings] Computing for {len(test_names)} samples …")

    ids    = [dataset.all_residue_pairs[n] for n in test_names]
    subset = dataset.subset(list_of_ids=ids)
    if getattr(model, "backbone_only", False):
        # This checkpoint was trained with --backbone_only: restrict every sample to
        # the same 11 RNATOM37 positions (sugar-phosphate backbone + glycosidic-bond
        # atom) so the encoder input here matches what it saw during training.
        subset.backbone_only = True
    loader = DataLoader(
        subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        persistent_workers=(args.num_workers > 0),
        collate_fn=_pyg_collate,
    )

    name_iter = iter(test_names)
    embeddings_by_rna: dict[str, dict[str, torch.Tensor]] = {}
    codes_by_rna: dict[str, dict[str, torch.Tensor]] = {}

    for batch in tqdm(loader, desc="[Test embeddings] Encoding"):
        B = batch["coords"].shape[0]
        batch_names = [next(name_iter) for _ in range(B)]

        coords_true     = batch["coords"].to(device)
        atom_mask       = batch["atom_mask"].to(device)
        atom_types_true = batch["atom_types"].to(device)

        if model.encoder_type in ("painn", "egnn", "equiformerv3"):
            enc_input = batch["graph"].to(device)
        else:
            enc_input = TransformerInput(
                coords=coords_true,
                atom_types=atom_types_true,
                atom_mask=atom_mask,
            )

        z, codes = _encode_batch(model, enc_input)

        for i, pair_name in enumerate(batch_names):
            rna_name = pair_name.split(".")[0]
            embeddings_by_rna.setdefault(rna_name, {})[pair_name] = z[i]
            if codes is not None:
                codes_by_rna.setdefault(rna_name, {})[pair_name] = codes[i]

    test_embeddings_dir.mkdir(parents=True, exist_ok=True)
    for rna_name, emb_dict in embeddings_by_rna.items():
        out_dir = test_embeddings_dir / rna_name
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(emb_dict, out_dir / f"{emb_mode}.pt")
        # VQ-VAE only: discrete codes alongside the quantised vectors.
        if rna_name in codes_by_rna:
            torch.save(codes_by_rna[rna_name], out_dir / f"{emb_mode}_codes.pt")

    print(f"[Test embeddings] Saved to {test_embeddings_dir} ({len(test_names)} samples)")
    return True


@torch.no_grad()
def _encode_dataset_streaming(
    dataset: ResiduePairDataset,
    output_dir: Path,
    args,
    model,
    device: torch.device,
    desc: str,
    mode: str | None = None,
) -> int:
    """Encode every pair in *dataset* and save per-RNA embedding dicts under
    *output_dir*, writing each RNA's ``.pt`` as soon as all its pairs have
    been processed — so memory is bounded regardless of dataset size.

    RNAs whose output ``.pt`` already exists are skipped unless
    ``args.recompute`` is set. Returns the number of RNAs written.

    *mode* names the per-RNA output file (``<mode>.pt``) and defaults to
    ``args.mode``; pass it explicitly when encoding a companion dataset
    whose pair type differs from ``args.mode`` (e.g. encoding the backbone
    companion dataset while ``args.mode == "base_pairs"``).

    Shared by the GNN-tasks and ribosome encoding passes.
    """
    mode = mode if mode is not None else args.mode
    all_names = list(dataset.all_residue_pairs.keys())
    if args.debug:
        all_names = all_names[:20]

    if not args.recompute:
        skip_rna_set: set[str] = {
            n.split(".")[0] for n in all_names
            if (output_dir / n.split(".")[0] / f"{mode}.pt").exists()
        }
        names_to_encode = [n for n in all_names if n.split(".")[0] not in skip_rna_set]
        if skip_rna_set:
            print(
                f"[{desc}] {len(skip_rna_set)} RNA(s) already encoded — "
                f"encoding {len(names_to_encode)} of {len(all_names)} pairs."
            )
    else:
        names_to_encode = all_names

    if not names_to_encode:
        print(f"[{desc}] All embeddings already exist in {output_dir} — skipping.")
        return 0

    pair_count: dict[str, int]                      = Counter(n.split(".")[0] for n in names_to_encode)
    pair_processed: dict[str, int]                   = defaultdict(int)
    written: set[str]                                = set()
    emb_by_rna: dict[str, dict[str, torch.Tensor]]   = defaultdict(dict)
    codes_by_rna: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)

    ids    = [dataset.all_residue_pairs[n] for n in names_to_encode]
    subset = dataset.subset(list_of_ids=ids)
    if getattr(model, "backbone_only", False):
        # See _compute_and_save_test_embeddings — keep the encoder's input
        # consistent with a checkpoint trained under --backbone_only.
        subset.backbone_only = True
    loader = DataLoader(
        subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        persistent_workers=(args.num_workers > 0),
        collate_fn=_pyg_collate,
    )
    name_iter = iter(names_to_encode)
    for batch in tqdm(loader, desc=f"[{desc}] Encoding"):
        B               = batch["coords"].shape[0]
        batch_names     = [next(name_iter) for _ in range(B)]
        coords_true     = batch["coords"].to(device)
        atom_mask       = batch["atom_mask"].to(device)
        atom_types_true = batch["atom_types"].to(device)
        if model.encoder_type in ("painn", "egnn", "equiformerv3"):
            enc_input = batch["graph"].to(device)
        else:
            enc_input = TransformerInput(coords=coords_true, atom_types=atom_types_true, atom_mask=atom_mask)
        z_cpu, codes_cpu = _encode_batch(model, enc_input)
        for i, pair_name in enumerate(batch_names):
            rna_name = pair_name.split(".")[0]
            emb_by_rna[rna_name][pair_name] = z_cpu[i]
            if codes_cpu is not None:
                codes_by_rna[rna_name][pair_name] = codes_cpu[i]
            pair_processed[rna_name] += 1
            if (pair_processed[rna_name] == pair_count.get(rna_name, 0)
                    and rna_name not in written):
                out = output_dir / rna_name
                out.mkdir(parents=True, exist_ok=True)
                torch.save(emb_by_rna[rna_name], out / f"{mode}.pt")
                # VQ-VAE only: discrete codes alongside the quantised vectors.
                if rna_name in codes_by_rna:
                    torch.save(codes_by_rna.pop(rna_name), out / f"{mode}_codes.pt")
                written.add(rna_name)
                del emb_by_rna[rna_name]

    print(f"[{desc}] Embeddings written to {output_dir} ({len(written)} RNA(s)).")
    return len(written)


@torch.no_grad()
def _encode_dataset_to_consolidated(
    dataset: ResiduePairDataset,
    output_dir: Path,
    args,
    model,
    device: torch.device,
    desc: str,
    mode: str | None = None,
    flush_every: int = 50,
) -> int:
    """Encode every pair in *dataset* and merge each RNA's embeddings directly
    into a single ``consolidated_<mode>.pt`` file under *output_dir*, instead of
    writing one ``.pt`` per RNA (as ``_encode_dataset_streaming`` does) that a
    separate ``consolidate_gnn_tokens.py`` pass would later have to merge.

    ``consolidated_<mode>.pt`` holds ``{rna_name: {pair_name: z_tensor}}`` --
    the same format ``consolidate_gnn_tokens.py`` produces, and the format
    ``RNAcoderGraphRepresentation._load_consolidated_tokens`` reads.

    RNAs already present in an existing consolidated file are skipped unless
    ``args.recompute`` is set. The merged dict is flushed to disk every
    *flush_every* newly-encoded RNAs (and once more at the end), so a crash
    mid-run doesn't lose everything already encoded. Returns the number of
    RNAs newly written.
    """
    mode = mode if mode is not None else args.mode
    consolidated_path = output_dir / f"consolidated_{mode}.pt"
    # VQ-VAE only: same layout, holding code indices instead of vectors.
    consolidated_codes_path = output_dir / f"consolidated_{mode}_codes.pt"

    merged: dict[str, dict[str, torch.Tensor]] = {}
    if consolidated_path.exists() and not args.recompute:
        merged = torch.load(consolidated_path, weights_only=True)
    merged_codes: dict[str, dict[str, torch.Tensor]] = {}
    if consolidated_codes_path.exists() and not args.recompute:
        merged_codes = torch.load(consolidated_codes_path, weights_only=True)

    all_names = list(dataset.all_residue_pairs.keys())
    if args.debug:
        all_names = all_names[:20]

    skip_rna_set = set(merged.keys())
    names_to_encode = [n for n in all_names if n.split(".")[0] not in skip_rna_set]
    if skip_rna_set:
        print(
            f"[{desc}] {len(skip_rna_set)} RNA(s) already in {consolidated_path.name} — "
            f"encoding {len(names_to_encode)} of {len(all_names)} pairs."
        )

    if not names_to_encode:
        print(f"[{desc}] All embeddings already in {consolidated_path} — skipping.")
        return 0

    pair_count: dict[str, int]                    = Counter(n.split(".")[0] for n in names_to_encode)
    pair_processed: dict[str, int]                 = defaultdict(int)
    written: set[str]                              = set()
    emb_by_rna: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
    codes_by_rna: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)

    ids    = [dataset.all_residue_pairs[n] for n in names_to_encode]
    subset = dataset.subset(list_of_ids=ids)
    if getattr(model, "backbone_only", False):
        # See _compute_and_save_test_embeddings — keep the encoder's input
        # consistent with a checkpoint trained under --backbone_only.
        subset.backbone_only = True
    loader = DataLoader(
        subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        persistent_workers=(args.num_workers > 0),
        collate_fn=_pyg_collate,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    name_iter = iter(names_to_encode)
    for batch in tqdm(loader, desc=f"[{desc}] Encoding"):
        B               = batch["coords"].shape[0]
        batch_names     = [next(name_iter) for _ in range(B)]
        coords_true     = batch["coords"].to(device)
        atom_mask       = batch["atom_mask"].to(device)
        atom_types_true = batch["atom_types"].to(device)
        if model.encoder_type in ("painn", "egnn", "equiformerv3"):
            enc_input = batch["graph"].to(device)
        else:
            enc_input = TransformerInput(coords=coords_true, atom_types=atom_types_true, atom_mask=atom_mask)
        z_cpu, codes_cpu = _encode_batch(model, enc_input)
        for i, pair_name in enumerate(batch_names):
            rna_name = pair_name.split(".")[0]
            emb_by_rna[rna_name][pair_name] = z_cpu[i]
            if codes_cpu is not None:
                codes_by_rna[rna_name][pair_name] = codes_cpu[i]
            pair_processed[rna_name] += 1
            if (pair_processed[rna_name] == pair_count.get(rna_name, 0)
                    and rna_name not in written):
                merged[rna_name] = emb_by_rna.pop(rna_name)
                if rna_name in codes_by_rna:
                    merged_codes[rna_name] = codes_by_rna.pop(rna_name)
                written.add(rna_name)
                if len(written) % flush_every == 0:
                    torch.save(merged, consolidated_path)
                    if merged_codes:
                        torch.save(merged_codes, consolidated_codes_path)

    torch.save(merged, consolidated_path)
    if merged_codes:
        torch.save(merged_codes, consolidated_codes_path)
    print(f"[{desc}] {len(written)} RNA(s) merged into {consolidated_path} ({len(merged)} total).")
    return len(written)


def _load_names_from_embeddings_dir(emb_dir: Path, mode: str) -> list[str]:
    """Return all sample names stored in an embeddings directory.

    Each RNA sub-folder contains ``<mode>.pt``, which is a dict mapping
    ``pair_name → z_tensor``.  Names are returned in sorted order for
    reproducibility.
    """
    names: list[str] = []
    for rna_dir in sorted(emb_dir.iterdir()):
        if not rna_dir.is_dir():
            continue
        emb_file = rna_dir / f"{mode}.pt"
        if not emb_file.exists():
            continue
        emb_dict = torch.load(emb_file, map_location="cpu", weights_only=True)
        names.extend(sorted(emb_dict.keys()))
    return names
