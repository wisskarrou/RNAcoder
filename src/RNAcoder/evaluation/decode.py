"""Decode cached latent vectors back to structures and write CIFs.

The encoder is never called here — ``z`` is read from the embeddings already
saved to disk (by ``embeddings.py``), so this is purely a decoder pass for
the benchmark + UMAP-display sample set.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from RNAcoder.dataset import _pyg_collate
from RNAcoder.score_reconstructions import _write_cif_for_pt


@torch.no_grad()
def _decode_and_write_cifs(
    args,
    dataset,
    model,
    device: torch.device,
    z_from_disk: dict[str, torch.Tensor],
    decode_set: set[str],
    output_dir: Path,
    cif_output_dir: Path,
    sample_type_id: int | None = None,
    block_indices: list[int] | None = None,
) -> list[str]:
    """Decode the requested pair names from z already on disk (no encoder
    call), save reconstruction ``.pt`` bundles, and write CIFs for any that
    don't exist yet.

    Skips pairs whose CIF already exists (resume support). Returns the list
    of pair names that were actually decoded in this call.

    *sample_type_id* / *block_indices* are only used for the unified encoder,
    whose decoder emits a fixed 3-block output (0=self, 1=base-pair partner,
    2=backbone partner) conditioned on a sample-type embedding. When set,
    ``sample_type_id`` (0=residue, 1=base_pair, 2=backbone) is added to z via
    ``model.sample_type_emb`` before decoding, and only ``block_indices`` of
    the 3 predicted blocks are kept so the reconstruction matches the aspect's
    ground-truth residues. Both are ``None`` for mode-specific decoders, whose
    output already has exactly the aspect's residues.
    """
    decode_names = [
        n for n in decode_set
        if n in z_from_disk and n in dataset.all_residue_pairs
    ]

    # Skip pairs whose CIF already exists on disk — no need to re-decode them.
    _cif_already_done = [
        n for n in decode_names
        if (cif_output_dir / n.split(".")[0] / f"{n}.cif").exists()
    ]
    if _cif_already_done:
        print(
            f"[Resume] {len(_cif_already_done)} pair(s) already have CIFs in "
            f"{cif_output_dir} — skipping their decode."
        )
        _cif_done_set = set(_cif_already_done)
        decode_names = [n for n in decode_names if n not in _cif_done_set]

    if decode_names:
        output_dir.mkdir(parents=True, exist_ok=True)
        cif_output_dir.mkdir(parents=True, exist_ok=True)

        _dec_ids     = [dataset.all_residue_pairs[n] for n in decode_names]
        decode_subset = dataset.subset(list_of_ids=_dec_ids)
        decode_names_ordered = decode_names

        decode_loader = DataLoader(
            decode_subset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            persistent_workers=(args.num_workers > 0),
            collate_fn=_pyg_collate,
        )

        def _save_one(pair_name, out_path, i_coords_pred, i_at_pred_idx, i_res_types_pred,
                      i_coords_true, i_atom_types_true, i_residue_types_true, i_atom_mask):
            if args.skip_existing and out_path.exists():
                return
            out_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "pair_name":          pair_name,
                "residue_names":      pair_name.split("_"),
                "coords_pred":        i_coords_pred,
                "atom_types_pred":    i_at_pred_idx,
                "residue_types_pred": i_res_types_pred,
                "coords_true":        i_coords_true,
                "atom_types_true":    i_atom_types_true,
                "residue_types_true": i_residue_types_true,
                "atom_mask":          i_atom_mask,
            }, out_path)

        decode_name_iter = iter(decode_names_ordered)

        with ThreadPoolExecutor(max_workers=max(1, args.num_workers)) as executor:
            for batch in tqdm(decode_loader, desc="Decoding from z on disk (no encoder)"):
                B = batch["coords"].shape[0]
                batch_names = [next(decode_name_iter) for _ in range(B)]

                # Look up z from disk — the encoder is NOT called
                z_batch = torch.stack(
                    [z_from_disk[n] for n in batch_names]
                ).to(device)

                # Unified decoder: add the sample-type embedding to z so the
                # shared decoder populates the right output blocks.
                if sample_type_id is not None:
                    st = torch.full(
                        (z_batch.shape[0],), sample_type_id,
                        device=device, dtype=torch.long,
                    )
                    z_dec = z_batch + model.sample_type_emb(st)
                else:
                    z_dec = z_batch

                coords_true        = batch["coords"].to(device)
                atom_mask          = batch["atom_mask"].to(device)
                atom_types_true    = batch["atom_types"].to(device)
                residue_types_true = batch["residue_types"].to(device)

                # Indices of the (3-block) unified prediction to keep, matching
                # the aspect's ground-truth residues. None for mode-specific.
                _blk = (
                    torch.tensor(block_indices, device=device, dtype=torch.long)
                    if block_indices is not None else None
                )

                if model.predict_residue_types:
                    coords_pred_b, broad_pred_b, mod_pred_b, at_pred_b = model.decode(z_dec)
                    broad_argmax     = broad_pred_b.argmax(dim=-1)  # (B, n_residues) in [0,4]
                    mod_argmax       = mod_pred_b.argmax(dim=-1)    # (B, n_residues) in [0,18]
                    res_types_pred_b = torch.where(broad_argmax == 4, mod_argmax + 4, broad_argmax)
                    if _blk is not None:
                        res_types_pred_b = res_types_pred_b.index_select(1, _blk)
                    res_types_pred_b = res_types_pred_b.cpu()
                else:
                    coords_pred_b, at_pred_b = model.decode(z_dec)
                    # residue_types_true already has exactly the aspect's residues.
                    res_types_pred_b = residue_types_true.cpu()

                at_pred_idx_b = at_pred_b.argmax(dim=-1)
                if _blk is not None:
                    coords_pred_b = coords_pred_b.index_select(1, _blk)
                    at_pred_idx_b = at_pred_idx_b.index_select(1, _blk)
                coords_pred_b          = coords_pred_b.cpu()
                at_pred_idx_b          = at_pred_idx_b.cpu()
                coords_true_cpu        = coords_true.cpu()
                atom_types_true_cpu    = atom_types_true.cpu()
                residue_types_true_cpu = residue_types_true.cpu()
                atom_mask_cpu          = atom_mask.cpu()

                futures = []
                for i, pair_name in enumerate(batch_names):
                    rna_name = pair_name.split(".")[0]
                    out_path = output_dir / rna_name / f"{pair_name}.pt"
                    futures.append(executor.submit(
                        _save_one, pair_name, out_path,
                        coords_pred_b[i], at_pred_idx_b[i], res_types_pred_b[i],
                        coords_true_cpu[i], atom_types_true_cpu[i], residue_types_true_cpu[i],
                        atom_mask_cpu[i],
                    ))
                for f in futures:
                    f.result()

        # ── Generate CIFs (benchmark + UMAP display samples only) ─────────────
        print(f"\nGenerating CIFs for {len(decode_names)} samples → {cif_output_dir}")
        for pair_name in decode_names:
            rna_name = pair_name.split(".")[0]
            pt_path  = output_dir / rna_name / f"{pair_name}.pt"
            cif_path = cif_output_dir / rna_name / f"{pair_name}.cif"
            if cif_path.exists():
                continue
            _write_cif_for_pt(pt_path, cif_path)

    return decode_names
