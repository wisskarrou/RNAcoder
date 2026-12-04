"""Run the full autoencoder on base pairs and save per-pair reconstructions.

Output: one ``.pt`` file per pair at::

    <output_dir>/<rna_name>/<pair_name>.pt

Each file contains::

    {
        "pair_name":          str,
        "residue_names":      [str, str],
        "coords_pred":        Tensor (n_residues, 37, 3),  local frame
        "atom_types_pred":    Tensor (n_residues, 37),     long, ATOM_VOCAB index
        "residue_types_pred": Tensor (n_residues,),        long, RNATOM37_ORDER index
        "coords_true":        Tensor (n_residues, 37, 3),
        "atom_types_true":    Tensor (n_residues, 37),
        "residue_types_true": Tensor (n_residues,),
        "atom_mask":          Tensor (n_residues, 37),     bool
    }

Usage::

    python src/RNAcoder/reconstruct.py \\
        --checkpoint checkpoints/base_pairs/rnacoder_basepair_5A_dim64/best.pt \\
        --dataset_path data/base_pairs_dataset_nr_5A \\
        --mode base_pairs \\
        --output_dir reconstructions/base_pairs

    # Subset to specific RNAs
    python src/RNAcoder/reconstruct.py ... --rna_names 1a9n 4v9f 1ehz

    # Skip already-done pairs
    python src/RNAcoder/reconstruct.py ... --skip_existing
"""

from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from RNAcoder.dataset import ResiduePairDataset, _pyg_collate
from RNAcoder.models import Autoencoder
from RNAcoder.models.encoders import TransformerInput


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def _parse_hparams(value: str) -> dict:
    """Parse hyperparameters from an inline JSON string or a .json/.yaml file path."""
    path = Path(value)
    if path.exists():
        text = path.read_text()
        if path.suffix in (".yaml", ".yml"):
            import yaml
            return yaml.safe_load(text)
        return json.loads(text)
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        # bash strips double-quotes when the user wraps the arg in triple-quotes
        # ("""..."""). Re-quote bare keys and bare string values, then retry.
        fixed = re.sub(r'(?<=[{,])\s*([A-Za-z_]\w*)\s*:', r'"\1":', value)
        fixed = re.sub(r':\s*([A-Za-z_]\w*)\s*(?=[,}])', r':"\1"', fixed)
        try:
            return json.loads(fixed)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Failed to parse --hparams as JSON: {exc}\n"
                "Use single quotes in the shell to preserve double quotes:\n"
                "  --hparams '{\"encoder_type\":\"transformer\",\"nhead\":4}'"
            ) from exc


def load_model(
    checkpoint_path: Path,
    device: torch.device,
    hparams: dict | None = None,
) -> Autoencoder:
    """Load full autoencoder from a training checkpoint (``best.pt``).

    For checkpoints that pre-date the ``model_config`` field, pass the
    architecture kwargs via *hparams* (see ``--hparams`` CLI argument).
    """
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    print(f"ckpt.keys()={list(ckpt.keys())}")
    if isinstance(ckpt.get("model"), Autoencoder):
        model = ckpt["model"]
    else:
        cfg = ckpt.get("model_config") or hparams
        if not cfg:
            raise ValueError(
                "Checkpoint contains no 'model_config'. "
                "Provide architecture hyperparameters via --hparams as an inline "
                "JSON string or a path to a .json / .yaml file."
            )
        model = Autoencoder(**cfg)
        model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

@torch.no_grad()
def reconstruct(args) -> None:
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"Device: {device}")

    # ---- Dataset --------------------------------------------------------
    dataset = ResiduePairDataset(
        pair_type=args.mode,
        residue_pair_dataset_path=str(args.dataset_path),
        build_graph=(args.encoder_type in ("painn", "egnn", "equiformerv3")),
    )

    all_names = list(dataset.all_residue_pairs.keys())
    if args.rna_names:
        rna_set   = set(args.rna_names)
        all_names = [n for n in all_names if n.split(".")[0] in rna_set]
    print(f"Pairs to reconstruct: {len(all_names)}")

    ids     = [dataset.all_residue_pairs[n] for n in all_names]
    subset  = dataset.subset(list_of_ids=ids)
    loader  = DataLoader(
        subset,
        batch_size=args.batch_size,
        shuffle=False,          # order must match name_iter below
        num_workers=args.num_workers,
        persistent_workers=(args.num_workers > 0),
        collate_fn=_pyg_collate,
    )

    # ---- Model ----------------------------------------------------------
    hparams = _parse_hparams(args.hparams) if args.hparams else None
    model = load_model(args.checkpoint, device, hparams=hparams)
    print(f"Loaded {model.encoder_type} autoencoder from {args.checkpoint}")

    # ---- Inference loop -------------------------------------------------
    name_iter = iter(all_names)

    def _save_one(pair_name, i_coords_pred, i_at_pred_idx, i_res_types_pred,
                  i_coords_true, i_atom_types_true, i_residue_types_true, i_atom_mask):
        rna_name      = pair_name.split(".")[0]
        residue_names = pair_name.split("_")
        out_dir = Path(args.output_dir) / rna_name
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{pair_name}.pt"
        if args.skip_existing and out_path.exists():
            return
        torch.save({
            "pair_name":          pair_name,
            "residue_names":      residue_names,
            "coords_pred":        i_coords_pred,
            "atom_types_pred":    i_at_pred_idx,
            "residue_types_pred": i_res_types_pred,
            "coords_true":        i_coords_true,
            "atom_types_true":    i_atom_types_true,
            "residue_types_true": i_residue_types_true,
            "atom_mask":          i_atom_mask,
        }, out_path)

    with ThreadPoolExecutor(max_workers=max(1, args.num_workers)) as executor:
        for batch in tqdm(loader, desc="Reconstructing"):
            B = batch["coords"].shape[0]
            batch_names = [next(name_iter) for _ in range(B)]

            coords_true        = batch["coords"].to(device)        # (B, R, 37, 3)
            atom_mask          = batch["atom_mask"].to(device)     # (B, R, 37)
            atom_types_true    = batch["atom_types"].to(device)    # (B, R, 37)
            residue_types_true = batch["residue_types"].to(device) # (B, R)

            # Build encoder input
            if model.encoder_type in ("painn", "egnn", "equiformerv3"):
                enc_input = batch["graph"].to(device)
            else:
                enc_input = TransformerInput(
                    coords=coords_true,
                    atom_types=atom_types_true,
                    atom_mask=atom_mask,
                )

            # Forward
            if model.predict_residue_types:
                coords_pred, broad_pred, mod_pred, at_pred = model(enc_input)
                # Combine broad (5) + modified (19) → (B, R, 23) logits
                mod_prob        = broad_pred[:, :, 4:5]
                res_logits      = torch.cat([broad_pred[:, :, :4], mod_prob * mod_pred], dim=2)
                res_types_pred  = res_logits.argmax(dim=2).cpu()   # (B, R)
            else:
                coords_pred, at_pred = model(enc_input)
                res_types_pred = residue_types_true.cpu()

            coords_pred        = coords_pred.cpu()                 # (B, R, 37, 3)
            at_pred_idx        = at_pred.argmax(dim=-1).cpu()      # (B, R, 37)
            coords_true        = coords_true.cpu()
            atom_types_true    = atom_types_true.cpu()
            residue_types_true = residue_types_true.cpu()
            atom_mask          = atom_mask.cpu()

            futures = [
                executor.submit(
                    _save_one,
                    pair_name,
                    coords_pred[i],
                    at_pred_idx[i],
                    res_types_pred[i],
                    coords_true[i],
                    atom_types_true[i],
                    residue_types_true[i],
                    atom_mask[i],
                )
                for i, pair_name in enumerate(batch_names)
            ]
            for f in futures:
                f.result()  # propagate any save errors


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Run full RNAcoder autoencoder inference and save per-pair reconstructions."
    )
    p.add_argument("--checkpoint",    type=Path, required=True,
                   help="Path to best.pt (full training checkpoint).")
    p.add_argument("--dataset_path",  type=Path, required=True,
                   help="Path to *_dataset_nr folder.")
    p.add_argument("--mode",          type=str,  required=True,
                   choices=["base_pairs", "backbone", "residues"])
    p.add_argument("--output_dir",    type=Path, required=True)
    p.add_argument("--encoder_type",  type=str,  default="transformer",
                   choices=["painn", "egnn", "transformer", "equiformerv3", "linear"])
    p.add_argument("--rna_names",     nargs="*", default=None,
                   help="PDB IDs to process. Omit for all RNAs.")
    p.add_argument("--batch_size",    type=int,  default=64)
    p.add_argument("--num_workers",   type=int,  default=4,
                   help="Workers for DataLoader prefetching and parallel .pt saving.")
    p.add_argument("--device",        type=str,  default=None)
    p.add_argument("--skip_existing", action="store_true")
    p.add_argument(
        "--hparams", type=str, default=None,
        help=(
            "Architecture hyperparameters for checkpoints that lack 'model_config' "
            "(i.e. saved before this fix). Accepts either an inline JSON string "
            "(e.g. '{\"encoder_type\":\"transformer\",\"latent_dim\":64}') "
            "or a path to a .json / .yaml file."
        ),
    )
    return p.parse_args()


if __name__ == "__main__":
    reconstruct(parse_args())
