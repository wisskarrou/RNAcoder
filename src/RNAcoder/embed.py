"""Compute and store latent embeddings for a set of RNAs using a pretrained encoder.

For each RNA, embeddings are computed for all three structural contexts
(residues, base pairs, dinucleotides) if the corresponding dataset
folders exist. Results are written as ``.pt`` files — one per RNA per mode —
containing a plain dict mapping sample name → embedding tensor.

Output format
-------------
``<output_dir>/<rna_name>/<mode>.pt``

Each file contains::

    {
        "1a9n.Q.3":              tensor(latent_dim,),   # residues mode
        "1a9n.Q.3_1a9n.Q.22":   tensor(latent_dim,),   # base_pairs / backbone mode
        ...
    }

Usage
-----
    python embed.py \\
        --encoder_checkpoint checkpoints/base_pairs/encoder_best.pt \\
        --rna_names 1a9n 4v9f \\
        --output_dir embeddings/

    # All RNAs present in the dataset folders
    python embed.py \\
        --encoder_checkpoint checkpoints/base_pairs/encoder_best.pt \\
        --output_dir embeddings/

    # Use 4 parallel workers
    python embed.py \\
        --encoder_checkpoint checkpoints/base_pairs/encoder_best.pt \\
        --output_dir embeddings/ \\
        --num_workers 4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from RNAcoder.dataset import ResiduePairDataset, _pyg_collate
from RNAcoder.models import Autoencoder
from RNAcoder.models.encoders import TransformerInput

# ---------------------------------------------------------------------------
# Dataset folder layout
# ---------------------------------------------------------------------------

DATA_ROOT = Path(__file__).resolve().parents[2] / "data"


# ---------------------------------------------------------------------------
# Encoder loading
# ---------------------------------------------------------------------------

def load_encoder(checkpoint_path: Path, device: torch.device, mode: str) -> tuple:
    """Load the encoding path from an ``encoder_<tag>.pt`` checkpoint.

    For ``framework="vae"`` / ``"vq_vae"`` the latent bottleneck is part of the
    encoding path (posterior mean / codebook lookup), so it is rebuilt and
    loaded here too. Plain autoencoder checkpoints have an identity bottleneck.

    :returns: ``(model, encoder_type)`` — the loaded ``Autoencoder`` (encoder +
        bottleneck, in eval mode on *device*) and the string encoder type.
    """
    ckpt         = torch.load(checkpoint_path, map_location=device, weights_only=False)
    encoder_type = ckpt["encoder_type"]

    # Full architecture config: saved in encoder_<tag>.pt by CheckpointSaver.save_encoder
    # since it started storing it; for older encoder checkpoints, read it from the
    # sibling best.pt of the same run (which always had it). Without it the encoder
    # would be rebuilt with Autoencoder defaults, which e.g. mismatches every
    # equiformerv3 run whose eq_* hyper-parameters differ from them.
    model_config = ckpt.get("model_config")
    if not model_config:
        sibling = Path(checkpoint_path).parent / "best.pt"
        if sibling.exists():
            model_config = torch.load(sibling, map_location="cpu", weights_only=False).get("model_config")
            if model_config:
                print(f"[load_encoder] {checkpoint_path} has no model_config; using the one of {sibling}")

    if model_config:
        model = Autoencoder(**model_config)
    else:
        # Bottleneck kwargs (incl. latent_dim) as saved by CheckpointSaver.save_encoder;
        # absent from checkpoints written before --framework existed.
        bottleneck_cfg = ckpt.get("bottleneck_config") or {}
        model = Autoencoder(
            encoder_type=encoder_type,
            n_residues=1 if mode == "residues" else 2,
            framework=ckpt.get("framework", "autoencoder"),
            **{k: v for k, v in bottleneck_cfg.items() if k != "framework"},
        )
    model.encoder.load_state_dict(ckpt["encoder_state_dict"])
    if ckpt.get("bottleneck_state_dict"):
        model.bottleneck.load_state_dict(ckpt["bottleneck_state_dict"])
    model.encoder.to(device).eval()
    model.bottleneck.to(device).eval()

    return model, encoder_type


# ---------------------------------------------------------------------------
# Per-RNA sample iteration
# ---------------------------------------------------------------------------

def _iter_batches(
    full_dataset: ResiduePairDataset,
    idx_to_name: dict[int, str],
    rna_ids: list[int],
    batch_size: int,
    dataloader_workers: int,
) -> Iterator[tuple[list[str], dict]]:
    """Yield ``(sample_names, batch)`` for all samples of one RNA.

    Receives a pre-built dataset and index→name mapping so the caller can
    construct them once and reuse across all RNAs.
    """
    rna_dataset = full_dataset.subset(list_of_ids=rna_ids)
    loader = DataLoader(
        rna_dataset,
        batch_size=batch_size,
        shuffle=False,
        # Use multiple workers for data loading to overlap I/O with GPU compute.
        num_workers=dataloader_workers,
        collate_fn=_pyg_collate,
        pin_memory=True,       # faster CPU→GPU transfers
        prefetch_factor=2 if dataloader_workers > 0 else None,
        persistent_workers=dataloader_workers > 0,
    )

    name_order = [idx_to_name[i] for i in sorted(rna_ids)]
    name_iter  = iter(name_order)

    for batch in loader:
        B     = batch["coords"].shape[0]
        names = [next(name_iter) for _ in range(B)]
        yield names, batch


# ---------------------------------------------------------------------------
# Embedding computation — one RNA
# ---------------------------------------------------------------------------

@torch.no_grad()
def embed_rna(
    model,
    encoder_type: str,
    full_dataset: ResiduePairDataset,
    idx_to_name: dict[int, str],
    rna_ids: list[int],
    batch_size: int,
    device: torch.device,
    dataloader_workers: int,
) -> dict[str, torch.Tensor]:
    """Compute embeddings for all samples of one RNA.

    :param model: The ``Autoencoder`` returned by :func:`load_encoder`.
    :returns: ``embeddings`` mapping ``sample_name -> tensor(latent_dim,)``.
    """
    embeddings: dict[str, torch.Tensor] = {}

    for sample_names, batch in _iter_batches(
        full_dataset, idx_to_name, rna_ids, batch_size, dataloader_workers
    ):
        if encoder_type in ("painn", "egnn", "equiformerv3"):
            data = batch["graph"].to(device)
        else:
            data = TransformerInput(
                coords    =batch["coords"].to(device),
                atom_types=batch["atom_types"].to(device),
                atom_mask =batch["atom_mask"].to(device),
            )

        z = model.encode(data)  # (B, latent_dim)

        # Move all embeddings to CPU in one transfer rather than one-by-one
        z_cpu = z.cpu()
        for name, emb in zip(sample_names, z_cpu):
            embeddings[name] = emb

    return embeddings


# ---------------------------------------------------------------------------
# Worker entry-point (runs in a subprocess when num_workers > 1)
# ---------------------------------------------------------------------------

def _worker(
    rna_name: str,
    rna_ids: list[int],
    checkpoint_path: Path,
    mode: str,
    data_root: Path,
    output_dir: Path,
    batch_size: int,
    dataloader_workers: int,
    device_str: str,
    skip_existing: bool,
) -> str:
    """Embed one RNA and save results.  Returns rna_name on success."""
    out_path = output_dir / rna_name / f"{mode}.pt"
    if skip_existing and out_path.exists():
        return rna_name

    device  = torch.device(device_str)
    model, encoder_type = load_encoder(checkpoint_path, device, mode)

    # Build dataset once per worker invocation (unavoidable in subprocess mode,
    # but each worker handles multiple RNAs so amortised cost is low).
    full_dataset = ResiduePairDataset(
        pair_type=mode,
        residue_pair_dataset_path=str(data_root),
    )
    idx_to_name = {v: k for k, v in full_dataset.all_residue_pairs.items()}

    embeddings = embed_rna(
        model=model,
        encoder_type=encoder_type,
        full_dataset=full_dataset,
        idx_to_name=idx_to_name,
        rna_ids=rna_ids,
        batch_size=batch_size,
        device=device,
        dataloader_workers=dataloader_workers,
    )

    if embeddings:
        (output_dir / rna_name).mkdir(parents=True, exist_ok=True)
        torch.save(embeddings, out_path)

    return rna_name


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_bidict(data_root: Path) -> dict:
    """Load bidict.json once; raises if missing."""
    bidict_path = data_root / "bidict.json"
    if not bidict_path.exists():
        raise FileNotFoundError(f"{bidict_path} not found")
    with bidict_path.open() as f:
        return json.load(f)


def _all_rna_names(data_root: Path) -> list[str]:
    """Collect all RNA names present in bidict.json."""
    bidict = _load_bidict(data_root)
    return sorted({key.split(".")[0] for key in bidict})


def _rna_ids_from_bidict(bidict: dict, dataset: ResiduePairDataset, rna_name: str) -> list[int]:
    """Return the internal dataset IDs that belong to *rna_name*."""
    sample_names = [k for k in bidict if k.split(".")[0] == rna_name]
    return [
        dataset.all_residue_pairs[n]
        for n in sample_names
        if n in dataset.all_residue_pairs
    ]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Compute latent embeddings for a set of RNAs using a pretrained encoder."
    )
    p.add_argument("--encoder_checkpoint", type=Path, required=True,
                   help="Path to encoder_best.pt (output of training).")
    p.add_argument("--output_dir", type=Path, required=True,
                   help="Root directory for embedding output.")
    p.add_argument("--rna_names", nargs="*", default=None,
                   help="PDB IDs to embed (lowercase). If omitted, all RNAs in the "
                        "dataset folders are processed.")
    p.add_argument("--data_root", type=Path,
                   help="Root directory containing the per-RNA folders and the "
                        "bidict.json and sampling_index.json files.")
    p.add_argument("--mode",
                   choices=["residues", "base_pairs", "backbone"],
                   help="Which structural context to embed.")
    p.add_argument("--batch_size", type=int, default=256,
                   help="Inference batch size.")
    p.add_argument("--device", type=str, default=None,
                   help="'cuda' or 'cpu'. Auto-detected if omitted.")
    p.add_argument("--num_workers", type=int, default=1,
                   help="Number of parallel RNA-embedding workers (processes). "
                        "Use 1 (default) for single-GPU; increase for CPU or multi-GPU.")
    p.add_argument("--dataloader_workers", type=int, default=0,
                   help="Number of DataLoader workers per RNA for async data loading.")
    p.add_argument("--skip_existing", action="store_true",
                   help="Skip RNAs whose output .pt already exists.")
    return p.parse_args()


def main():
    args = parse_args()

    device_str = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device     = torch.device(device_str)
    print(f"Device: {device}")

    model, encoder_type = load_encoder(args.encoder_checkpoint, device, args.mode)
    print(f"Loaded {encoder_type} encoder from {args.encoder_checkpoint}")

    rna_names = args.rna_names or _all_rna_names(args.data_root)
    print(f"RNAs to embed: {len(rna_names)}  |  mode: {args.mode}  |  workers: {args.num_workers}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # Single-worker path: build dataset once and reuse across all RNAs.
    # This avoids re-reading bidict.json and reconstructing ResiduePairDataset
    # on every iteration — the original script did this per RNA.
    # -----------------------------------------------------------------------
    if args.num_workers <= 1:
        bidict      = _load_bidict(args.data_root)
        full_dataset = ResiduePairDataset(
            pair_type=args.mode,
            residue_pair_dataset_path=str(args.data_root),
        )
        idx_to_name = {v: k for k, v in full_dataset.all_residue_pairs.items()}

        for rna_name in tqdm(rna_names, desc="RNAs"):
            out_path = args.output_dir / rna_name / f"{args.mode}.pt"
            if args.skip_existing and out_path.exists():
                continue

            rna_ids = _rna_ids_from_bidict(bidict, full_dataset, rna_name)
            if not rna_ids:
                continue

            embeddings = embed_rna(
                model=model,
                encoder_type=encoder_type,
                full_dataset=full_dataset,
                idx_to_name=idx_to_name,
                rna_ids=rna_ids,
                batch_size=args.batch_size,
                device=device,
                dataloader_workers=args.dataloader_workers,
            )

            if not embeddings:
                continue

            rna_out_dir = args.output_dir / rna_name
            rna_out_dir.mkdir(exist_ok=True)
            torch.save(embeddings, out_path)

    # -----------------------------------------------------------------------
    # Multi-worker path: distribute RNAs across processes.
    # Each worker loads the encoder + dataset independently.
    # Best used on CPU machines or when you have multiple GPUs
    # (set --device cuda:0, cuda:1, etc. per job or rely on env vars).
    # -----------------------------------------------------------------------
    else:
        # Pre-compute rna_ids in the main process to avoid redundant bidict
        # reads inside workers.
        bidict      = _load_bidict(args.data_root)
        full_dataset = ResiduePairDataset(
            pair_type=args.mode,
            residue_pair_dataset_path=str(args.data_root),
        )
        rna_id_map = {
            rna: _rna_ids_from_bidict(bidict, full_dataset, rna)
            for rna in rna_names
        }
        # Free main-process dataset memory before forking
        del full_dataset

        futures = {}
        with ProcessPoolExecutor(max_workers=args.num_workers) as pool:
            for rna_name, rna_ids in rna_id_map.items():
                if not rna_ids:
                    continue
                f = pool.submit(
                    _worker,
                    rna_name,
                    rna_ids,
                    args.encoder_checkpoint,
                    args.mode,
                    args.data_root,
                    args.output_dir,
                    args.batch_size,
                    args.dataloader_workers,
                    device_str,
                    args.skip_existing,
                )
                futures[f] = rna_name

            for f in tqdm(as_completed(futures), total=len(futures), desc="RNAs"):
                rna_name = futures[f]
                try:
                    f.result()
                except Exception as exc:
                    tqdm.write(f"[WARN] {rna_name} failed: {exc}")

    print(f"\nDone — wrote embedding files to {args.output_dir}")
    print("\nLoading example:")
    print("  import torch")
    print("  emb = torch.load('embeddings/1a9n/base_pairs.pt', weights_only=True)")
    print("  # emb['1a9n.Q.3_1a9n.Q.22'] → tensor(latent_dim,)")


if __name__ == "__main__":
    main()