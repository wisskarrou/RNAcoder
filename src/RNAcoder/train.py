"""Launch script for RNAcoder autoencoder training.

Examples
--------
Train the base-pair autoencoder with defaults::

    python train.py --mode base_pairs

Train the backbone autoencoder with custom hyper-parameters::

    python train.py --mode backbone --lr 3e-4 --batch_size 64 --max_epochs 200

Train without W&B (plain stdout logging)::

    python train.py --mode residue --no_wandb

Train the same encoder as a VAE or as a VQ-VAE instead of a plain autoencoder::

    python train.py --mode base_pairs --framework vae --w_kl 1e-5
    python train.py --mode base_pairs --framework vq_vae --codebook_size 20 --vq_dim 2

Resume a crashed run (same model/optimizer/scheduler state, same epoch
count, same W&B run) by re-running the exact same command with --resume
added::

    python train.py --mode base_pairs --run_name my_run --resume

This loads <checkpoint_dir>/<mode>/<run_name>/latest.pt if present; if not,
training starts fresh (a warning is printed either way).
"""

import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

from RNAcoder.dataset import ResiduePairDataset, UnifiedDataset
from RNAcoder.models import Autoencoder, FRAMEWORKS
from RNAcoder.training import WandbLogger
from RNAcoder.training import Trainer
from RNAcoder.constants import graph_based_encoders

# ---------------------------------------------------------------------------
# Data paths (relative to the repo root; override with --data_root)
# ---------------------------------------------------------------------------
DATA_ROOT = Path(__file__).resolve().parents[2] / "data"

MODE_TO_DATA_DIR = {
    "base_pairs": "base_pairs_dataset_nr_5A",
    "backbone":   "backbone_dataset_nr_5A",
    "residues":   "residues_dataset_nr",
}

# Unified encoder: three source datasets, all built in the base-pair frame so
# block 0 (self) is a consistent residue-reconstruction target across types.
# ``pair_type -> default folder name`` (each overridable on the CLI).
UNIFIED_DEFAULT_DIRS = {
    "residues":   "residues_base_frame_dataset_nr_5A",
    "base_pairs": "base_pairs_dataset_nr_5A",
    "backbone":   "backbone_base_frame_dataset_nr_5A",
}

import torch.multiprocessing as mp
mp.set_sharing_strategy('file_system')

def parse_args():
    p = argparse.ArgumentParser(description="Train an RNAcoder autoencoder.")

    # ---- required --------------------------------------------------------
    p.add_argument(
        "--mode", required=True,
        choices=["base_pairs", "backbone", "residues", "unified_encoder"],
        help="Which autoencoder to train. 'unified_encoder' jointly trains a "
             "single equiformerv3 encoder on residues, base pairs and backbone "
             "pairs (forces --encoder_type equiformerv3).",
    )

    # ---- unified encoder -------------------------------------------------
    p.add_argument("--unified_residues_dir", type=str, default=None,
                   help="Folder (under --data_root) for the single-residue stream "
                        "of the unified encoder. Defaults to "
                        f"'{UNIFIED_DEFAULT_DIRS['residues']}'.")
    p.add_argument("--unified_base_pairs_dir", type=str, default=None,
                   help="Folder (under --data_root) for the base-pair stream of "
                        "the unified encoder. Defaults to "
                        f"'{UNIFIED_DEFAULT_DIRS['base_pairs']}'.")
    p.add_argument("--unified_backbone_dir", type=str, default=None,
                   help="Folder (under --data_root) for the backbone stream of "
                        "the unified encoder. Defaults to "
                        f"'{UNIFIED_DEFAULT_DIRS['backbone']}'.")
    p.add_argument("--unified_exclude_residues", action="store_true",
                   help="Drop the single-residue stream from the unified encoder.")

    # ---- framework -------------------------------------------------------
    p.add_argument(
        "--framework", type=str, default="autoencoder", choices=list(FRAMEWORKS),
        help="Latent bottleneck to train with. 'autoencoder' is the plain "
             "deterministic bottleneck; 'vae' puts a diagonal-Gaussian posterior "
             "on the latent (KL-regularised, weight --w_kl); 'vq_vae' quantises "
             "the latent against a learned codebook (--codebook_size entries over "
             "a --vq_dim space), turning each sample into a discrete structural "
             "code. The exported embedding keeps dimension --latent_dim in all "
             "three cases, so downstream evaluation is unaffected.",
    )
    # VAE
    p.add_argument("--w_kl", type=float, default=1e-4,
                   help="[--framework vae] Weight of the KL term in the total loss. "
                        "At the KL/reconstruction equilibrium the latent noise costs "
                        "about 0.5 * latent_dim * w_kl of extra reconstruction loss, so "
                        "with the default latent_dim=64 this budgets ~3e-3 against the "
                        "~1.6e-2 total loss RNAcoder runs typically converge to — i.e. the "
                        "KL genuinely bites. Scale it by 1/latent_dim if you change the "
                        "bottleneck width, and lower it towards 1e-5 for a latent that "
                        "stays essentially deterministic.")
    p.add_argument("--kl_warmup_epochs", type=int, default=0,
                   help="[--framework vae] Linearly ramp the KL weight from 0 to "
                        "--w_kl over this many epochs (0 = no warmup).")
    # VQ-VAE
    p.add_argument("--codebook_size", type=int, default=20,
                   help="[--framework vq_vae] Number of entries per codebook, i.e. "
                        "the size of the structural alphabet.")
    p.add_argument("--vq_dim", type=int, default=2,
                   help="[--framework vq_vae] Dimension of the quantisation space "
                        "the encoder output is projected to before the codebook lookup.")
    p.add_argument("--vq_num_codebooks", type=int, default=1,
                   help="[--framework vq_vae] Number of independent codebooks the "
                        "--vq_dim axes are split across (product quantisation). Must "
                        "divide --vq_dim. 1 = one discrete code per sample.")
    p.add_argument("--vq_beta", type=float, default=0.25,
                   help="[--framework vq_vae] Commitment cost.")
    p.add_argument("--vq_ema", action=argparse.BooleanOptionalAction, default=True,
                   help="[--framework vq_vae] Update codebook entries by exponential "
                        "moving average of their assignments. --no-vq_ema trains them "
                        "as parameters with a codebook loss instead.")
    p.add_argument("--vq_ema_decay", type=float, default=0.99,
                   help="[--framework vq_vae] EMA decay for codebook updates.")
    p.add_argument("--vq_restart_dead_codes", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="[--framework vq_vae] Re-seed unused codebook entries on "
                        "random encoder outputs of the current batch (EMA mode only).")
    # FSQ
    p.add_argument("--fsq_levels", type=str, default="8,6,5",
                   help="[--framework fsq] Comma-separated quantisation levels, one per "
                        "latent channel. The vocabulary is their product and the code "
                        "rate is log2 of it: '8,6,5' = 240 codes (7.9 bits), "
                        "'8,5,5,5' = 1000 codes (10.0 bits), "
                        "'7,5,5,5,5' = 4375 codes (12.1 bits). Keep each level >= 5 "
                        "where possible so the partition stays finer than binary.")
    p.add_argument("--fsq_input_norm", action=argparse.BooleanOptionalAction, default=True,
                   help="[--framework fsq] Standardise the projected activations per "
                        "channel across the batch before rounding. Keep this on: without "
                        "it, an encoder whose latent scale is small relative to the grid "
                        "spacing puts every sample in the same cell, and the quantiser "
                        "collapses to a single constant code it can never escape.")

    # ---- denoising augmentation (framework-independent) -------------------
    p.add_argument("--denoise", action=argparse.BooleanOptionalAction, default=False,
                   help="Corrupt the encoder input during training while keeping the "
                        "reconstruction targets clean: a fraction of atoms get their type "
                        "masked and an independently drawn fraction get their coordinates "
                        "jittered. Off by default. Applies identically to every "
                        "--framework, so it does not tilt an AE/VAE/VQ-VAE comparison.")
    p.add_argument("--denoise_frac", type=float, default=0.1,
                   help="[--denoise] Fraction of atoms corrupted, drawn independently for "
                        "the type masking and the coordinate jitter.")
    p.add_argument("--denoise_coord_sigma", type=float, default=1.0,
                   help="[--denoise] Standard deviation of the coordinate noise, in "
                        "Angstrom. Note this is comparable to a covalent bond length "
                        "(~1.4 A), so 0.1-0.3 is worth trying for a gentler corruption.")
    p.add_argument("--denoise_mask_types", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="[--denoise] Mask atom types in addition to jittering coordinates. "
                        "--no-denoise_mask_types leaves types intact.")

    # ---- task ------------------------------------------------------------
    p.add_argument("--predict_residue_types", action=argparse.BooleanOptionalAction,
                default=True)
    p.add_argument("--input_full_atom_type", action="store_true", help="whether the encoder should take the full atom type (e.g., OP1, OP2) instead of the broad one (e.g., O, P, C) as input")
    p.add_argument("--output_broad_atom_type", action="store_true", help="whether the decoder should predict the broad atom type (e.g., O, P, C) instead of the full one (e.g., OP1, OP2)")
    p.add_argument("--backbone_only", action="store_true",
                   help="Restrict every sample to the sugar-phosphate backbone atoms "
                        "(RNATOM37 ranks 0,3,4,5,6,7,8,9,10,12) plus the glycosidic-bond "
                        "atom (rank 13, N9/N1 in the general case) — see "
                        "BACKBONE_ONLY_RNATOM37_RANKS in constants/atom_types.py. Drops "
                        "every other atom from both the encoder input and the "
                        "reconstruction target, for all encoder types.")

    # ---- data ------------------------------------------------------------
    p.add_argument("--data_root", type=Path, default=DATA_ROOT,
                   help="Root directory that contains the *_dataset_nr folders.")
    p.add_argument("--dataset_name", type=Path, default=None,
                   help="Name of the dataset folder (must belong to data_root).")
    p.add_argument("--val_split", type=float, default=0.1,
                   help="Fraction of data held out for validation (0 = no validation).")
    p.add_argument("--test_split", type=float, default=0.2,
                   help="Fraction of data held out for test (0 = no test split).")
    p.add_argument("--splits_file", type=Path, default=None,
                   help="Path to a splits .txt file ([train]/[val]/[test] sections, one RNA "
                        "name per line). If the file exists, splits are loaded from it for "
                        "strict reproducibility. If it does not exist, splits are computed "
                        "and written to that path. Defaults to <checkpoint_dir>/splits.txt.")
    p.add_argument("--pair_subset_file", type=Path, default=None,
                   help="Restrict training/validation/test to the pairs listed in this file, "
                        "instead of using every pair in the dataset. Written by "
                        "src/RNAcoder/subsample_nucleotide_pairs.py, which selects a "
                        "class-stratified, split-matched subset so a nucleotide-pair encoder "
                        "sees exactly as many pairs as a base-pair one (nucleotide pairs are "
                        "far more numerous per RNA, which otherwise both skews the comparison "
                        "and slows every epoch down). Same [train]/[val]/[test] sections "
                        "format as --splits_file but holding pair names, and it carries its "
                        "own split, so it takes precedence over --splits_file. The dataset "
                        "itself is untouched -- unlisted pairs are simply never loaded.")
    p.add_argument("--debug", action="store_true", help="run with a small dataset to debug")
    p.add_argument("--in_memory", action='store_true',
                   help="In memory loading of the dataset.")
    p.add_argument("--pt_cache", action=argparse.BooleanOptionalAction,
               default=False,
               help="Cache .pt bundles in RAM after first load. "
                    "Requires ~25-40 GB RAM for the full dataset.")
    
    # ---- graph -----------------------------------------------------------
    p.add_argument("--graph_construction",  type=str,   default="threshold")
    p.add_argument("--top_k",               type=int,   default=16)
    p.add_argument("--threshold",           type=float, default=5.0)

    # ---- model -----------------------------------------------------------
    p.add_argument("--encoder_type",        type=str,   default="transformer", choices=["painn", "transformer", "egnn", "equiformerv3", "linear"], help="Which encoder to use.")
    p.add_argument("--latent_dim",          type=int,   default=64)
    p.add_argument("--num_enc_layers",      type=int,   default=3)
    p.add_argument("--dec_hidden_dim",      type=int,   default=64)

    # ---- training --------------------------------------------------------
    p.add_argument("--lr",           type=float, default=1e-3)
    p.add_argument("--batch_size",   type=int,   default=32)
    p.add_argument("--num_workers",  type=int,   default=1)
    p.add_argument("--max_epochs",   type=int,   default=100)
    p.add_argument("--patience",     type=int,   default=10)
    p.add_argument("--intra_epoch_logs", action="store_true")
    p.add_argument("--log_every",    type=int,   default=50,
                   help="Print/log loss every N batches within an epoch (if intra_epoch_logs set to True).")
    p.add_argument("--weighted_sampling", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="Use stratified weighted sampler. Defaults to True")
    p.add_argument("--epoch_size", type=int, default=None,
                   help="Number of samples the sampler should draw per TRAINING epoch. Unlike "
                        "--num_train_samples -- which is not a sample count but the normaliser "
                        "n_total in sampler.py's word2vec quota rule, and yields an epoch of "
                        "sum_c min(sqrt(t*N_c*n_total), N_c) that can be ~1.5x larger than it "
                        "on a 75-class dataset -- this asks for the epoch directly and inverts "
                        "the rule to find n_total. Use it to give two runs epochs of the same "
                        "size when their class histograms differ: base_pairs_dataset_nr_5A "
                        "draws 343478 train / 55529 val / 124823 test with the defaults.")
    p.add_argument("--val_epoch_size", type=int, default=None,
                   help="Same, for the validation epoch.")
    p.add_argument("--test_epoch_size", type=int, default=None,
                   help="Same, for the final test pass.")
    p.add_argument("--num_train_samples", type=int, default=None)
    p.add_argument("--num_val_samples", type=int, default=None)
    p.add_argument("--num_test_samples", type=int, default=None)
    p.add_argument("--w_coords",     type=float, default=1.0)
    p.add_argument("--w_atom_type",  type=float, default=0.1)
    p.add_argument("--w_residue_type", type=float, default=0.1)
    p.add_argument("--focal", action=argparse.BooleanOptionalAction,
                   default=False,
                   help="Use focal cross-entropy for atom/residue types "
                        "(Lin et al. ICCV 2017; Mukhoti et al. NeurIPS 2020).")
    p.add_argument("--focal_gamma",     type=float, default=2.0,
                   help="Focusing exponent γ. 0 = standard loss, 2 = default focal.")
    p.add_argument("--persistent_workers", action="store_true")
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--no_training", action="store_true")
    p.add_argument("--random_atom_mask", action="store_true",
                   help="Dumb baseline: replace the ground-truth atom_mask with a "
                        "random Bernoulli mask (same mean density) in the loss.")
    p.add_argument("--kabsch", action=argparse.BooleanOptionalAction,
                   default=False,
                   help="Use Kabsch-RMSD (rotation-invariant) instead of MSE for "
                        "the coordinate reconstruction loss.")

    # ---- reproducibility -------------------------------------------------
    p.add_argument("--seed", type=int, default=42,
                   help="Global random seed (Python, NumPy, PyTorch). "
                        "Fixes model init, sampler shuffles, and DataLoader workers.")

    # ---- infra -----------------------------------------------------------
    p.add_argument("--checkpoint_dir", type=Path, default=Path("checkpoints"))
    p.add_argument("--resume", action="store_true",
                   help="Resume training from <checkpoint_dir>/<mode>/<run_name>/"
                        "latest.pt (model, optimizer, scheduler, epoch, W&B run "
                        "ID). Requires --run_name to match the crashed run so "
                        "the checkpoint directory resolves to the same place. "
                        "If no checkpoint is found there, training starts fresh "
                        "and a warning is printed.")
    p.add_argument("--device", type=str, default=None,
                   help="'cuda' or 'cpu'. Auto-detected if omitted.")
    p.add_argument("--wandb", action=argparse.BooleanOptionalAction,
               default=True)
    p.add_argument("--wandb_entity", type=str, default=None,
                   help="W&B entity (username or team) to log runs under. "
                        "Defaults to your account's default entity, or the "
                        "WANDB_ENTITY environment variable if set.")
    p.add_argument("--wandb_project", type=str, default="RNAcoder")
    p.add_argument("--run_name", type=str, default=None,
                   help="Human-readable W&B run name.")
    p.add_argument("--timed", action="store_true",
                    help="Print timing during the training steps.")
    p.add_argument("--metrics", nargs="*", default=None,
                   metavar="METRIC")

    # ---- model-specific ----------------------------------------------------
    # ---- Transformer -------------------------------------------------------
    p.add_argument("--d_atom",   type=int,   default=32)
    p.add_argument("--d_model",   type=int,   default=128)
    p.add_argument("--nhead",   type=int,   default=4)
    p.add_argument("--dim_feedforward",   type=int,   default=256)
    p.add_argument("--swiglu", action=argparse.BooleanOptionalAction,
                   default=False)
    #----- PaiNN -------------------------------------------------------------
    p.add_argument("--n_atom_basis",        type=int,   default=32)
    # ---- EquiformerV3 --------------------------------------------------
    p.add_argument("--eq_pooling",           type=str,   default="mean",
                   choices=["mean", "attention"],
                   help="Pooling for EquiformerV3: mean or attention.")
    p.add_argument("--eq_lmax",              type=int,   default=2)
    p.add_argument("--eq_mmax",              type=int,   default=1)
    p.add_argument("--eq_num_heads",         type=int,   default=2)
    p.add_argument("--eq_attn_hidden",       type=int,   default=32)
    p.add_argument("--eq_attn_alpha",        type=int,   default=16)
    p.add_argument("--eq_attn_value",        type=int,   default=8)
    p.add_argument("--eq_ffn_hidden",        type=int,   default=64)
    p.add_argument("--eq_num_radial_basis",  type=int,   default=64)
    p.add_argument("--eq_grad_checkpoint", action=argparse.BooleanOptionalAction,
                   default=False,
                   help="Activation checkpointing for every EquiformerV3 block: block "
                        "activations are recomputed in the backward pass instead of being "
                        "stored. Cuts peak GPU memory of the encoder by ~an order of "
                        "magnitude (measured: 22.5 GiB -> ~0.6 GiB of saved activations at "
                        "--batch_size 128 on the nucleotide-pair data) for ~30%% extra "
                        "compute, which is what lets H100-sized batches run on a 16 GB V100. "
                        "Mathematically a no-op: same gradients, same weights, same results.")
    return p.parse_args()

 
 
def _parse_fsq_levels(text: str) -> tuple[int, ...]:
    """'8,6,5' -> (8, 6, 5). Raises on anything that isn't a positive int list."""
    try:
        levels = tuple(int(tok) for tok in str(text).replace(" ", "").split(",") if tok)
    except ValueError as exc:
        raise ValueError(f"--fsq_levels must be comma-separated integers, got '{text}'") from exc
    if not levels:
        raise ValueError("--fsq_levels must list at least one level.")
    return levels


def _write_splits_file(path: Path, rna_groups: dict) -> None:
    """Dump RNA-level split assignments to a text file.

    Format: ``[train]`` / ``[val]`` / ``[test]`` section headers, one RNA
    name (PDB-ID prefix) per line.  The file can be passed back via
    ``--splits_file`` to reproduce the exact same split.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for split in ("train", "val", "test"):
        rnas = rna_groups.get(split, [])
        if rnas:
            lines.append(f"[{split}]")
            lines.extend(rnas)
    path.write_text("\n".join(lines) + "\n")
    print(f"  Splits written to {path}")


def _load_splits_file(path: Path) -> dict:
    """Load split assignments from a text file.

    Returns ``{"train": [...], "val": [...], "test": [...]}``.
    """
    result: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    current: str | None = None
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            current = line[1:-1]
        elif current in result:
            result[current].append(line)
    return result


def build_unified_datasets(args):
    """Build train/val/test :class:`UnifiedDataset`s for the unified encoder.

    Loads the three source streams (single residues, base pairs, backbone pairs),
    computes one RNA-level split shared by all three (so an RNA never leaks across
    splits between streams), subsets each stream, and wraps each split's streams
    into a :class:`UnifiedDataset`.

    Returns ``(train_ud, val_ud, test_ud, rna_groups)``.
    """
    from collections import defaultdict

    dirs = {
        "residues":   args.unified_residues_dir   or UNIFIED_DEFAULT_DIRS["residues"],
        "base_pairs": args.unified_base_pairs_dir  or UNIFIED_DEFAULT_DIRS["base_pairs"],
        "backbone":   args.unified_backbone_dir    or UNIFIED_DEFAULT_DIRS["backbone"],
    }
    if args.unified_exclude_residues:
        dirs.pop("residues")

    # Stream order is fixed (residues, base_pairs, backbone) so block/type ids
    # stay consistent with UnifiedDataset.SAMPLE_TYPE_ID / BLOCK_MAP.
    ordered_pair_types = [pt for pt in ("residues", "base_pairs", "backbone") if pt in dirs]

    full_streams = {}      # pair_type -> full ResiduePairDataset
    groups_by_stream = {}  # pair_type -> {rna: [names]}
    for pair_type in ordered_pair_types:
        dataset_path = args.data_root / dirs[pair_type]
        print(f"Loading unified '{pair_type}' stream from {dataset_path} …")
        ds = ResiduePairDataset(
            pair_type=pair_type,
            residue_pair_dataset_path=str(dataset_path),
            graph_construction=args.graph_construction,
            top_k=args.top_k,
            threshold=args.threshold,
            use_pt_cache=args.pt_cache,
            build_graph=True,  # unified encoder is equiformerv3 (graph-based)
            compute_broad_atom_types=True,
            full_atom_type=args.input_full_atom_type,
            # Unified encoder streams are all built in the base frame (see
            # UNIFIED_DEFAULT_DIRS comment above), unlike standalone residue/backbone
            # training which defaults to the backbone frame.
            frame_type="base",
            backbone_only=args.backbone_only,
        )
        full_streams[pair_type] = ds
        groups = defaultdict(list)
        for name in ds.all_residue_pairs.keys():
            groups[name.split(".")[0]].append(name)
        groups_by_stream[pair_type] = groups

    # Union of RNAs across streams, deterministically ordered.
    all_rnas = sorted(set().union(*[set(g.keys()) for g in groups_by_stream.values()]))
    n = len(all_rnas)

    if args.splits_file is not None and Path(args.splits_file).exists():
        loaded = _load_splits_file(Path(args.splits_file))
        known = set(all_rnas)
        train_rnas = [r for r in loaded["train"] if r in known]
        val_rnas   = [r for r in loaded["val"]   if r in known]
        test_rnas  = [r for r in loaded["test"]  if r in known]
        print(f"  Loaded splits from {args.splits_file}")
    else:
        n_test  = max(1, int(n * args.test_split)) if args.test_split > 0.0 else 0
        n_val   = max(1, int(n * args.val_split))  if args.val_split  > 0.0 else 0
        n_train = n - n_val - n_test
        train_rnas = all_rnas[:n_train]
        val_rnas   = all_rnas[n_train : n_train + n_val]
        test_rnas  = all_rnas[n_train + n_val :]

    if args.debug:
        train_rnas = train_rnas[:256]
        val_rnas   = val_rnas[:64]
        test_rnas  = test_rnas[:64]
        print(f"DEBUG MODE: {len(train_rnas)} train, {len(val_rnas)} val, {len(test_rnas)} test RNAs.")

    def _wrap(rna_list):
        streams = []
        for pair_type in ordered_pair_types:
            ds = full_streams[pair_type]
            groups = groups_by_stream[pair_type]
            names = [nm for rna in rna_list for nm in groups.get(rna, [])]
            ids = [ds.all_residue_pairs[nm] for nm in names if nm in ds.all_residue_pairs]
            if ids:
                streams.append((pair_type, ds.subset(list_of_ids=ids)))
        return UnifiedDataset(streams) if streams else None

    train_dataset = _wrap(train_rnas)
    val_dataset   = _wrap(val_rnas) if (val_rnas and args.val_split > 0.0) else None
    test_dataset  = _wrap(test_rnas) if (test_rnas and args.test_split > 0.0) else None

    rna_groups = {"train": list(train_rnas), "val": list(val_rnas), "test": list(test_rnas)}

    n_tr = len(train_dataset) if train_dataset else 0
    n_va = len(val_dataset)   if val_dataset   else 0
    n_te = len(test_dataset)  if test_dataset  else 0
    print(f"  Unified split: {n} RNAs → "
          f"{len(train_rnas)} train ({n_tr} samples), "
          f"{len(val_rnas)} val ({n_va} samples), "
          f"{len(test_rnas)} test ({n_te} samples)")

    return train_dataset, val_dataset, test_dataset, rna_groups


def build_datasets(args):
    """Instantiate train, val, and test ResiduePairDatasets.

    The split is performed at the **RNA level**: all pairs from one RNA are
    assigned to the same split, preventing data leakage.

    Returns ``(train_dataset, val_dataset, test_dataset, rna_groups)`` where
    ``rna_groups = {"train": [...], "val": [...], "test": [...]}`` holds the
    RNA names assigned to each split.
    """
    if args.mode == "unified_encoder":
        return build_unified_datasets(args)

    if args.dataset_name is None:
        dataset_name = MODE_TO_DATA_DIR[args.mode]
    else:
        dataset_name = args.dataset_name
    dataset_path = args.data_root / dataset_name
    pair_type    = args.mode

    full_dataset = ResiduePairDataset(
        pair_type=pair_type,
        residue_pair_dataset_path=str(dataset_path),
        graph_construction=args.graph_construction,
        top_k=args.top_k,
        threshold=args.threshold,
        use_pt_cache=args.pt_cache,
        build_graph=(args.encoder_type in graph_based_encoders),
        compute_broad_atom_types=not args.input_full_atom_type,
        full_atom_type=args.input_full_atom_type,
        backbone_only=args.backbone_only,
    )

    if args.pair_subset_file is not None:
        # The selection file already assigns every pair it lists to a split, so the RNA-level
        # split below is bypassed entirely. Its blocks are cut at cumulative sample counts to
        # match a reference dataset split for split, which the 70/10/20-of-the-RNA-list rule
        # below cannot reproduce -- see subsample_nucleotide_pairs.py.
        selection = _load_splits_file(Path(args.pair_subset_file))
        subsets = {}
        for split in ("train", "val", "test"):
            names = selection[split]
            subsets[split] = full_dataset.subset(list_of_names=names) if names else None
        rna_groups = {
            split: sorted({name.split('.')[0] for name in selection[split]})
            for split in ("train", "val", "test")
        }
        print(f"  Loaded pair selection from {args.pair_subset_file}: "
              + ", ".join(
                  f"{split} {len(subsets[split]) if subsets[split] else 0} pairs "
                  f"({len(rna_groups[split])} RNAs)"
                  for split in ("train", "val", "test")))
        return subsets["train"], subsets["val"], subsets["test"], rna_groups

    if args.val_split <= 0.0 and args.test_split <= 0.0:
        return full_dataset, None, None, {"train": [], "val": [], "test": []}

    all_names = list(full_dataset.all_residue_pairs.keys())

    from collections import defaultdict
    groups: dict = defaultdict(list)
    for name in all_names:
        groups[name.split('.')[0]].append(name)

    # Deterministic ordering: sort RNA names by lex-min pair name
    ordered_rna_names = sorted(groups.keys(), key=lambda rna: min(groups[rna]))
    n = len(ordered_rna_names)

    if args.splits_file is not None and Path(args.splits_file).exists():
        loaded = _load_splits_file(Path(args.splits_file))
        train_rnas = [r for r in loaded["train"] if r in groups]
        val_rnas   = [r for r in loaded["val"]   if r in groups]
        test_rnas  = [r for r in loaded["test"]  if r in groups]
        print(f"  Loaded splits from {args.splits_file}")
    else:
        n_test  = max(1, int(n * args.test_split)) if args.test_split > 0.0 else 0
        n_val   = max(1, int(n * args.val_split))  if args.val_split  > 0.0 else 0
        n_train = n - n_val - n_test
        train_rnas = ordered_rna_names[:n_train]
        val_rnas   = ordered_rna_names[n_train : n_train + n_val]
        test_rnas  = ordered_rna_names[n_train + n_val :]

    if args.debug:
        train_rnas = train_rnas[:256]
        val_rnas   = val_rnas[:64]
        test_rnas  = test_rnas[:64]
        print(f"DEBUG MODE: {len(train_rnas)} train, {len(val_rnas)} val, {len(test_rnas)} test RNAs.")

    def _build_subset(rna_list):
        names = [name for rna in rna_list for name in groups[rna]]
        ids   = [full_dataset.all_residue_pairs[nm] for nm in names
                 if nm in full_dataset.all_residue_pairs]
        return full_dataset.subset(list_of_ids=ids) if ids else None

    train_dataset = _build_subset(train_rnas)
    val_dataset   = _build_subset(val_rnas)
    test_dataset  = _build_subset(test_rnas)

    rna_groups = {
        "train": list(train_rnas),
        "val":   list(val_rnas),
        "test":  list(test_rnas),
    }

    n_tr = len(train_dataset) if train_dataset else 0
    n_va = len(val_dataset)   if val_dataset   else 0
    n_te = len(test_dataset)  if test_dataset  else 0
    print(f"  Split: {n} RNAs → "
          f"{len(train_rnas)} train ({n_tr} samples), "
          f"{len(val_rnas)} val ({n_va} samples), "
          f"{len(test_rnas)} test ({n_te} samples)")

    return train_dataset, val_dataset, test_dataset, rna_groups


def main():
    args = parse_args()

    # The unified encoder is defined to use the equivariant equiformerv3 backbone.
    if args.mode == "unified_encoder" and args.encoder_type != "equiformerv3":
        print(f"[unified_encoder] forcing --encoder_type equiformerv3 "
              f"(was '{args.encoder_type}')")
        args.encoder_type = "equiformerv3"

    seed_everything(args.seed)
    print(f"Seed: {args.seed}")
    
    if args.num_train_samples is None and not args.weighted_sampling:
        args.num_train_samples = 350000
        args.num_val_samples = 50000
        args.num_test_samples = 100000

    # ---- Datasets --------------------------------------------------------
    print(f"Loading {args.mode} dataset from {args.data_root} …")
    train_dataset, val_dataset, test_dataset, rna_groups = build_datasets(args)
    print(f"  train: {len(train_dataset)} samples", end="")
    print("Testing __getitem__(0)...")
    item = train_dataset[0]
    print(f"Keys: {list(item.keys())}")
    print("Testing __getitem__(1)...")
    item = train_dataset[1]
    print(f"Keys: {list(item.keys())}")
    print("Dataset OK")
    if val_dataset:
        print(f"  |  val: {len(val_dataset)} samples", end="")
    if test_dataset:
        print(f"  |  test: {len(test_dataset)} samples")
    else:
        print()

    import traceback
    try:
        item = train_dataset[0]
        print(f"__getitem__(0) OK, keys: {list(item.keys())}")
    except Exception as e:
        traceback.print_exc()


    # ---- Model -----------------------------------------------------------
    model = Autoencoder(
        encoder_type=args.encoder_type,
        framework=args.framework,
        n_atom_basis=args.n_atom_basis,
        latent_dim=args.latent_dim,
        num_enc_layers=args.num_enc_layers,
        dec_hidden_dim=args.dec_hidden_dim,
        predict_residue_types=args.predict_residue_types,
        n_residues=(3 if args.mode == "unified_encoder"
                    else (1 if args.mode == "residues" else 2)),
        sample_type_conditioning=(args.mode == "unified_encoder"),
        eq_pooling=args.eq_pooling,
        eq_lmax=args.eq_lmax,
        eq_mmax=args.eq_mmax,
        eq_num_heads=args.eq_num_heads,
        eq_attn_hidden=args.eq_attn_hidden,
        eq_attn_alpha=args.eq_attn_alpha,
        eq_attn_value=args.eq_attn_value,
        eq_ffn_hidden=args.eq_ffn_hidden,
        eq_max_radius=args.threshold,
        eq_num_radial_basis=args.eq_num_radial_basis,
        eq_grad_checkpoint=args.eq_grad_checkpoint,
        d_atom=args.d_atom,
        d_model=args.d_model,
        nhead=args.nhead,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        swiglu=args.swiglu,
        backbone_only=args.backbone_only,
        vq_codebook_size=args.codebook_size,
        vq_dim=args.vq_dim,
        vq_num_codebooks=args.vq_num_codebooks,
        vq_beta=args.vq_beta,
        vq_ema=args.vq_ema,
        vq_ema_decay=args.vq_ema_decay,
        vq_restart_dead_codes=args.vq_restart_dead_codes,
        fsq_levels=_parse_fsq_levels(args.fsq_levels),
        fsq_input_norm=args.fsq_input_norm,
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {n_params:,} trainable parameters")
    if args.framework == "vae":
        print(f"Framework: vae  (w_kl={args.w_kl}, warmup={args.kl_warmup_epochs} epochs)")
    elif args.framework == "vq_vae":
        print(f"Framework: vq_vae  ({args.vq_num_codebooks} × {args.codebook_size} codes "
              f"over vq_dim={args.vq_dim}, beta={args.vq_beta}, "
              f"{'EMA' if args.vq_ema else 'codebook-loss'} updates)")
    elif args.framework == "fsq":
        _lv = _parse_fsq_levels(args.fsq_levels)
        import math as _math
        _vocab = _math.prod(_lv)
        print(f"Framework: fsq  (levels={_lv} -> {_vocab} codes, "
              f"{_math.log2(_vocab):.2f} bits/sample, {len(_lv)} channels, "
              f"input_norm={args.fsq_input_norm})")
    if args.denoise:
        print(f"Denoising augmentation: {args.denoise_frac:.0%} of atoms, "
              f"coord sigma={args.denoise_coord_sigma} A, "
              f"type masking={'on' if args.denoise_mask_types else 'off'}")

    # ---- Checkpoint dir ----------------------------------------------------
    if args.run_name is not None:
        checkpoint_dir = args.checkpoint_dir / args.mode / args.run_name
    else:
        i = 0
        subfolder = f"{args.mode}_0"
        checkpoint_dir = args.checkpoint_dir / subfolder
        while os.path.exists(checkpoint_dir):
            i += 1
            subfolder = f"{args.mode}_{i}"
            checkpoint_dir = args.checkpoint_dir / subfolder

    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # ---- Resume state --------------------------------------------------
    # resume_state: full latest.pt dict (model/optimizer/scheduler/epoch/
    # wandb_run_id), used to restore the Trainer and W&B run.
    # resume_best_val_loss: best val loss seen so far (from best.pt, which is
    # only overwritten on improvement), so the resumed run doesn't treat a
    # worse `latest` epoch as a new best and clobber a better checkpoint.
    resume_state = None
    resume_best_val_loss = None
    if args.resume:
        if args.run_name is None:
            raise ValueError(
                "--resume requires --run_name so the checkpoint directory "
                "resolves to the same path as the crashed run."
            )
        latest_path = checkpoint_dir / "latest.pt"
        best_path = checkpoint_dir / "best.pt"
        if latest_path.exists():
            resume_state = torch.load(latest_path, map_location="cpu", weights_only=False)
            resume_best_val_loss = resume_state["val_loss"]
            if best_path.exists():
                resume_best_val_loss = torch.load(best_path, map_location="cpu", weights_only=False)["val_loss"]
            print(f"--resume: found checkpoint at {latest_path} "
                  f"(epoch {resume_state['epoch']}, val_loss {resume_state['val_loss']:.4f}); "
                  f"resuming from epoch {resume_state['epoch'] + 1}, "
                  f"best val_loss so far {resume_best_val_loss:.4f}.")
        else:
            print(f"--resume was given but no checkpoint found at {latest_path}; "
                  f"starting a fresh run.")

    # ---- Logger ----------------------------------------------------------
    logger = WandbLogger(
        entity=args.wandb_entity,
        project=args.wandb_project,
        run_name=args.run_name or f"RNAcoder-{args.mode}",
        config=vars(args),
        disabled=not args.wandb,
        run_id=resume_state.get("wandb_run_id") if resume_state else None,
    )

    # ---- Trainer ---------------------------------------------------------

    # Write splits file
    if args.splits_file is not None:
        splits_out = Path(args.splits_file)
        if not splits_out.exists():
            _write_splits_file(splits_out, rna_groups)
    else:
        _write_splits_file(checkpoint_dir / "splits.txt", rna_groups)

    trainer = Trainer(
        model=model,
        train_dataset=train_dataset,
        mode=args.mode,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        lr=args.lr,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_epochs=args.max_epochs,
        checkpoint_dir=checkpoint_dir,
        patience=args.patience,
        logger=logger,
        device=args.device,
        log_every=args.log_every,
        weighted_sampling=args.weighted_sampling,
        num_train_samples=args.num_train_samples,
        num_val_samples=args.num_val_samples,
        epoch_size=args.epoch_size,
        val_epoch_size=args.val_epoch_size,
        test_epoch_size=args.test_epoch_size,
        num_test_samples=args.num_test_samples,
        loss_weights={
            "w_coords":       args.w_coords,
            "w_atom_type":    args.w_atom_type,
            "w_residue_type": args.w_residue_type,
        },
        focal=args.focal,
        focal_gamma=args.focal_gamma,
        timed=args.timed,
        metric_names=args.metrics,
        intra_epoch_logs=args.intra_epoch_logs,
        persistent_workers=args.persistent_workers,
        no_training=args.no_training,
        input_full_atom_type=args.input_full_atom_type,
        output_broad_atom_type=args.output_broad_atom_type,
        random_atom_mask=args.random_atom_mask,
        use_kabsch=args.kabsch,
        seed=args.seed,
        framework=args.framework,
        w_kl=args.w_kl,
        kl_warmup_epochs=args.kl_warmup_epochs,
        denoise=args.denoise,
        denoise_frac=args.denoise_frac,
        denoise_coord_sigma=args.denoise_coord_sigma,
        denoise_mask_types=args.denoise_mask_types,
        resume_state=resume_state,
        resume_best_val_loss=resume_best_val_loss,
    )

    # Print W&B run ID so it can be used to resume if the job crashes
    if logger.run_id:
        print(f"W&B run ID: {logger.run_id}  (pass to wandb.init to resume)")

    trainer.fit()


if __name__ == "__main__":
    main()
