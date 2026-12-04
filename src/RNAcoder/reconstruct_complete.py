"""Run the autoencoder once per batch and simultaneously save reconstructions,
latent embeddings, and RMSD scores — combining ``reconstruct.py``,
``embed.py``, and ``score_reconstructions.py`` into a single pass.

Running those three scripts back-to-back wastes work:

1. ``reconstruct.py`` runs ``model(enc_input)`` (encoder + decoder) and saves
   per-pair ``.pt`` reconstructions.
2. ``embed.py`` runs the encoder *again* on the same data to save latent
   vectors.
3. ``score_reconstructions.py`` re-reads every reconstruction ``.pt`` from
   disk to compute RMSD.

Here, each batch is encoded once (``z = model.encode(enc_input)``).  ``z`` is
stored for every sample.  The decoder is run **only** for the 10 benchmark
samples (5 easy + 5 hard, selected by fixed biological criteria before the
loop); all other samples skip the decoder entirely.

Outputs
-------
Embeddings      — ``embeddings/<model_name>/<rna_name>/<mode>.pt``  (all samples)
Reconstructions — ``reconstructions/<mode>/<model_name>/<rna_name>/<pair_name>.pt``
                   (benchmark samples only)
CIFs            — ``cif_reconstructions/<model_name>/<pair_name>.cif``
                   (benchmark samples only, always)
Scores          — ``scores/<mode>/<model_name>.csv``  (benchmark samples only)
Dashboard       — ``dashboard/<model_name>/``
    umap_lw.png              UMAP of latent space coloured by LW family
    iso_vs_emb_iso_mat.png   Isostericity index vs cosine similarity
    iso_vs_emb_idi_mat.png   Isodiscrepancy index vs cosine similarity
    performance_summary.txt  Reconstruction quality + evolutionary relevance

Usage::

    python src/RNAcoder/reconstruct_complete.py \\
        --model_name my_run \\
        --dataset_path data/base_pairs_dataset_nr_5A \\
        --mode base_pairs
"""

from __future__ import annotations

import argparse
import datetime
import importlib.util
import json
import math
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless rendering; must precede any pyplot import

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from torch.utils.data import DataLoader
from tqdm import tqdm

from RNAcoder.constants import SEEDS
from RNAcoder.dataset import ResiduePairDataset, _pyg_collate
from RNAcoder.evaluation.isostericity_eval import _run_isostericity_evolution_plot
from RNAcoder.models.encoders import TransformerInput
from RNAcoder.reconstruct import _parse_hparams, load_model
from RNAcoder.score_reconstructions import _write_cif_for_pt
from RNAcoder.utils.isodiscrepancy import compute_isodiscrepancy_index

_REPO_ROOT = Path(__file__).resolve().parents[2]

# Fixed dataset that contains the ribosomal RNA base pairs used in evolutionary alignment.
# These RNAs are not present in the regular --dataset, so they are loaded separately.
_RIBO_DATASET_PATH = _REPO_ROOT / "data" / "ribosome_alignment_base_pairs"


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
) -> bool:
    """Compute test-set embeddings from splits.txt and save to *test_embeddings_dir*.

    Returns True on success, False if splits.txt is missing or has no test RNAs.
    """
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

        z = model.encode(enc_input).cpu()

        for i, pair_name in enumerate(batch_names):
            rna_name = pair_name.split(".")[0]
            embeddings_by_rna.setdefault(rna_name, {})[pair_name] = z[i]

    test_embeddings_dir.mkdir(parents=True, exist_ok=True)
    for rna_name, emb_dict in embeddings_by_rna.items():
        out_dir = test_embeddings_dir / rna_name
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(emb_dict, out_dir / f"{args.mode}.pt")

    print(f"[Test embeddings] Saved to {test_embeddings_dir} ({len(test_names)} samples)")
    return True

# ---------------------------------------------------------------------------
# Inference + embedding + scoring (single pass)
# ---------------------------------------------------------------------------

@torch.no_grad()
def reconstruct_embed_score(args) -> None:
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"Device: {device}")

    # ---- Derived paths ------------------------------------------------------
    _debug_suffix        = "_debug" if args.debug else ""
    checkpoint           = Path("checkpoints") / args.mode / args.model_name / "best.pt"
    output_dir           = Path("reconstructions") / args.mode / f"{args.model_name}{_debug_suffix}"
    # _all_modifications: matches the GNN-tasks dataset read below and the token paths
    # run_one_exp.py --all_modifications looks up.
    gnn_tasks_output_dir = Path("embeddings") / f"GNN_tasks_{args.model_name}_all_modifications{_debug_suffix}"
    ribosome_output_dir  = Path("embeddings") / f"ribosome_{args.model_name}{_debug_suffix}"
    test_embeddings_dir  = Path("embeddings") / f"test_set_{args.model_name}{_debug_suffix}"
    dashboard_dir        = Path("dashboard") / f"{args.model_name}{_debug_suffix}"
    cif_output_dir       = Path("cif_reconstructions") / f"{args.model_name}{_debug_suffix}"

    sampling_index_path = args.dataset_path / "sampling_index.json"

    # ---- Resolve encoder_type from checkpoint before building dataset -------
    _ckpt_meta = torch.load(checkpoint, map_location="cpu", weights_only=True)
    encoder_type = _ckpt_meta["model_config"]["encoder_type"]
    latent_dim = _ckpt_meta["model_config"]["latent_dim"]

    # ---- Dataset ------------------------------------------------------------
    dataset = ResiduePairDataset(
        pair_type=args.mode,
        residue_pair_dataset_path=str(args.dataset_path),
        build_graph=(encoder_type in ("painn", "egnn", "equiformerv3")),
    )

    # Load the dedicated ribosome dataset (base_pairs mode only).
    # ribosome_alignment_pdb_ids are absent from the regular --dataset, so we
    # maintain a separate ResiduePairDataset for them and merge at the name level.
    ribosome_dataset = None
    if args.mode == "base_pairs" and _RIBO_DATASET_PATH.exists():
        ribosome_dataset = ResiduePairDataset(
            pair_type=args.mode,
            residue_pair_dataset_path=str(_RIBO_DATASET_PATH),
            build_graph=(encoder_type in ("painn", "egnn", "equiformerv3")),
        )
        print(f"[Ribosome dataset] {len(ribosome_dataset.all_residue_pairs)} pairs loaded from {_RIBO_DATASET_PATH}")

    _meta_path = Path(args.dataset_path) / "metadata.json"
    _threshold = 5.0
    if _meta_path.exists():
        with open(_meta_path) as _mf:
            _threshold = json.load(_mf).get("threshold", 5.0)
    _threshold_int = int(_threshold)

    # Load the dedicated GNN tasks dataset (all RNAs of the GNN tasks), in its
    # _all_modifications variant: the one shipped in the data release. It is the sole
    # source for task RNA embeddings, including RNAs absent from the non-redundant main
    # dataset and RNAs that require symmetric chains. Its residues without an RNATOM37
    # entry only carry an atom graph, so only equiformerv3 encoders can encode it.
    _gnn_tasks_path = _REPO_ROOT / "data" / f"{args.mode}_dataset_{_threshold_int}A_GNN_tasks_all_modifications"
    gnn_tasks_dataset = None
    if encoder_type != "equiformerv3":
        print(f"[GNN tasks dataset] {encoder_type} encoder cannot encode {_gnn_tasks_path.name} "
              "(needs equiformerv3) — skipping")
    elif _gnn_tasks_path.exists():
        gnn_tasks_dataset = ResiduePairDataset(
            pair_type=args.mode,
            residue_pair_dataset_path=str(_gnn_tasks_path),
            build_graph=(encoder_type in ("painn", "egnn", "equiformerv3")),
        )
        print(f"[GNN tasks dataset] {len(gnn_tasks_dataset.all_residue_pairs)} pairs loaded from {_gnn_tasks_path}")
    else:
        print(f"[GNN tasks dataset] Path not found: {_gnn_tasks_path} — skipping")

    # ---- Model --------------------------------------------------------------
    hparams = _parse_hparams(args.hparams) if args.hparams else None
    model   = load_model(checkpoint, device, hparams=hparams)
    print(f"Loaded {model.encoder_type} autoencoder from {checkpoint}")

    # ---- Split metrics (written by training loop) ---------------------------
    split_metrics_path = checkpoint.parent / "split_metrics.json"
    split_metrics: dict | None = None
    if split_metrics_path.exists():
        with open(split_metrics_path) as _f:
            split_metrics = json.load(_f)
        print(f"Loaded split_metrics.json from {split_metrics_path}")

    # ---- Sampling index (optional, for score metadata) ----------------------
    index: dict = {}
    if sampling_index_path.exists():
        with open(sampling_index_path) as f:
            index = json.load(f)

    # ---- Output dirs --------------------------------------------------------
    # Only when Phase 1 will encode into it: run_one_exp.py treats an existing
    # GNN_tasks_<model>_all_modifications/ as complete, so an empty one would make it
    # silently train without tokens.
    if gnn_tasks_dataset is not None:
        gnn_tasks_output_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "base_pairs" and ribosome_dataset is not None:
        ribosome_output_dir.mkdir(parents=True, exist_ok=True)

    # ── Test set embeddings (primary source for viz/benchmarks) ─────────────
    # Written by training (train.py).  If missing, generate with
    # --compute_test_embeddings.  viz_dir always points to this directory.
    if not (test_embeddings_dir.exists() and any(test_embeddings_dir.iterdir())):
        if args.compute_test_embeddings:
            _compute_and_save_test_embeddings(args, dataset, model, device, test_embeddings_dir)
        else:
            print(
                f"[Test embeddings] Not found at {test_embeddings_dir}. "
                "Pass --compute_test_embeddings to generate them, "
                "or re-run training (train.py saves them automatically)."
            )
    test_embeddings_available = test_embeddings_dir.exists() and any(test_embeddings_dir.iterdir())
    viz_dir = test_embeddings_dir
    if test_embeddings_available:
        print(f"[Embeddings] Test-set embeddings available at {viz_dir}")
    else:
        print(f"[Embeddings] WARNING: test-set embeddings not found — visualization and benchmark will be skipped.")

    # ── Phase 1: GNN tasks encoding ─────────────────────────────────────────
    # Completely independent from the test-set/main dataset: the GNN tasks
    # dataset contains complete RNAs (with symmetric units) and must not be
    # mixed with the non-redundant generic dataset.
    if gnn_tasks_dataset is not None:
        _gnn_all_names = list(gnn_tasks_dataset.all_residue_pairs.keys())
        if args.debug:
            _gnn_all_names = _gnn_all_names[:20]
        if not args.recompute:
            _gnn_skip_rna_set: set[str] = {
                n.split(".")[0] for n in _gnn_all_names
                if (gnn_tasks_output_dir / n.split(".")[0] / f"{args.mode}.pt").exists()
            }
            _gnn_names_to_encode = [n for n in _gnn_all_names if n.split(".")[0] not in _gnn_skip_rna_set]
            if _gnn_skip_rna_set:
                print(
                    f"[GNN tasks] {len(_gnn_skip_rna_set)} RNA(s) already encoded — "
                    f"encoding {len(_gnn_names_to_encode)} of {len(_gnn_all_names)} pairs."
                )
        else:
            _gnn_names_to_encode = _gnn_all_names

        if _gnn_names_to_encode:
            _gnn_pair_count: dict[str, int]                            = Counter(n.split(".")[0] for n in _gnn_names_to_encode)
            _gnn_pair_processed: dict[str, int]                        = defaultdict(int)
            _gnn_written: set[str]                                     = set()
            _gnn_emb_by_rna: dict[str, dict[str, torch.Tensor]]       = defaultdict(dict)

            _gnn_ids    = [gnn_tasks_dataset.all_residue_pairs[n] for n in _gnn_names_to_encode]
            _gnn_subset = gnn_tasks_dataset.subset(list_of_ids=_gnn_ids)
            _gnn_loader = DataLoader(
                _gnn_subset,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                persistent_workers=(args.num_workers > 0),
                collate_fn=_pyg_collate,
            )
            _gnn_name_iter = iter(_gnn_names_to_encode)
            for batch in tqdm(_gnn_loader, desc="[GNN tasks] Encoding"):
                B               = batch["coords"].shape[0]
                batch_names     = [next(_gnn_name_iter) for _ in range(B)]
                coords_true     = batch["coords"].to(device)
                atom_mask       = batch["atom_mask"].to(device)
                atom_types_true = batch["atom_types"].to(device)
                if model.encoder_type in ("painn", "egnn", "equiformerv3"):
                    enc_input = batch["graph"].to(device)
                else:
                    enc_input = TransformerInput(coords=coords_true, atom_types=atom_types_true, atom_mask=atom_mask)
                z_cpu = model.encode(enc_input).cpu()
                for i, pair_name in enumerate(batch_names):
                    rna_name = pair_name.split(".")[0]
                    _gnn_emb_by_rna[rna_name][pair_name] = z_cpu[i]
                    _gnn_pair_processed[rna_name] += 1
                    if (_gnn_pair_processed[rna_name] == _gnn_pair_count.get(rna_name, 0)
                            and rna_name not in _gnn_written):
                        _out = gnn_tasks_output_dir / rna_name
                        _out.mkdir(parents=True, exist_ok=True)
                        torch.save(_gnn_emb_by_rna[rna_name], _out / f"{args.mode}.pt")
                        _gnn_written.add(rna_name)
                        del _gnn_emb_by_rna[rna_name]
            print(f"[GNN tasks] Embeddings written to {gnn_tasks_output_dir} ({len(_gnn_written)} RNA(s)).")
        else:
            print(f"[GNN tasks] All embeddings already exist in {gnn_tasks_output_dir} — skipping.")

    # ── Phase 1b: Ribosome encoding (base_pairs only) ───────────────────────
    if args.mode == "base_pairs" and ribosome_dataset is not None:
        _ribo_all_names = list(ribosome_dataset.all_residue_pairs.keys())
        if args.debug:
            _ribo_all_names = _ribo_all_names[:20]
        if not args.recompute:
            _ribo_skip_rna_set: set[str] = {
                n.split(".")[0] for n in _ribo_all_names
                if (ribosome_output_dir / n.split(".")[0] / f"{args.mode}.pt").exists()
            }
            _ribo_names_to_encode = [n for n in _ribo_all_names if n.split(".")[0] not in _ribo_skip_rna_set]
        else:
            _ribo_names_to_encode = _ribo_all_names

        if _ribo_names_to_encode:
            _ribo_pair_count: dict[str, int]                            = Counter(n.split(".")[0] for n in _ribo_names_to_encode)
            _ribo_pair_processed: dict[str, int]                        = defaultdict(int)
            _ribo_written: set[str]                                     = set()
            _ribo_emb_by_rna: dict[str, dict[str, torch.Tensor]]       = defaultdict(dict)

            _ribo_ids    = [ribosome_dataset.all_residue_pairs[n] for n in _ribo_names_to_encode]
            _ribo_subset = ribosome_dataset.subset(list_of_ids=_ribo_ids)
            _ribo_loader = DataLoader(
                _ribo_subset,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                persistent_workers=(args.num_workers > 0),
                collate_fn=_pyg_collate,
            )
            _ribo_name_iter = iter(_ribo_names_to_encode)
            for batch in tqdm(_ribo_loader, desc="[Ribosome] Encoding"):
                B               = batch["coords"].shape[0]
                batch_names     = [next(_ribo_name_iter) for _ in range(B)]
                coords_true     = batch["coords"].to(device)
                atom_mask       = batch["atom_mask"].to(device)
                atom_types_true = batch["atom_types"].to(device)
                if model.encoder_type in ("painn", "egnn", "equiformerv3"):
                    enc_input = batch["graph"].to(device)
                else:
                    enc_input = TransformerInput(coords=coords_true, atom_types=atom_types_true, atom_mask=atom_mask)
                z_cpu = model.encode(enc_input).cpu()
                for i, pair_name in enumerate(batch_names):
                    rna_name = pair_name.split(".")[0]
                    _ribo_emb_by_rna[rna_name][pair_name] = z_cpu[i]
                    _ribo_pair_processed[rna_name] += 1
                    if (_ribo_pair_processed[rna_name] == _ribo_pair_count.get(rna_name, 0)
                            and rna_name not in _ribo_written):
                        _out = ribosome_output_dir / rna_name
                        _out.mkdir(parents=True, exist_ok=True)
                        torch.save(_ribo_emb_by_rna[rna_name], _out / f"{args.mode}.pt")
                        _ribo_written.add(rna_name)
                        del _ribo_emb_by_rna[rna_name]
            print(f"[Ribosome] Embeddings written to {ribosome_output_dir} ({len(_ribo_written)} RNA(s)).")
        else:
            print(f"[Ribosome] All embeddings already exist in {ribosome_output_dir} — skipping.")

    # ── Accumulators: load from test-set embeddings ──────────────────────────
    # embeddings_by_rna is populated from test_embeddings_dir (written by training).
    # coords_by_name / atom_masks_by_name are loaded on demand for
    # _compute_instance_correlations (base_pairs only).
    embeddings_by_rna: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
    coords_by_name: dict[str, np.ndarray]     = {}
    atom_masks_by_name: dict[str, np.ndarray] = {}

    _idi_scatter_png = dashboard_dir / "idi_vs_cosine_distance.png"
    _need_instance_correlations = args.visualization and args.mode == "base_pairs" and (
        args.recompute or not _idi_scatter_png.exists()
    )

    if test_embeddings_available:
        for _rna_dir in sorted(test_embeddings_dir.iterdir()):
            if not _rna_dir.is_dir():
                continue
            _emb_file = _rna_dir / f"{args.mode}.pt"
            if _emb_file.exists():
                _emb_dict = torch.load(_emb_file, map_location="cpu", weights_only=True)
                embeddings_by_rna[_rna_dir.name].update(_emb_dict)

        if _need_instance_correlations:
            _n_subsample = 500
            _test_names_for_coords = [
                n
                for rna_embs in embeddings_by_rna.values()
                for n in rna_embs
                if n in dataset.all_residue_pairs
            ]
            _rng_coord = np.random.default_rng(42)
            if len(_test_names_for_coords) > _n_subsample:
                _sel = sorted(
                    _rng_coord.choice(len(_test_names_for_coords), size=_n_subsample, replace=False).tolist()
                )
                _test_names_for_coords = [_test_names_for_coords[i] for i in _sel]
            if _test_names_for_coords:
                _coord_ids    = [dataset.all_residue_pairs[n] for n in _test_names_for_coords]
                _coord_subset = dataset.subset(list_of_ids=_coord_ids)
                _coord_loader = DataLoader(
                    _coord_subset,
                    batch_size=args.batch_size,
                    shuffle=False,
                    num_workers=args.num_workers,
                    persistent_workers=(args.num_workers > 0),
                    collate_fn=_pyg_collate,
                )
                _coord_name_iter = iter(_test_names_for_coords)
                for batch in tqdm(_coord_loader, desc="Loading coords for IDI correlation"):
                    B           = batch["coords"].shape[0]
                    batch_names = [next(_coord_name_iter) for _ in range(B)]
                    coords_cpu  = batch["coords"].numpy()
                    mask_cpu    = batch["atom_mask"].numpy()
                    for i, pair_name in enumerate(batch_names):
                        coords_by_name[pair_name]    = coords_cpu[i]
                        atom_masks_by_name[pair_name] = mask_cpu[i]

    # ── Benchmark pairs — selected from test-set embeddings ───────────────────
    # Selection is deterministic and model-independent (fixed seed), enabling
    # fair comparison across checkpoints.
    _benchmark_candidates = (
        set(_load_names_from_embeddings_dir(viz_dir, args.mode))
        if test_embeddings_available else set()
    )
    easy_ids, hard_ids = _select_benchmark_pairs(_benchmark_candidates, args.mode, index)
    benchmark_set = set(easy_ids + hard_ids)
    print(f"[Benchmark] Easy: {easy_ids}")
    print(f"[Benchmark] Hard: {hard_ids}")

    # ── UMAP sample list — exclusively from viz_dir names ─────────────────────
    # Both static and interactive UMAPs show the same fixed sample list, drawn
    # only from the RNAcoder test split (viz_dir).  rna_site / rna_prot /
    # ribosome names are never included.
    if args.visualization and sampling_index_path.exists() and test_embeddings_available:
        viz_names = _load_names_from_embeddings_dir(viz_dir, args.mode)
        umap_samples_path = dashboard_dir / "umap_samples.json"
        if umap_samples_path.exists():
            saved = json.loads(umap_samples_path.read_text())
            viz_name_set = set(viz_names)
            umap_names: list[str] = [n for n in saved if n in viz_name_set]
            print(
                f"[UMAP samples] Loaded {len(umap_names)} pre-saved samples "
                f"from {umap_samples_path} "
                f"({len(saved) - len(umap_names)} skipped — not in viz_dir)"
            )
        else:
            umap_names = _select_umap_samples(viz_names, sampling_index_path, args.mode)
            dashboard_dir.mkdir(parents=True, exist_ok=True)
            umap_samples_path.write_text(json.dumps(umap_names, indent=2))
            print(
                f"[UMAP samples] {len(umap_names)} samples selected from "
                f"{len(viz_names)} test-set embeddings → {umap_samples_path}"
            )
        decode_set = benchmark_set | set(umap_names)
    else:
        umap_names = []
        decode_set = benchmark_set

    # ── Pre-load z from embeddings on disk — no encoder call ──────────────────
    # Both UMAP display and benchmark pairs use z from test_embeddings_dir.
    z_from_disk: dict[str, torch.Tensor] = {}
    _emb_source: dict[str, Path] = {n: test_embeddings_dir for n in (set(umap_names) | benchmark_set)}

    _by_file: dict[Path, list[str]] = defaultdict(list)
    for n, emb_dir in _emb_source.items():
        _by_file[emb_dir / n.split(".")[0] / f"{args.mode}.pt"].append(n)

    for emb_file, names_in_file in _by_file.items():
        if not emb_file.exists():
            continue
        emb_dict = torch.load(emb_file, map_location="cpu", weights_only=True)
        for name in names_in_file:
            if name in emb_dict:
                z_from_disk[name] = emb_dict[name]

    _missing_z = decode_set - set(z_from_disk)
    if _missing_z:
        print(f"[Decode set] Warning: {len(_missing_z)} names have no z on disk — skipped.")
    print(
        f"[Decode set] Benchmark: {len(benchmark_set)}, "
        f"UMAP display: {len(umap_names)}, "
        f"z loaded from disk: {len(z_from_disk)}"
    )

    # ── Phase 2: decode from z on disk (DataLoader for ground truth only) ─────
    # Benchmark and UMAP display samples are all from the test set (main dataset).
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

                coords_true        = batch["coords"].to(device)
                atom_mask          = batch["atom_mask"].to(device)
                atom_types_true    = batch["atom_types"].to(device)
                residue_types_true = batch["residue_types"].to(device)

                if model.predict_residue_types:
                    coords_pred_b, broad_pred_b, mod_pred_b, at_pred_b = model.decode(z_batch)
                    broad_argmax     = broad_pred_b.argmax(dim=-1)  # (B, n_residues) in [0,4]
                    mod_argmax       = mod_pred_b.argmax(dim=-1)    # (B, n_residues) in [0,18]
                    res_types_pred_b = torch.where(broad_argmax == 4, mod_argmax + 4, broad_argmax).cpu()
                else:
                    coords_pred_b, at_pred_b = model.decode(z_batch)
                    res_types_pred_b = residue_types_true.cpu()

                coords_pred_b          = coords_pred_b.cpu()
                at_pred_idx_b          = at_pred_b.argmax(dim=-1).cpu()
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

    # ---- Dashboard ----------------------------------------------------------
    dashboard_metrics: dict = {}
    if args.visualization:
        dashboard_metrics = _generate_dashboard(
            args                    = args,
            model_name              = args.model_name,
            mode                    = args.mode,
            checkpoint              = checkpoint,
            dashboard_dir           = dashboard_dir,
            viz_dir                 = viz_dir,
            sampling_index_path     = sampling_index_path,
            embeddings_by_rna       = embeddings_by_rna,
            coords_by_name          = coords_by_name,
            atom_masks_by_name      = atom_masks_by_name,
            index                   = index,
            reconstruction_dir      = output_dir,
            easy_ids                = easy_ids,
            hard_ids                = hard_ids,
            cif_output_dir          = cif_output_dir,
            split_metrics           = split_metrics,
            umap_names              = umap_names,
            recompute               = args.recompute,
            ribosome_embeddings_dir = ribosome_output_dir,
        ) or {}

    # ---- GNN downstream evaluation (optional) --------------------------------
    gnn_results: dict | None = None
    if args.run_gnn:
        gnn_results = _run_gnn_evaluation(
            args         = args,
            model_name   = args.model_name,
            mode         = args.mode,
            latent_dim = latent_dim,
            dashboard_dir= dashboard_dir,
        )

    # ---- Update LaTeX results tables (skipped in debug mode) ----------------
    if not args.debug:
        if args.run_gnn:
            _save_gnn_baseline_entry(mode=args.mode)
        _update_results_tables(
            model_name        = args.model_name,
            mode              = args.mode,
            model_config      = _ckpt_meta.get("model_config", {}),
            split_metrics     = split_metrics,
            dashboard_metrics = dashboard_metrics,
            gnn_results       = gnn_results,
            display_name      = getattr(args, "display_name", None) or None,
        )


# ---------------------------------------------------------------------------
# UMAP sample selection
# ---------------------------------------------------------------------------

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


def _select_umap_samples(
    all_names: list[str],
    sampling_index_path: Path,
    mode: str,
    plot_cap: int = 300,
    seed: int = 42,
) -> list[str]:
    """
    Deterministically select the fixed list of samples to display on the
    interactive UMAP.

    Replicates the stratified subsampling from
    ``visualize_latent_space_interactive.run_interactive`` (up to *plot_cap*
    samples per primary-criterion class, using the same fixed seed=42).
    The result is model-independent given the same *all_names* ordering and
    *sampling_index_path*, so the list can be computed before running the
    decoder and saved to disk as a stable reference.

    For ``mode == "residues"``, samples are re-stratified by nucleotide type
    with a water-filled per-class cap (via ``vls.water_filling_caps`` /
    ``vls.subsample_for_plot``), mirroring
    ``visualize_latent_space[_interactive].py``: rare modified-residue
    families are kept in full, common ones are capped, and standard bases
    (A/U/C/G) are capped hardest of all — while the total sample-list size
    stays the same as the plain per-class cap on the primary criterion would
    have produced.
    """
    vls = _load_module(
        _REPO_ROOT / "latent_space_analysis" / "visualize_latent_space.py"
    )
    color_by_options  = vls.COLOR_BY_PER_MODE.get(mode, ["lw"])
    primary_criterion = color_by_options[0]
    labels = vls.load_labels_by(sampling_index_path, primary_criterion)

    fam_arr = np.array([labels.get(n, "unknown") for n in all_names])

    selection_key = None
    selection_caps = None
    if mode == "residues":
        nt_type_map = vls.load_labels_by(sampling_index_path, "nt_type")
        nt_type_labels = [nt_type_map.get(n, "unknown") for n in all_names]
        nt_type_counts: dict = defaultdict(int)
        for lbl in nt_type_labels:
            nt_type_counts[lbl] += 1
        fam_counts: dict = defaultdict(int)
        for f in fam_arr:
            fam_counts[f] += 1
        budget = sum(min(c, plot_cap) for c in fam_counts.values())
        selection_key = nt_type_labels
        selection_caps = vls.water_filling_caps(nt_type_counts, budget)

    idx_as_2d = np.arange(len(all_names)).reshape(-1, 1)
    kept_idx_2d, _ = vls.subsample_for_plot(
        idx_as_2d, fam_arr.tolist(), plot_cap, seed,
        selection_key=selection_key, selection_caps=selection_caps,
    )
    return [all_names[i] for i in kept_idx_2d[:, 0]]


# ---------------------------------------------------------------------------
# Benchmark pair selection and visualization
# ---------------------------------------------------------------------------

# LW families ordered rarest-first, used as hard fallback when modified pairs are scarce.
_RARE_LW_FALLBACK = ["cHH", "cHS", "cSH", "cHW", "cWH", "cSW", "cWS", "tWW", "tHH", "tHW"]

# Secondary-structure element values (forgi annotations) treated as "hard" (complex geometry).
_HARD_SEC_ELEMENTS = {"junction", "internal", "hairpin", "tertiary"}
# Backward-compat: old datasets used "context" key with "stem"/"loop"/"tertiary".
_SEC_KEY_ALIASES = ("secondary_element", "context")


def _sec_element(meta: dict) -> str:
    """Return the secondary-element string from a sampling_index entry, whichever key is used."""
    for key in _SEC_KEY_ALIASES:
        if key in meta:
            return meta[key]
    return ""


def _select_benchmark_pairs(
    available: set[str],
    mode: str,
    index: dict,
    n: int = 5,
    seed: int = 42,
) -> tuple[list[str], list[str]]:
    """
    Select n easy and n hard benchmark pairs using biological criteria only.

    The selection is deterministic (fixed seed) and model-independent — the same
    pairs are chosen for every model run on the same dataset, enabling fair
    visual comparison across checkpoints.

    Criteria
    --------
    base_pairs:
      Easy = cWW Watson-Crick family, both nucleotides canonical (not modified).
             Rationale: cWW is the most abundant (~75 %) and structurally most
             regular family; autoencoders should reconstruct it most reliably.
      Hard = any modified nucleotide(s) present.
             Rationale: modified nucleotides are rare (<1 %) and carry unusual
             chemistry/geometry that is hardest to generalise.
             Fallback (if fewer than n modified pairs available): rare non-canonical
             LW families (cHH, cHS, cSH, …).

    residues / backbone:
      Easy = not modified AND secondary_element == "stem" (most regular geometry).
      Hard = modified nucleotide.
             Fallback: complex forgi secondary-structure elements
             (junction, internal, hairpin, tertiary).
    """
    rng = np.random.default_rng(seed)

    def _pick_n(candidates: list[str]) -> list[str]:
        candidates = sorted(candidates)
        if len(candidates) <= n:
            return candidates
        idx = sorted(rng.choice(len(candidates), size=n, replace=False).tolist())
        return [candidates[i] for i in idx]

    if mode == "base_pairs":
        easy = [
            name for name in available
            if index.get(name, {}).get("LW") == "cWW"
            and not index.get(name, {}).get("is_modified", False)
        ]
        hard = [
            name for name in available
            if index.get(name, {}).get("is_modified", False)
        ]
        if len(hard) < n:
            hard_set = set(hard)
            for fam in _RARE_LW_FALLBACK:
                extra = [
                    name for name in available
                    if index.get(name, {}).get("LW") == fam and name not in hard_set
                ]
                hard.extend(extra)
                hard_set.update(extra)
                if len(hard) >= n:
                    break
    else:
        easy = [
            name for name in available
            if not index.get(name, {}).get("is_modified", False)
            and _sec_element(index.get(name, {})) == "stem"
        ]
        hard = [
            name for name in available
            if index.get(name, {}).get("is_modified", False)
        ]
        if len(hard) < n:
            hard_set = set(hard)
            extra = [
                name for name in available
                if _sec_element(index.get(name, {})) in _HARD_SEC_ELEMENTS
                and name not in hard_set
            ]
            hard.extend(extra)

    return _pick_n(easy), _pick_n(hard)


def _render_cif_with_pymol(cif_path: Path, png_path: Path, mode: str) -> bool:
    """
    Render a CIF file to PNG using PyMOL in headless (-c) mode.
    Returns True on success, False if PyMOL is unavailable or fails.
    """
    import subprocess

    if mode == "residues":
        color_cmds = "color red, chain A; color green, chain C"
    else:
        color_cmds = "color red, chain A+B; color green, chain C+D"

    script = (
        f"{color_cmds}; show sticks; hide lines; "
        f"bg_color white; zoom all; "
        f"ray 800,600; png {png_path.resolve()}, dpi=100; quit"
    )

    result = subprocess.run(
        ["pymol", "-c", str(cif_path.resolve()), "-d", script],
        capture_output=True,
        text=True,
        timeout=120,
    )


def _placeholder_png(png_path: Path, label: str, bg_color: str) -> None:
    """Write a coloured placeholder PNG when PyMOL is unavailable."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4, 3))
    ax.set_facecolor(bg_color)
    ax.text(
        0.5, 0.5,
        f"PyMOL unavailable\n\n{label}",
        ha="center", va="center", fontsize=8,
        transform=ax.transAxes,
    )
    ax.axis("off")
    fig.savefig(png_path, dpi=72, bbox_inches="tight")
    plt.close(fig)


def _assemble_benchmark_grid(
    easy_pngs: list[Path],
    hard_pngs: list[Path],
    easy_ids: list[str],
    hard_ids: list[str],
    output_path: Path,
    model_name: str,
    mode: str,
    easy_criterion: str,
    hard_criterion: str,
) -> None:
    """Assemble easy (top row) + hard (bottom row) PyMOL renders into one dashboard image."""
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt

    n = max(len(easy_pngs), len(hard_pngs), 1)
    fig, axes = plt.subplots(2, n, figsize=(n * 3.2, 7.5))
    if n == 1:
        axes = axes.reshape(2, 1)

    fig.suptitle(
        f"Reconstruction benchmark — {model_name}  ({mode})\n"
        f"Red = predicted  |  Green = ground truth",
        fontsize=11, fontweight="bold", y=0.99,
    )

    for row, (pngs, ids, row_label) in enumerate([
        (easy_pngs, easy_ids, f"EASY\n{easy_criterion}"),
        (hard_pngs, hard_ids, f"HARD\n{hard_criterion}"),
    ]):
        axes[row, 0].set_ylabel(row_label, fontsize=9, labelpad=6)
        for col in range(n):
            ax = axes[row, col]
            if col < len(pngs) and pngs[col].exists():
                try:
                    img = mpimg.imread(str(pngs[col]))
                    ax.imshow(img)
                except Exception:
                    ax.set_facecolor("#dddddd")
            else:
                ax.set_facecolor("#dddddd")
            ax.axis("off")
            if col < len(ids):
                ax.set_title(ids[col].split("_")[0], fontsize=6, pad=2)

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"[Dashboard] Benchmark grid → {output_path}")


def _generate_benchmark_visualization(
    easy_ids: list[str],
    hard_ids: list[str],
    cif_dir: Path,
    dashboard_dir: Path,
    model_name: str,
    mode: str,
) -> None:
    """
    Render pre-built CIFs with PyMOL and save a 2×5 grid to
    dashboard/<model_name>/benchmark_reconstructions.png.

    CIFs must already exist in cif_dir (written to cif_reconstructions/<model_name>/
    right after the main encoding loop).
    """
    if not easy_ids and not hard_ids:
        print("[Dashboard] Skipping benchmark visualization — no benchmark pairs.")
        return

    # ── PyMOL renders ─────────────────────────────────────────────────────────
    png_dir = dashboard_dir / "benchmark_renders"
    png_dir.mkdir(parents=True, exist_ok=True)

    def _get_render(pair_name: str, placeholder_color: str) -> Path:
        png_path = png_dir / f"{pair_name}.png"
        if png_path.exists():
            return png_path
        rna_name = pair_name.split(".")[0]
        cif_path = cif_dir / rna_name / f"{pair_name}.cif"
        _render_cif_with_pymol(cif_path, png_path, mode)
        return png_path

    easy_pngs = [_get_render(name, "#ffe0e0") for name in easy_ids]
    hard_pngs = [_get_render(name, "#e0e0ff") for name in hard_ids]

    if mode == "base_pairs":
        easy_criterion = "cWW family, canonical nucleotides"
        hard_criterion = "modified nucleotides (or rare LW family)"
    else:
        easy_criterion = "canonical nucleotides, stem (secondary_element)"
        hard_criterion = "modified nucleotides (or junction/internal/hairpin)"

    _assemble_benchmark_grid(
        easy_pngs      = easy_pngs,
        hard_pngs      = hard_pngs,
        easy_ids       = easy_ids,
        hard_ids       = hard_ids,
        output_path    = dashboard_dir / "benchmark_reconstructions.png",
        model_name     = model_name,
        mode           = mode,
        easy_criterion = easy_criterion,
        hard_criterion = hard_criterion,
    )


# ---------------------------------------------------------------------------
# Dashboard generation
# ---------------------------------------------------------------------------

def _load_module(script_path: Path):
    """Load a Python script as a module via importlib."""
    spec   = importlib.util.spec_from_file_location(script_path.stem, script_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_all_umap_visualizations(
    embeddings_dir: Path,
    sampling_index_path: Path,
    dashboard_dir: Path,
    encoder_name: str,
    mode: str,
) -> None:
    """
    Fit UMAP once on the primary coloring criterion, then save one PNG per
    applicable criterion to avoid redundant UMAP refits.

    Criterion mapping per mode:
      base_pairs → lw (primary), nt_pair
      backbone   → nt_pair (primary), secondary_element
      residues   → nt_type (primary), secondary_element
    """
    vls = _load_module(_REPO_ROOT / "latent_space_analysis" / "visualize_latent_space.py")

    color_by_options = vls.COLOR_BY_PER_MODE.get(mode, ["lw"])
    _base_palettes   = {
        "lw":                vls.LW_PALETTE,
        "nt_pair":           vls.NT_PAIR_PALETTE,
        "nt_type":           vls.NT_TYPE_PALETTE,
        "secondary_element": vls.SEC_ELEM_PALETTE,
    }

    names, matrix = vls.load_embeddings(embeddings_dir, mode)

    # Re-balance nucleotide-type composition (residues mode only): rare
    # modified-residue families are shown in full, common ones are capped,
    # and standard bases (A/U/C/G) are capped hardest of all, via water
    # filling — regardless of which criterion (secondary_element or nt_type)
    # is used for coloring. Mirrors visualize_latent_space.py's CLI pipeline.
    selection_key = None
    nt_type_counts: dict = {}
    if mode == "residues":
        nt_type_map = vls.load_labels_by(sampling_index_path, "nt_type")
        nt_type_labels = [nt_type_map.get(n, "unknown") for n in names]
        nt_type_counts = defaultdict(int)
        for lbl in nt_type_labels:
            nt_type_counts[lbl] += 1
        selection_key = nt_type_labels

    # Load primary criterion and fit UMAP
    primary_key     = color_by_options[0]
    primary_labels  = vls.load_labels_by(sampling_index_path, primary_key)
    primary_palette = vls.make_palette(set(primary_labels.values()),
                                        _base_palettes[primary_key])
    primary_families, _, _ = vls.assign_colors(names, primary_labels, primary_palette)

    freq: dict = defaultdict(int)
    for f in primary_families:
        freq[f] += 1
    vls.summarise(primary_families, freq,
                    label_order=vls.LW_FAMILIES if primary_key == "lw" else None,
                    title=f"{vls.COLOR_BY_LABELS[primary_key]} distribution")

    selection_caps_fit = None
    if mode == "residues":
        fit_budget = sum(min(c, 500) for c in freq.values())
        selection_caps_fit = vls.water_filling_caps(nt_type_counts, fit_budget)

    embedding_2d = vls.run_umap_balanced(
        matrix, primary_families,
        n_neighbors=100, min_dist=0.05, seed=42, balance_cap=500,
        selection_key=selection_key, selection_caps=selection_caps_fit,
    )
    # Plot for each criterion, reusing the same embedding
    for crit_key in color_by_options:
        crit_label  = vls.COLOR_BY_LABELS[crit_key]
        crit_labels = vls.load_labels_by(sampling_index_path, crit_key)
        if crit_key == "nt_pair":
            crit_labels = vls.filter_top_n_labels(crit_labels, top_n=vls._NT_PAIR_TOP_N)
        crit_palette = vls.make_palette(set(crit_labels.values()),
                                        _base_palettes[crit_key])
        families, colors, palette = vls.assign_colors(names, crit_labels, crit_palette)
        label_order = vls.LW_FAMILIES if crit_key == "lw" else None
        out_png = dashboard_dir / f"umap_{crit_key}.png"

        selection_caps_plot = None
        if mode == "residues":
            crit_freq: dict = defaultdict(int)
            for f in families:
                crit_freq[f] += 1
            plot_budget = sum(min(c, 300) for c in crit_freq.values())
            selection_caps_plot = vls.water_filling_caps(nt_type_counts, plot_budget)

        vls.plot(
            embedding_2d, families, colors, palette, out_png, encoder_name,
            balance_cap=500, plot_cap=300, seed=42,
            label_order=label_order, color_by_label=crit_label,
            mode=mode, selection_key=selection_key, selection_caps=selection_caps_plot,
        )
        print(f"[Dashboard] UMAP plot ({crit_label}) → {out_png}")


def _run_umap_interactive_visualization(
    embeddings_dir: Path,
    sampling_index_path: Path,
    output_path: Path,
    encoder_name: str,
    mode: str = "base_pairs",
    cif_dir: Path | None = None,
    umap_names: list[str] | None = None,
) -> None:
    """Generate interactive HTML UMAP from visualize_latent_space_interactive.py."""
    vli = _load_module(
        _REPO_ROOT / "latent_space_analysis" / "visualize_latent_space_interactive.py"
    )
    vli.run_interactive(
        embeddings_dir      = embeddings_dir,
        sampling_index_path = sampling_index_path,
        output_path         = output_path,
        encoder_name        = encoder_name,
        mode                = mode,
        cif_dir             = cif_dir,
        n_neighbors         = 100,
        min_dist            = 0.05,
        seed                = 42,
        balance_cap         = 500,
        plot_cap            = 300,
        max_renders         = 1000,
        umap_names          = umap_names,
    )


def _run_isostericity_plot(
    embeddings_dir: Path,
    sampling_index_path: Path,
    output_path: Path,
    encoder_name: str,
    matrix_type: str,
) -> tuple[float, float]:
    """
    Run plot_isostericity_vs_embedding.py pipeline, save plot, return (rho, pval).
    matrix_type: 'iso_mat' or 'idi_mat'.
    """
    pive = _load_module(
        _REPO_ROOT / "latent_space_analysis" / "isostericity"
        / "plot_isostericity_vs_embedding.py"
    )

    iso_sub = pive.build_iso_matrix() if matrix_type == "iso_mat" else pive.idi_mat

    names, matrix   = pive.load_embeddings(embeddings_dir)
    lw_labels       = pive.load_lw_labels(sampling_index_path)
    means, present  = pive.per_family_mean_embeddings(names, matrix, lw_labels)
    cos_sim         = pive.cosine_similarity_matrix(means)
    order           = pive.cluster_order(iso_sub)
    rho, pval       = pive._spearman_between_triangles(iso_sub, cos_sim)
    pive.plot(iso_sub, cos_sim, order, output_path, encoder_name, matrix_type)
    print(f"[Dashboard] Isostericity plot ({matrix_type}) → {output_path}")
    return rho, pval


def _compute_instance_correlations(
    embeddings_by_rna: dict[str, dict[str, torch.Tensor]],
    coords_by_name: dict[str, np.ndarray],
    atom_masks_by_name: dict[str, np.ndarray],
    n_subsample: int = 500,
    seed: int = 42,
    dashboard_dir: Path | None = None,
    model_name: str = "",
) -> tuple[float, float, float, float, int]:
    """
    Spearman ρ and Pearson r between pairwise cosine distances in embedding
    space and pairwise isodiscrepancy indices (IDI) at the instance level.

    For each pair of individual base-pair instances (i, j) drawn from a random
    subsample, this function computes:
      - cosine distance between their embeddings
      - IDI between their actual 3D structures via ``compute_isodiscrepancy_index``

    Both Spearman and Pearson correlations between these two arrays are returned.
    A positive correlation indicates that geometrically more dissimilar pairs
    (higher IDI) are encoded further apart in latent space.

    When *dashboard_dir* is given, a publication-ready scatter plot is saved to
    ``dashboard_dir / "idi_vs_cosine_distance.png"``.

    Returns
    -------
    (spearman_rho, spearman_pval, pearson_r, pearson_pval, n_pairs)
    Returns ``(nan, nan, nan, nan, 0)`` if IDI computation is not yet implemented
    or if too few valid pairs are available.
    """
    # Collect all (pair_name, embedding) entries
    all_names: list[str] = []
    all_embs: list[np.ndarray] = []
    for emb_dict in embeddings_by_rna.values():
        for pair_name, emb_tensor in emb_dict.items():
            if pair_name in coords_by_name:
                all_names.append(pair_name)
                all_embs.append(emb_tensor.cpu().numpy().flatten())

    if len(all_embs) < 10:
        return float("nan"), float("nan"), float("nan"), float("nan"), 0

    # Subsample uniformly
    rng = np.random.default_rng(seed)
    n   = min(len(all_embs), n_subsample)
    idx = rng.choice(len(all_embs), size=n, replace=False)
    sub_names = [all_names[i] for i in idx]
    sub_embs  = np.stack([all_embs[i] for i in idx])   # (N, D)

    # Cosine distance matrix (vectorised)
    norms        = np.linalg.norm(sub_embs, axis=1, keepdims=True)
    normed       = sub_embs / np.where(norms > 0, norms, 1.0)
    cos_dist_mat = 1.0 - normed @ normed.T              # (N, N)

    # Per-pair IDI — upper triangle only
    ii, jj = np.triu_indices(n, k=1)
    emb_distances: list[float] = []
    idi_distances: list[float] = []
    for a, b in zip(ii, jj):
        name_a, name_b = sub_names[a], sub_names[b]
        isodisc = compute_isodiscrepancy_index(
            coords_by_name[name_a],
            atom_masks_by_name[name_a],
            coords_by_name[name_b],
            atom_masks_by_name[name_b],
        )
        emb_distances.append(float(cos_dist_mat[a, b]))
        idi_distances.append(float(isodisc))

    emb_arr = np.array(emb_distances)
    idi_arr = np.array(idi_distances)
    valid   = np.isfinite(emb_arr) & np.isfinite(idi_arr)

    if valid.sum() < 3:
        return float("nan"), float("nan"), float("nan"), float("nan"), 0

    sp_rho, sp_pval = spearmanr(emb_arr[valid], idi_arr[valid])
    pe_r,   pe_pval = pearsonr(emb_arr[valid], idi_arr[valid])

    if dashboard_dir is not None:
        _save_idi_scatter(
            emb_arr[valid], idi_arr[valid],
            float(sp_rho), float(sp_pval),
            float(pe_r),   float(pe_pval),
            dashboard_dir, model_name, seed,
        )

    return float(sp_rho), float(sp_pval), float(pe_r), float(pe_pval), int(valid.sum())


def _save_idi_scatter(
    emb_distances: np.ndarray,
    idi_distances: np.ndarray,
    sp_rho: float,
    sp_pval: float,
    pe_r: float,
    pe_pval: float,
    dashboard_dir: Path,
    model_name: str,
    seed: int = 42,
) -> None:
    """Save a publication-ready scatter plot of IDI vs. cosine distance.

    All valid pairs are used for statistics; a random subsample of up to
    *_SCATTER_DISPLAY_N* pairs is shown as scatter points, coloured by local
    point density so crowded regions remain interpretable.
    """
    import matplotlib.pyplot as plt
    from scipy.stats import gaussian_kde

    _SCATTER_DISPLAY_N = 2500

    n_total = len(emb_distances)
    rng = np.random.default_rng(seed)
    n_display = min(n_total, _SCATTER_DISPLAY_N)
    disp_idx  = rng.choice(n_total, size=n_display, replace=False)
    emb_plot  = emb_distances[disp_idx]
    idi_plot  = idi_distances[disp_idx]

    # Density-colour the display points (KDE on displayed subset)
    try:
        xy      = np.vstack([emb_plot, idi_plot])
        density = gaussian_kde(xy)(xy)
        order   = density.argsort()
        point_colors = density[order]
    except Exception:
        order        = np.arange(n_display)
        point_colors = np.ones(n_display)

    # ── Figure ────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 5.5))

    sc = ax.scatter(
        emb_plot[order], idi_plot[order],
        c=point_colors, cmap="viridis",
        s=7, alpha=0.55, linewidths=0, rasterized=True,
        zorder=2,
    )
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Local point density", fontsize=10)
    cbar.ax.tick_params(labelsize=9)

    # Linear fit on all valid pairs
    m, b    = np.polyfit(emb_distances, idi_distances, 1)
    x_range = np.linspace(emb_distances.min(), emb_distances.max(), 300)
    ax.plot(
        x_range, m * x_range + b,
        color="#d62728", linewidth=2, label="Linear fit", zorder=3,
    )

    # Stats annotation
    def _pstr(p: float) -> str:
        return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"

    stats_text = (
        f"Spearman ρ = {sp_rho:.3f}  ({_pstr(sp_pval)})\n"
        f"Pearson  r = {pe_r:.3f}  ({_pstr(pe_pval)})\n"
        f"n = {n_total:,} pairs  ({int(n_total ** 0.5 * 2 ** 0.5):.0f} instances)"
    )
    ax.text(
        0.97, 0.05, stats_text,
        transform=ax.transAxes,
        ha="right", va="bottom", fontsize=10,
        bbox=dict(
            boxstyle="round,pad=0.4",
            facecolor="white", alpha=0.88, edgecolor="#bbbbbb",
        ),
        zorder=4,
    )

    ax.set_xlabel("Cosine distance (embedding space)", fontsize=13)
    ax.set_ylabel("Isodiscrepancy Index (Å)", fontsize=13)
    title = f"IDI vs. Embedding Distance"
    if model_name:
        title += f" — {model_name}"
    ax.set_title(title, fontsize=14, fontweight="bold", pad=10)
    ax.tick_params(labelsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=10, loc="upper left", framealpha=0.85)

    if n_display < n_total:
        ax.text(
            0.97, 0.97,
            f"Showing {n_display:,} of {n_total:,} pairs",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=8, color="#666666",
        )

    plt.tight_layout()
    out_path = dashboard_dir / "idi_vs_cosine_distance.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Dashboard] IDI vs cosine distance scatter → {out_path}")


def _generate_dashboard(
    args,
    model_name: str,
    mode: str,
    checkpoint: Path,
    dashboard_dir: Path,
    viz_dir: Path,
    sampling_index_path: Path,
    embeddings_by_rna: dict,
    coords_by_name: dict[str, np.ndarray],
    atom_masks_by_name: dict[str, np.ndarray],
    index: dict,
    reconstruction_dir: Path,
    easy_ids: list[str],
    hard_ids: list[str],
    cif_output_dir: Path,
    split_metrics: dict | None = None,
    umap_names: list[str] | None = None,
    recompute: bool = False,
    ribosome_embeddings_dir: Path | None = None,
) -> dict:
    """Create dashboard/<model_name>/ with plots and performance summary.

    Returns a dict with the computed correlation metrics so they can be
    forwarded to ``_update_results_tables``.
    """
    dashboard_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n[Dashboard] Writing to {dashboard_dir}")
    print(f"[Dashboard] Embedding source for UMAP / isostericity: {viz_dir}")

    if not sampling_index_path.exists():
        print(f"[Dashboard] WARN: sampling_index not found at {sampling_index_path} — "
              "skipping visualizations that require LW labels.")
        return {}

    # ── UMAP visualizations (one PNG per applicable criterion + interactive HTML)
    _skip_umap_static = (not recompute) and any(dashboard_dir.glob("umap_*.png"))
    if _skip_umap_static:
        print(
            "[Dashboard] UMAP static plots already exist — skipping "
            "(use --recompute to regenerate)."
        )
    else:
        _run_all_umap_visualizations(
            embeddings_dir      = viz_dir,
            sampling_index_path = sampling_index_path,
            dashboard_dir       = dashboard_dir,
            encoder_name        = model_name,
            mode                = mode,
        )
    _umap_interactive_path = dashboard_dir / "umap_interactive.html"
    if (not recompute) and _umap_interactive_path.exists():
        print(
            "[Dashboard] umap_interactive.html already exists — skipping "
            "(use --recompute to regenerate)."
        )
    else:
        _run_umap_interactive_visualization(
            embeddings_dir      = viz_dir,
            sampling_index_path = sampling_index_path,
            output_path         = _umap_interactive_path,
            encoder_name        = model_name,
            mode                = mode,
            cif_dir             = cif_output_dir,
            umap_names          = umap_names,
        )

    if mode == "base_pairs":
        # ── Isostericity / IDI plots + capture centroid-based Spearman ρ ─────────
        _iso_iso_path = dashboard_dir / "iso_vs_emb_iso_mat.png"
        _iso_iso_json = dashboard_dir / "iso_vs_emb_iso_mat.json"
        if recompute or not _iso_iso_path.exists():
            rho_iso, pval_iso = _run_isostericity_plot(
                embeddings_dir      = viz_dir,
                sampling_index_path = sampling_index_path,
                output_path         = _iso_iso_path,
                encoder_name        = model_name,
                matrix_type         = "iso_mat",
            )
            _iso_iso_json.write_text(json.dumps(
                {"spearman_rho": rho_iso, "spearman_pval": pval_iso}, indent=2
            ))
        else:
            print("[Dashboard] iso_vs_emb_iso_mat.png already exists — skipping (use --recompute to regenerate).")
            if _iso_iso_json.exists():
                _cached  = json.loads(_iso_iso_json.read_text())
                rho_iso  = _cached.get("spearman_rho",  float("nan")) or float("nan")
                pval_iso = _cached.get("spearman_pval", float("nan")) or float("nan")
            else:
                rho_iso, pval_iso = float("nan"), float("nan")

        _iso_idi_path = dashboard_dir / "iso_vs_emb_idi_mat.png"
        _iso_idi_json = dashboard_dir / "iso_vs_emb_idi_mat.json"
        if recompute or not _iso_idi_path.exists():
            rho_idi, pval_idi = _run_isostericity_plot(
                embeddings_dir      = viz_dir,
                sampling_index_path = sampling_index_path,
                output_path         = _iso_idi_path,
                encoder_name        = model_name,
                matrix_type         = "idi_mat",
            )
            _iso_idi_json.write_text(json.dumps(
                {"spearman_rho": rho_idi, "spearman_pval": pval_idi}, indent=2
            ))
        else:
            print("[Dashboard] iso_vs_emb_idi_mat.png already exists — skipping (use --recompute to regenerate).")
            if _iso_idi_json.exists():
                _cached  = json.loads(_iso_idi_json.read_text())
                rho_idi  = _cached.get("spearman_rho",  float("nan")) or float("nan")
                pval_idi = _cached.get("spearman_pval", float("nan")) or float("nan")
            else:
                rho_idi, pval_idi = float("nan"), float("nan")

        # ── Instance-level Spearman + Pearson (embedding cosine distance vs IDI) ───
        _idi_scatter_path  = dashboard_dir / "idi_vs_cosine_distance.png"
        _idi_corr_json     = dashboard_dir / "idi_vs_cosine_distance.json"
        if recompute or not _idi_scatter_path.exists():
            print("[Dashboard] Computing instance-level embedding–IDI correlations …")
            sp_rho, sp_pval, pe_r, pe_pval, n_pairs = _compute_instance_correlations(
                embeddings_by_rna, coords_by_name, atom_masks_by_name,
                n_subsample=500, seed=42,
                dashboard_dir=dashboard_dir,
                model_name=model_name,
            )
            _idi_corr_json.write_text(json.dumps({
                "spearman_rho":  sp_rho,
                "spearman_pval": sp_pval,
                "pearson_r":     pe_r,
                "pearson_pval":  pe_pval,
                "n_pairs":       n_pairs,
            }, indent=2))
            print(
                f"[Dashboard] Instance correlations: Spearman ρ={sp_rho:.4f} p={sp_pval:.4f}  "
                f"Pearson r={pe_r:.4f} p={pe_pval:.4f}  n={n_pairs} pairs"
            )
        else:
            print(
                "[Dashboard] idi_vs_cosine_distance.png already exists — skipping "
                "(use --recompute to regenerate)."
            )
            if _idi_corr_json.exists():
                _cached = json.loads(_idi_corr_json.read_text())
                sp_rho   = _cached.get("spearman_rho",  float("nan"))
                sp_pval  = _cached.get("spearman_pval", float("nan"))
                pe_r     = _cached.get("pearson_r",     float("nan"))
                pe_pval  = _cached.get("pearson_pval",  float("nan"))
                n_pairs  = _cached.get("n_pairs",       0)
                print(
                    f"[Dashboard] Loaded cached correlations: "
                    f"Spearman ρ={sp_rho:.4f} p={sp_pval:.4f}  "
                    f"Pearson r={pe_r:.4f} p={pe_pval:.4f}  n={n_pairs} pairs"
                )
            else:
                sp_rho = sp_pval = pe_r = pe_pval = float("nan")
                n_pairs = 0

    # ── Load checkpoint metadata ──────────────────────────────────────────────
    ckpt_epoch: int | None      = None
    ckpt_val_loss: float | None = None
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    ckpt_epoch    = ckpt.get("epoch")
    ckpt_val_loss = ckpt.get("val_loss")

    # ── Write performance summary (always recomputed) ─────────────────────────
    summary_path = dashboard_dir / "performance_summary.txt"
    if mode == "base_pairs":
        _write_performance_summary(
            path          = summary_path,
            model_name    = model_name,
            mode          = mode,
            checkpoint    = checkpoint,
            ckpt_epoch    = ckpt_epoch,
            ckpt_val_loss = ckpt_val_loss,
            sp_rho        = sp_rho,
            sp_pval       = sp_pval,
            pe_r          = pe_r,
            pe_pval       = pe_pval,
            n_pairs       = n_pairs,
            rho_iso       = rho_iso,
            pval_iso      = pval_iso,
            rho_idi       = rho_idi,
            pval_idi      = pval_idi,
            split_metrics = split_metrics,
        )
    else:
        _write_performance_summary(
            path          = summary_path,
            model_name    = model_name,
            mode          = mode,
            checkpoint    = checkpoint,
            ckpt_epoch    = ckpt_epoch,
            ckpt_val_loss = ckpt_val_loss,
            split_metrics = split_metrics,
        )

    print(f"[Dashboard] Performance summary → {summary_path}")

    # ── Benchmark reconstruction visualization ────────────────────────────────
    _benchmark_png = dashboard_dir / "benchmark_reconstructions.png"
    if (not recompute) and _benchmark_png.exists():
        print(
            "[Dashboard] benchmark_reconstructions.png already exists — skipping "
            "(use --recompute to regenerate)."
        )
    else:
        _generate_benchmark_visualization(
            easy_ids     = easy_ids,
            hard_ids     = hard_ids,
            cif_dir      = cif_output_dir,
            dashboard_dir= dashboard_dir,
            model_name   = model_name,
            mode         = mode,
        )

    # ── Isostericity evolution plot (base_pairs mode only) ────────────────────
    if mode == "base_pairs":
        _iso_evo_path = dashboard_dir / "isostericity_evolution.png"
        if (not recompute) and _iso_evo_path.exists():
            print(
                "[Dashboard] isostericity_evolution.png already exists — skipping "
                "(use --recompute to regenerate)."
            )
        elif ribosome_embeddings_dir is not None:
            _run_isostericity_evolution_plot(
                embeddings_dir = ribosome_embeddings_dir,
                alignments_dir = args.alignments_dir,
                output_path    = _iso_evo_path,
                model_name     = model_name,
                dataset_dir    = _RIBO_DATASET_PATH,
            )
        else:
            print("[Dashboard] ribosome_embeddings_dir not provided — skipping isostericity evolution plot.")

    if mode == "base_pairs":
        return {
            "idi_pearson_r":    pe_r,
            "idi_pearson_pval": pe_pval,
            "idi_spearman_rho": sp_rho,
            "idi_spearman_pval": sp_pval,
            "idi_n_pairs":      n_pairs,
            "centroid_rho_iso": rho_iso,
            "centroid_rho_idi": rho_idi,
        }
    return None


def _render_split_section(label: str, metrics: dict) -> list[str]:
    """Format one val/test block for the Training Split Metrics section."""

    def _fv(v) -> str:
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return "n/a"
        if isinstance(v, float):
            return f"{v:.4f}"
        return str(v)

    # Human-readable labels for known keys
    _KEY_LABELS: dict[str, str] = {
        "loss/total":                        "Total loss",
        "loss/coords":                       "Coords loss",
        "loss/atom_type":                    "Atom type loss",
        "loss/residue_type":                 "Residue type loss",
        "rmsd/global":                       "RMSD global",
        "rmsd/balanced":                     "RMSD balanced",
        "rmsd/modified":                     "RMSD modified",
        "rmsd/non_modified":                 "RMSD non-modified",
        "residue_type_accuracy/balanced":    "Residue type balanced acc",
        "atom_type_accuracy/balanced":       "Atom type balanced acc",
    }

    lines = [f"", f"  {label}:"]
    for key, val in metrics.items():
        human = _KEY_LABELS.get(key, key)
        suffix = " Å" if "rmsd" in key.lower() and "accuracy" not in key.lower() else ""
        lines.append(f"    {human:<40} {_fv(val)}{suffix}")
    return lines


def _write_performance_summary(
    path: Path,
    model_name: str,
    mode: str,
    checkpoint: Path,
    ckpt_epoch: int | None,
    ckpt_val_loss: float | None,
    sp_rho: float | None = None,
    sp_pval: float | None = None,
    pe_r: float | None = None,
    pe_pval: float | None = None,
    n_pairs: int | None = None,
    rho_iso: float | None = None,
    pval_iso: float | None = None,
    rho_idi: float | None = None,
    pval_idi: float | None = None,
    split_metrics: dict | None = None,
) -> None:
    """Write the human-readable performance summary to disk."""

    def _fmt(v, fmt=".4f"):
        return f"{v:{fmt}}" if v is not None and not (isinstance(v, float) and math.isnan(v)) else "n/a"

    def _pstr(p):
        if p is None or (isinstance(p, float) and math.isnan(p)):
            return "n/a"
        return f"p < 0.001" if p < 0.001 else f"p = {p:.4f}"

    lines = [
        "=" * 60,
        f"  RNAcoder — Performance Summary",
        "=" * 60,
        f"  Model    : {model_name}",
        f"  Mode     : {mode}",
        f"  Checkpoint: {checkpoint}",
        f"  Date     : {datetime.date.today().isoformat()}",
    ]
    if ckpt_epoch is not None:
        lines.append(f"  Best epoch: {ckpt_epoch}")
    if ckpt_val_loss is not None:
        lines.append(f"  Best val loss: {ckpt_val_loss:.6f}")

    if mode == "base_pairs":
        lines += [
            "",
            "─" * 60,
            "  Evolutionary Relevance",
            "─" * 60,
            "",
            "  Primary metric — Instance-level correlations (cosine distance vs IDI)",
            "  ───────────────────────────────────────────────────────────────────────",
            "  For each pair of individual base-pair instances (i, j) drawn from a",
            "  random subsample, the cosine distance in embedding space is compared",
            "  against the Isodiscrepancy Index (IDI) computed from their actual 3D",
            "  structures.  A positive correlation indicates that geometrically more",
            "  dissimilar pairs are encoded further apart in latent space.",
            "",
            f"  Spearman ρ = {_fmt(sp_rho)}   {_pstr(sp_pval)}",
            f"  Pearson  r = {_fmt(pe_r)}   {_pstr(pe_pval)}",
            f"  n = {n_pairs} pairs  (subsample: ≤ 500 instances, upper triangle)",
            "",
            "  Reference — Centroid-based Spearman ρ (isostericity matrix, rnaglib):",
            f"    ρ = {_fmt(rho_iso)}   {_pstr(pval_iso)}",
            "  Reference — Centroid-based Spearman ρ (isodiscrepancy index, Stombaugh 2009):",
            f"    ρ = {_fmt(rho_idi)}   {_pstr(pval_idi)}",
            "",
            "  Plots:",
            "    umap_lw.png                — UMAP coloured by LW family",
            "    iso_vs_emb_iso_mat.png     — Isostericity vs cosine similarity (split matrix)",
            "    iso_vs_emb_idi_mat.png     — IDI vs cosine similarity (split matrix)",
            "    idi_vs_cosine_distance.png — Instance-level IDI vs cosine distance scatter",
        ]

    # ── Training split metrics (val at best epoch + test) ─────────────────────
    if split_metrics is not None:
        best_ep = split_metrics.get("best_epoch")
        lines += [
            "",
            "─" * 60,
            "  Training Split Metrics  (from split_metrics.json)",
            "─" * 60,
        ]
        if best_ep is not None:
            lines.append(f"  Best epoch: {best_ep}")
        val_block  = split_metrics.get("val")
        test_block = split_metrics.get("test")
        if val_block:
            lines.append("  Validation (at best checkpoint):")
            lines.extend(_render_split_section("Validation", val_block))
        if test_block:
            lines.append("  Test (on best checkpoint):")
            lines.extend(_render_split_section("Test", test_block))

    lines.append("=" * 60)

    path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# GNN downstream evaluation
# ---------------------------------------------------------------------------

def _find_latest_results(exp_name_prefix: str, seed: int, project: str = "RNAcoder_GNN") -> dict | None:
    """Return the results JSON for *exp_name_prefix* at the given *seed*.

    run_experiment_one_seed appends _{YYYYMMDD_HHMM}_seed{N}_results.json to
    exp_name; we filter by the exact seed suffix (rather than just picking the
    latest by mtime) so that concurrent/previous runs at other seeds can't be
    mistaken for this seed's result.
    """
    results_dir = Path("results") / project
    if not results_dir.exists():
        return None
    suffix = f"_seed{seed}_results.json"
    matches = [
        f for f in results_dir.iterdir()
        if f.name.startswith(exp_name_prefix + "_") and f.name.endswith(suffix)
    ]
    if not matches:
        return None
    return json.loads(max(matches, key=lambda f: f.stat().st_mtime).read_text())


def _best_val_metrics(history: list[dict]) -> dict:
    """Extract val metrics at the best epoch from a training history list."""
    if not history:
        return {}
    for key in ("val_auc", "val_balanced_accuracy", "val_mcc"):
        vals = [(i, h[key]) for i, h in enumerate(history) if key in h]
        if vals:
            best_i, _ = max(vals, key=lambda x: x[1])
            return {k[len("val_"):]: v for k, v in history[best_i].items()
                    if k.startswith("val_")}
    # Fallback: epoch with lowest val_loss
    vals = [(i, h["val_loss"]) for i, h in enumerate(history) if "val_loss" in h]
    if vals:
        best_i, _ = min(vals, key=lambda x: x[1])
        return {k[len("val_"):]: v for k, v in history[best_i].items()
                if k.startswith("val_")}
    return {}


def _aggregate_seed_results(seed_results: dict[int, dict]) -> dict | None:
    """Aggregate per-seed result dicts (as saved by RNATrainer.save_results) into
    mean/std test metrics and mean/std best-val metrics across seeds.

    *seed_results* maps seed -> result dict; seeds with no result are simply
    absent. Returns None if no seed produced a result.
    """
    if not seed_results:
        return None

    seeds = sorted(seed_results)
    test_metrics_per_seed = [seed_results[s].get("test_metrics", {}) for s in seeds]
    best_val_per_seed = [
        _best_val_metrics(seed_results[s].get("training_history", [])) for s in seeds
    ]

    def _mean_std(dicts: list[dict]) -> tuple[dict, dict]:
        keys = {k for d in dicts for k, v in d.items() if isinstance(v, (int, float))}
        mean, std = {}, {}
        for k in keys:
            vals = [d[k] for d in dicts if isinstance(d.get(k), (int, float))]
            if vals:
                mean[k] = float(np.mean(vals))
                std[k]  = float(np.std(vals))
        return mean, std

    test_mean, test_std = _mean_std(test_metrics_per_seed)
    val_mean,  val_std  = _mean_std(best_val_per_seed)

    return {
        "seeds":             seeds,
        "test_metrics_mean": test_mean,
        "test_metrics_std":  test_std,
        "best_val_mean":     val_mean,
        "best_val_std":      val_std,
        "per_seed_results":  {s: seed_results[s] for s in seeds},
    }


def _fmt_metrics_block(agg: dict | None, label: str) -> list[str]:
    """Format one aggregated (multi-seed) result dict into text lines."""
    if agg is None:
        return [f"  {label}: no results found"]
    lines = [f"  {label}  (seeds={agg['seeds']}):"]
    val_mean, val_std = agg["best_val_mean"], agg["best_val_std"]
    if val_mean:
        lines.append("    Best val (mean ± std over seeds):")
        for k, v in val_mean.items():
            lines.append(f"      {k:<30} {v:.4f} ± {val_std.get(k, 0.0):.4f}")
    test_mean, test_std = agg["test_metrics_mean"], agg["test_metrics_std"]
    if test_mean:
        lines.append("    Test (mean ± std over seeds):")
        for k, v in test_mean.items():
            lines.append(f"      {k:<30} {v:.4f} ± {test_std.get(k, 0.0):.4f}")
    return lines


def _write_gnn_comparison(
    all_results: dict[str, dict],
    model_name: str,
    mode: str,
    dashboard_dir: Path,
) -> None:
    """Print and save a comparison of GNN results with vs. without RNAcoder tokens."""
    lines = [
        "=" * 60,
        "  GNN Downstream Evaluation — RNAcoder Embeddings",
        "=" * 60,
        f"  Model : {model_name}",
        f"  Mode  : {mode}",
        "",
    ]
    for task, res in all_results.items():
        lines += [f"  Task: {task}", "  " + "─" * 56]
        lines += _fmt_metrics_block(res.get("baseline"), "Baseline (no tokens)")
        lines += _fmt_metrics_block(res.get("with_tokens"), f"With {mode} tokens  ({model_name})")
        lines.append("")
    lines.append("=" * 60)

    report = "\n".join(lines) + "\n"
    print("\n" + report)
    out_path = dashboard_dir / "gnn_comparison.txt"
    out_path.write_text(report)
    print(f"[GNN] Comparison saved → {out_path}")


@torch.enable_grad()
def _run_gnn_evaluation(args, model_name: str, mode: str, latent_dim: int, dashboard_dir: Path) -> dict | None:
    """Train downstream GNNs (rna_site + rna_prot) with RNAcoder embeddings, over
    the seeds in RNAcoder.constants.SEEDS (currently [0, 1, 2]), and report
    mean +/- std metrics across seeds.

    The no-tokens baseline is run once per seed and cached in
    results/gnn_baseline/; subsequent calls reuse the cached per-seed files.
    The token model is always retrained for every seed because the embeddings
    may have changed.
    """
    from RNAcoder.GNN.run_one_exp import (
        _encode_gnn_tasks_if_missing, build_parser, hparams_from_args, run_experiment_one_seed,
    )

    _debug_suffix      = "_debug" if args.debug else ""
    embeddings_root    = Path("embeddings")
    baseline_cache_dir = Path("results") / "gnn_baseline"
    baseline_cache_dir.mkdir(parents=True, exist_ok=True)

    # GNN tasks embeddings are stored in a dedicated directory that contains
    # complete RNAs (with symmetric units), separate from the test-set embeddings.
    _model_emb = embeddings_root / f"GNN_tasks_{model_name}_all_modifications{_debug_suffix}"

    # ── Token configuration per autoencoder mode ──────────────────────────────
    if mode == "residues":
        use_residue_tokens, use_base_pair_tokens, use_backbone_tokens = True, False, False
        layer_type             = "edge_rgcn"
        residue_tokens_path    = _model_emb
        backbone_tokens_path   = None
        base_pairs_tokens_path = None
        companion = None

    elif mode == "base_pairs":
        use_residue_tokens, use_base_pair_tokens, use_backbone_tokens = False, True, True
        layer_type             = "edge_rgcn"
        residue_tokens_path    = None
        # Companion encoder must point at the GNN_tasks_ embeddings (complete
        # RNAs with symmetric units), same as _model_emb — not the test-set
        # embeddings, which lack symmetric-copy residues/connections.
        backbone_tokens_path   = embeddings_root / f"GNN_tasks_{args.default_backbone_encoder}_all_modifications{_debug_suffix}"
        base_pairs_tokens_path = _model_emb
        companion = ("backbone", args.default_backbone_encoder, backbone_tokens_path)

    else:  # backbone
        use_residue_tokens, use_base_pair_tokens, use_backbone_tokens = False, True, True
        layer_type             = "edge_rgcn"
        residue_tokens_path    = None
        backbone_tokens_path   = _model_emb
        # Companion encoder must point at the GNN_tasks_ embeddings (complete
        # RNAs with symmetric units), same as _model_emb — not the test-set
        # embeddings, which lack symmetric-copy residues/connections.
        base_pairs_tokens_path = embeddings_root / f"GNN_tasks_{args.default_base_pairs_encoder}_all_modifications{_debug_suffix}"
        companion = ("base_pairs", args.default_base_pairs_encoder, base_pairs_tokens_path)

    # This model's tokens are written by Phase 1 (equiformerv3 encoders only).
    if not _model_emb.exists():
        print(f"[GNN] {_model_emb} not found (GNN-tasks encoding was skipped) — skipping GNN evaluation.")
        return None

    # Companion edge tokens (the other edge type), encoded from the release's GNN-tasks
    # dataset on first use, exactly as run_one_exp.py --all_modifications does.
    tokens_dims = {"residues": 32, "base_pairs": 64, "backbone": 64}
    tokens_dims[mode] = latent_dim
    if companion is not None:
        companion_mode, companion_name, companion_path = companion
        _encode_gnn_tasks_if_missing(
            companion_mode, companion_name, companion_path,
            batch_size=args.batch_size, num_workers=args.num_workers, debug=args.debug,
            all_modifications=True,
        )
        companion_ckpt = _REPO_ROOT / "checkpoints" / companion_mode / companion_name / "best.pt"
        tokens_dims[companion_mode] = torch.load(
            companion_ckpt, map_location="cpu", weights_only=True,
        )["model_config"]["latent_dim"]

    # Every hyperparameter run_one_exp.py needs, at its CLI defaults, then the overrides below.
    base_hparams = {
        **hparams_from_args(build_parser().parse_args([])),
        "num_layers":               3,
        "hidden_channels":          128,
        "epochs":                   200,
        "batch_size":               8,
        "learning_rate":            0.001,
        "dropout_rate":             0.5,
        "loss_weights":             "ratio",
        "residue_tokens_dim":       tokens_dims["residues"],
        "base_pairs_tokens_dim":    tokens_dims["base_pairs"],
        "backbone_tokens_dim":      tokens_dims["backbone"],
        "relative_orientation":     False,
        "spherical_harmonics_degree": 0,
        "node_normal_sph_degree":   0,
        "node_proj_dim":            None,
        "edge_proj_dim":            None,
    }

    all_results: dict[str, dict] = {}

    for task in ("rna_site", "rna_prot"):
        print(f"\n{'='*60}\n[GNN] Task: {task}  —  seeds: {SEEDS}\n{'='*60}")

        # ── Baseline (no tokens) — run once per seed, then cache ──────────────
        baseline_hparams = {**base_hparams, "use_residue_tokens": False, "use_base_pair_tokens": False, "use_backbone_tokens": False}
        baseline_prefix = f"{task}_no_tokens{_debug_suffix}"
        baseline_seed_results: dict[int, dict] = {}
        for seed in SEEDS:
            baseline_cache = baseline_cache_dir / f"{baseline_prefix}_seed{seed}_results.json"
            if baseline_cache.exists():
                print(f"[GNN] Baseline seed={seed} cached → {baseline_cache}")
                baseline_seed_results[seed] = json.loads(baseline_cache.read_text())
                continue
            print(f"[GNN] Running no-tokens baseline for {task}, seed={seed} …")
            run_experiment_one_seed(
                task                  = task,
                split                 = "struc",
                seed                  = seed,
                shuffle               = True,
                hparams_dict          = baseline_hparams,
                representation        = "2.5D",
                output                = args.gnn_output,
                project_name          = "RNAcoder_GNN",
                layer_type            = "edge_rgcn",
                exp_name              = baseline_prefix,
                residue_tokens_path   = None,
                backbone_tokens_path  = None,
                base_pairs_tokens_path= None,
                debug                 = args.debug,
            )
            seed_res = _find_latest_results(baseline_prefix, seed)
            if seed_res is not None:
                baseline_seed_results[seed] = seed_res
                baseline_cache.write_text(json.dumps(seed_res, indent=2))
                print(f"[GNN] Baseline seed={seed} results cached → {baseline_cache}")
            else:
                print(f"[GNN] WARNING: could not locate baseline results for {task}, seed={seed}")
        baseline_res = _aggregate_seed_results(baseline_seed_results)

        # ── Model with tokens — always retrained, for every seed ──────────────
        print(f"[GNN] Training {mode}-token model for {task} over seeds {SEEDS} …")
        tokens_hparams = {
            **base_hparams,
            "use_residue_tokens": use_residue_tokens,
            "use_base_pair_tokens": use_base_pair_tokens,
            "use_backbone_tokens": use_backbone_tokens,
            "node_proj_dim":      args.node_proj_dim,
            "edge_proj_dim":      args.edge_proj_dim,
        }
        tokens_prefix = f"{task}_{mode}_tokens_{model_name}{_debug_suffix}"
        tokens_seed_results: dict[int, dict] = {}
        for seed in SEEDS:
            run_experiment_one_seed(
                task                  = task,
                split                 = "struc",
                seed                  = seed,
                shuffle               = True,
                hparams_dict          = tokens_hparams,
                representation        = "2.75D",
                output                = args.gnn_output,
                project_name          = "RNAcoder_GNN",
                layer_type            = layer_type,
                exp_name              = tokens_prefix,
                residue_tokens_path   = residue_tokens_path,
                backbone_tokens_path  = backbone_tokens_path,
                base_pairs_tokens_path= base_pairs_tokens_path,
                debug                 = args.debug,
            )
            seed_res = _find_latest_results(tokens_prefix, seed)
            if seed_res is not None:
                tokens_seed_results[seed] = seed_res
            else:
                print(f"[GNN] WARNING: could not locate token-model results for {task}, seed={seed}")
        tokens_res = _aggregate_seed_results(tokens_seed_results)

        all_results[task] = {"baseline": baseline_res, "with_tokens": tokens_res}

    _write_gnn_comparison(all_results, model_name, mode, dashboard_dir)
    return all_results


# ---------------------------------------------------------------------------
# Results tables (LaTeX)
# ---------------------------------------------------------------------------

import re as _re

_TABLES_DIR    = _REPO_ROOT / "tables"
_REGISTRY_PATH = _TABLES_DIR / "results_registry.json"

# Hparams shown whenever at least one model in the table has a value for them.
_HPARAM_ALWAYS: list[str] = [
    "latent_dim", "num_enc_layers",
    "n_atom_basis",               # PaiNN / EGNN
    "eq_lmax", "eq_num_heads",    # EquiformerV3
    "d_model", "nhead", "swiglu", # Transformer
]

# Maps each encoder-specific hparam to the encoder types it belongs to.
# Hparams not listed here are universal (shown regardless of encoder type).
_HPARAM_ENCODER: dict[str, set[str]] = {
    "n_atom_basis": {"painn", "egnn"},
    "eq_lmax":      {"equiformerv3"},
    "eq_num_heads": {"equiformerv3"},
    "d_model":      {"transformer"},
    "nhead":        {"transformer"},
    "swiglu":       {"transformer"},
}

# Hparams shown only when they take more than one distinct value across all models.
_HPARAM_IF_VARY: list[str] = [
    "dim_feedforward", "eq_attn_hidden", "eq_ffn_hidden",
]

_HPARAM_LABELS: dict[str, str] = {
    "latent_dim":       r"$d_z$",
    "num_enc_layers":   r"$L$",
    "d_model":          r"$d_{\text{model}}$",
    "nhead":            r"$H$",
    "dim_feedforward":  r"$d_{\text{ff}}$",
    "swiglu":           r"\checkmark SwiGLU",
    "n_atom_basis":     r"$n_{\text{atom}}$",
    "eq_lmax":          r"$\ell_{\max}$",
    "eq_num_heads":     r"$H_{\text{eq}}$",
    "eq_attn_hidden":   r"$d_{\text{attn}}$",
    "eq_ffn_hidden":    r"$d_{\text{ffn}}$",
}

_ENCODER_DISPLAY: dict[str, str] = {
    "equiformerv3": "EquiformerV3",
    "painn":        "PaiNN",
    "egnn":         "EGNN",
    "transformer":  "Transformer",
    "gnn_baseline": "GNN Baseline (no tokens)",
}

_ENCODER_ORDER: list[str] = ["equiformerv3", "painn", "egnn", "transformer", "gnn_baseline"]

# Metric keys and whether lower (min) or higher (max) is better, used for bold.
_METRIC_BETTER: list[tuple[str, str]] = [
    ("val_rmsd_balanced",  "min"), ("test_rmsd_balanced",  "min"),
    ("val_mod_res_acc",    "max"), ("test_mod_res_acc",    "max"),
    ("val_broad_res_acc",  "max"), ("test_broad_res_acc",  "max"),
    ("idi_pearson_r",      "max"), ("idi_spearman_rho",    "max"),
    ("rna_site_val_auc",   "max"), ("rna_site_test_auc",   "max"),
    ("rna_prot_val_auc",   "max"), ("rna_prot_test_auc",   "max"),
]


def _auto_display_name(model_name: str) -> str:
    """Derive a short publication-ready label from an internal model name.

    Strips mode tokens (``bp``, ``bb``, ``res``), encoder tokens (``eq``,
    ``tr``), radius tokens (``5A``), and latent-dim tokens (``lat32``, ``dim64``).
    Any ``v{N}`` version indicator is preserved.  Users can override by setting ``display_name`` directly in
    ``tables/results_registry.json``.
    """
    name = model_name
    # Strip mode abbreviations
    name = _re.sub(r'_(?:bp|bb|res|backbone|residues|base_pairs)(?=_|$)', '', name)
    # Strip encoder abbreviations
    name = _re.sub(r'_(?:eq|equiformer|tr|transformer|painn|egnn)(?=_|$)', '', name)
    # Strip radius tokens like _5A, _10A
    name = _re.sub(r'_\d+A(?=_|$)', '', name)
    # Strip latent-dim tokens like _lat32, _latent64, _dim64
    name = _re.sub(r'_(?:lat(?:ent)?|dim)\d+(?=_|$)', '', name)
    name = name.strip('_').replace('_', ' ').strip()
    return name if name else model_name


def _load_registry() -> dict:
    if _REGISTRY_PATH.exists():
        return json.loads(_REGISTRY_PATH.read_text())
    return {}


def _save_registry(registry: dict) -> None:
    _TABLES_DIR.mkdir(parents=True, exist_ok=True)
    _REGISTRY_PATH.write_text(json.dumps(registry, indent=2))


def _extract_gnn_metrics(all_results: dict) -> dict:
    """Extract mean val/test AUC and balanced-accuracy (over seeds) per task from
    ``_run_gnn_evaluation`` output.

    AUC and balanced accuracy are different metrics and are kept in separate
    registry fields (``{task}_{split}_auc`` vs. ``{task}_{split}_bacc``) rather
    than one silently substituting for the other — AUC may be absent for
    multi-label tasks (see RNATrainer in gnn_utils.py, which only computes it
    inside a try/except).
    """
    gnn: dict = {}
    for task in ("rna_site", "rna_prot"):
        gnn[f"{task}_val_auc"]   = None
        gnn[f"{task}_test_auc"]  = None
        gnn[f"{task}_val_bacc"]  = None
        gnn[f"{task}_test_bacc"] = None
        res        = all_results[task]
        tokens_res = res.get("with_tokens")
        if tokens_res:
            val_mean  = tokens_res["best_val_mean"]
            test_mean = tokens_res["test_metrics_mean"]
            gnn[f"{task}_val_auc"]   = val_mean.get("auc")
            gnn[f"{task}_test_auc"]  = test_mean.get("auc")
            gnn[f"{task}_val_bacc"]  = val_mean.get("balanced_accuracy")
            gnn[f"{task}_test_bacc"] = test_mean.get("balanced_accuracy")
    return gnn


def _update_results_tables(
    model_name:        str,
    mode:              str,
    model_config:      dict,
    split_metrics:     dict | None,
    dashboard_metrics: dict,
    gnn_results:       dict | None,
    display_name:      str | None = None,
) -> None:
    """Upsert this model's results in the registry and rebuild all LaTeX tables."""
    registry = _load_registry()

    def _get(block: dict | None, *keys: str):
        for k in keys:
            if block and block.get(k) is not None:
                return block[k]
        return None

    val_block  = (split_metrics or {}).get("val",  {})
    test_block = (split_metrics or {}).get("test", {})

    # Preserve an existing user-set display_name unless explicitly overridden.
    prior = registry.get(f"{mode}/{model_name}", {})
    if display_name is None:
        display_name = prior.get("display_name") or _auto_display_name(model_name)

    entry: dict = {
        "model_name":          model_name,
        "display_name":        display_name,
        "mode":                mode,
        "date":                datetime.date.today().isoformat(),
        "hparams":             model_config or {},
        "val_rmsd_balanced":   _get(val_block,  "rmsd/balanced"),
        "test_rmsd_balanced":  _get(test_block, "rmsd/balanced"),
        "val_mod_res_acc":     _get(val_block,  "modified_residue_type_accuracy/balanced"),
        "test_mod_res_acc":    _get(test_block, "modified_residue_type_accuracy/balanced"),
        "val_broad_res_acc":   _get(val_block,  "broad_residue_type_accuracy/balanced"),
        "test_broad_res_acc":  _get(test_block, "broad_residue_type_accuracy/balanced"),
        "idi_pearson_r":       dashboard_metrics.get("idi_pearson_r"),
        "idi_spearman_rho":    dashboard_metrics.get("idi_spearman_rho"),
    }

    if gnn_results is not None:
        entry.update(_extract_gnn_metrics(gnn_results))
    else:
        for task in ("rna_site", "rna_prot"):
            for split in ("val", "test"):
                for metric in ("auc", "bacc"):
                    k = f"{task}_{split}_{metric}"
                    entry[k] = prior.get(k)

    registry[f"{mode}/{model_name}"] = entry
    _save_registry(registry)
    print(f"[Tables] Registry updated → {_REGISTRY_PATH}")

    for table_mode in ("base_pairs", "backbone", "residues"):
        mode_entries = [v for v in registry.values() if v.get("mode") == table_mode]
        if not mode_entries:
            continue
        tex      = _build_latex_table(table_mode, mode_entries)
        out_path = _TABLES_DIR / f"{table_mode}_results.tex"
        out_path.write_text(tex)
        print(f"[Tables] {out_path} updated ({len(mode_entries)} model(s))")


def _save_gnn_baseline_entry(mode: str) -> None:
    """Read pre-computed GNN baseline result files and upsert into the registry.

    Reads ``results/gnn_baseline/{task}_no_tokens_seed{seed}_results.json`` for
    each seed in ``RNAcoder.constants.SEEDS`` and each of rna_site / rna_prot,
    averages val/test AUC and balanced-accuracy separately across seeds, then
    writes a ``gnn_baseline`` row to the results registry and rebuilds the
    LaTeX tables.
    """
    baseline_dir = _REPO_ROOT / "results" / "gnn_baseline"

    gnn_metrics: dict = {
        "rna_site_val_auc":   None, "rna_site_test_auc":   None,
        "rna_site_val_bacc":  None, "rna_site_test_bacc":  None,
        "rna_prot_val_auc":   None, "rna_prot_test_auc":   None,
        "rna_prot_val_bacc":  None, "rna_prot_test_bacc":  None,
    }

    for task in ("rna_site", "rna_prot"):
        seed_results: dict[int, dict] = {}
        for seed in SEEDS:
            result_file = baseline_dir / f"{task}_no_tokens_seed{seed}_results.json"
            if result_file.exists():
                seed_results[seed] = json.loads(result_file.read_text())
        if not seed_results:
            print(f"[GNN Baseline] No cached results found for {task} in {baseline_dir} — skipping")
            continue
        agg = _aggregate_seed_results(seed_results)
        gnn_metrics[f"{task}_val_auc"]   = agg["best_val_mean"].get("auc")
        gnn_metrics[f"{task}_test_auc"]  = agg["test_metrics_mean"].get("auc")
        gnn_metrics[f"{task}_val_bacc"]  = agg["best_val_mean"].get("balanced_accuracy")
        gnn_metrics[f"{task}_test_bacc"] = agg["test_metrics_mean"].get("balanced_accuracy")
        print(f"[GNN Baseline] {task} (seeds={agg['seeds']}):  {gnn_metrics}")

    registry = _load_registry()
    key      = f"{mode}/gnn_baseline"
    prior    = registry.get(key, {})

    entry: dict = {
        "model_name":         "gnn_baseline",
        "display_name":       prior.get("display_name", "GNN Baseline"),
        "mode":               mode,
        "date":               datetime.date.today().isoformat(),
        "hparams":            {"encoder_type": "gnn_baseline"},
        "val_rmsd_balanced":  None,
        "test_rmsd_balanced": None,
        "val_mod_res_acc":    None,
        "test_mod_res_acc":   None,
        "val_broad_res_acc":  None,
        "test_broad_res_acc": None,
        "idi_pearson_r":      None,
        "idi_spearman_rho":   None,
        **gnn_metrics,
    }
    # Preserve existing values for tasks whose result file was not found.
    for task in ("rna_site", "rna_prot"):
        for split in ("val", "test"):
            for metric in ("auc", "bacc"):
                k = f"{task}_{split}_{metric}"
                if entry[k] is None:
                    entry[k] = prior.get(k)

    registry[key] = entry
    _save_registry(registry)
    print(f"[Tables] Registry updated → {_REGISTRY_PATH}")

    for table_mode in ("base_pairs", "backbone", "residues"):
        mode_entries = [v for v in registry.values() if v.get("mode") == table_mode]
        if not mode_entries:
            continue
        tex      = _build_latex_table(table_mode, mode_entries)
        out_path = _TABLES_DIR / f"{table_mode}_results.tex"
        out_path.write_text(tex)
        print(f"[Tables] {out_path} updated ({len(mode_entries)} model(s))")


def _tex_escape(s: str) -> str:
    return s.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def _build_latex_table(mode: str, entries: list[dict]) -> str:
    """Build a publication-style LaTeX table for one mode.

    Column layout
    -------------
    Model | [key hparams] | Val RMSD | Test RMSD
         | Val mod. acc | Test mod. acc | Val broad acc | Test broad acc
         | Pearson r | Spearman ρ
         | GNN Site val | GNN Site test | GNN Prot val | GNN Prot test

    Hparam columns
    --------------
    * ``_HPARAM_ALWAYS`` entries are shown whenever at least one model in the
      table has a value for them; ``--`` appears for models where they are N/A.
    * ``_HPARAM_IF_VARY`` entries are shown only when they take more than one
      distinct value across models.

    Best value per metric column is typeset in **bold**.
    Row labels use the ``display_name`` field (editable in results_registry.json).
    """
    # ── Select hparam columns ─────────────────────────────────────────────────
    present_encoders: set[str] = {
        e.get("hparams", {}).get("encoder_type", "unknown") for e in entries
    }

    selected_hparams: list[str] = []
    for hp in _HPARAM_ALWAYS + _HPARAM_IF_VARY:
        # Skip encoder-specific hparams when no model with that encoder is present.
        relevant_enc = _HPARAM_ENCODER.get(hp)
        if relevant_enc is not None and not (relevant_enc & present_encoders):
            continue
        values = {str(e.get("hparams", {}).get(hp))
                  for e in entries if hp in e.get("hparams", {})}
        if hp in _HPARAM_ALWAYS:
            if values:
                selected_hparams.append(hp)
        else:
            if len(values) > 1:
                selected_hparams.append(hp)

    # ── Best-per-column for bold highlighting ─────────────────────────────────
    best: dict[str, float] = {}
    for key, direction in _METRIC_BETTER:
        raw = []
        for e in entries:
            v = e.get(key)
            if v is not None:
                try:
                    fv = float(v)
                    if not math.isnan(fv):
                        raw.append(fv)
                except (TypeError, ValueError):
                    pass
        if raw:
            best[key] = min(raw) if direction == "min" else max(raw)

    def _fv(v) -> float | None:
        if v is None:
            return None
        try:
            fv = float(v)
            return None if math.isnan(fv) else fv
        except (TypeError, ValueError):
            return None

    def _single(key: str, entry: dict, scale: float = 1.0, decimals: int = 4) -> str:
        """Single value cell, bolded when it equals the best across all entries."""
        fv = _fv(entry.get(key))
        if fv is None:
            return "--"
        s = f"{fv * scale:.{decimals}f}"
        if key in best and abs(fv - best[key]) < 1e-9:
            s = rf"\textbf{{{s}}}"
        return s

    def _pair(val_key: str, test_key: str, entry: dict,
              scale: float = 1.0, decimals: int = 4) -> str:
        """'val (test)' cell; bolded when val equals the best across all entries."""
        vv = _fv(entry.get(val_key))
        tv = _fv(entry.get(test_key))
        vs = f"{vv * scale:.{decimals}f}" if vv is not None else "--"
        ts = f"{tv * scale:.{decimals}f}" if tv is not None else "--"
        if vs == "--" and ts == "--":
            return "--"
        cell = rf"{vs}\,({ts})"
        if vv is not None and val_key in best and abs(vv - best[val_key]) < 1e-9:
            cell = rf"\textbf{{{cell}}}"
        return cell

    # ── Layout geometry ───────────────────────────────────────────────────────
    # Columns: [n_hp hparam cols] + RMSD + mod.acc + broad.acc + IDI-r + IDI-ρ + site + prot
    # Each reconstruction/GNN metric is a single "val (test)" column.
    n_hp    = len(selected_hparams)
    n_total = n_hp + 3 + 2 + 2   # hparams + 3 recon + 2 IDI + 2 GNN
    mode_title = {
        "base_pairs": "Base Pairs",
        "backbone":   "Backbone",
        "residues":   "Residues",
    }.get(mode, mode)
    col_fmt = "c" * n_hp + "ccc" + "cc" + "cc"

    recon_s = n_hp + 1; recon_e = recon_s + 2
    idi_s   = recon_e + 1; idi_e = idi_s + 1
    gnn_s   = idi_e  + 1; gnn_e = gnn_s + 1

    # ── Group and sort ────────────────────────────────────────────────────────
    groups: dict[str, list[dict]] = {}
    for e in entries:
        enc = e.get("hparams", {}).get("encoder_type", "unknown")
        groups.setdefault(enc, []).append(e)
    for enc in groups:
        groups[enc].sort(key=lambda x: x["model_name"])

    # ── Build LaTeX lines ─────────────────────────────────────────────────────
    lines: list[str] = [
        r"% Auto-generated by reconstruct_complete.py — do not edit manually.",
        r"% Requires in preamble: \usepackage{booktabs} \usepackage{amsmath}",
        r"% Each metric cell shows: val\,(test).",
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\caption{{Comparison of RNAcoder models — {mode_title} mode."
        r" Each cell shows val\,(test).}}",
        rf"\label{{tab:results_{mode}}}",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\renewcommand{\arraystretch}{1.15}",
        rf"\begin{{tabular}}{{{col_fmt}}}",
        r"\toprule",
    ]

    # Header row 1: group labels
    hp_span = rf"\multicolumn{{{n_hp}}}{{c}}{{}}" if n_hp > 0 else None
    h1_parts = ([hp_span] if hp_span else []) + [
        rf"\multicolumn{{3}}{{c}}{{Reconstruction}}",
        rf"\multicolumn{{2}}{{c}}{{IDI corr.\,$\uparrow$}}",
        rf"\multicolumn{{2}}{{c}}{{GNN AUC\,(\%)\,$\uparrow$}}",
    ]
    lines.append(" & ".join(h1_parts) + r" \\")
    lines.append(
        rf"\cmidrule(lr){{{recon_s}-{recon_e}}}"
        rf"\cmidrule(lr){{{idi_s}-{idi_e}}}"
        rf"\cmidrule(lr){{{gnn_s}-{gnn_e}}}"
    )

    # Header row 2: individual column names
    hp_header = (" & ".join(_HPARAM_LABELS.get(h, h) for h in selected_hparams) + " & "
                 ) if selected_hparams else ""
    lines.append(
        hp_header
        + r"RMSD\,({\AA})\,$\downarrow$ & Mod.\,acc.\,(\%)\,$\uparrow$"
        + r" & Broad\,acc.\,(\%)\,$\uparrow$"
        + r" & $r$ & $\rho$"
        + r" & Site & Prot \\"
    )
    lines.append(r"\midrule")

    # Data rows grouped by encoder type
    first_group = True
    for enc in _ENCODER_ORDER:
        if enc not in groups:
            continue
        if not first_group:
            lines.append(r"\midrule")
        first_group = False
        enc_label = _ENCODER_DISPLAY.get(enc, enc)
        lines.append(rf"\multicolumn{{{n_total}}}{{l}}{{\textit{{{enc_label}}}}} \\")
        lines.append(r"\addlinespace[2pt]")

        for e in groups[enc]:
            parts: list[str] = []

            for hp in selected_hparams:
                v = e.get("hparams", {}).get(hp)
                if v is None:
                    parts.append("--")
                elif isinstance(v, bool):
                    parts.append(r"\checkmark" if v else r"$\times$")
                else:
                    parts.append(str(v))

            parts += [
                _pair("val_rmsd_balanced",  "test_rmsd_balanced",  e, decimals=4),
                _pair("val_mod_res_acc",    "test_mod_res_acc",    e, scale=100, decimals=1),
                _pair("val_broad_res_acc",  "test_broad_res_acc",  e, scale=100, decimals=1),
                _single("idi_pearson_r",    e, decimals=4),
                _single("idi_spearman_rho", e, decimals=4),
                _pair("rna_site_val_auc",   "rna_site_test_auc",   e, scale=100, decimals=1),
                _pair("rna_prot_val_auc",   "rna_prot_test_auc",   e, scale=100, decimals=1),
            ]
            lines.append("  " + " & ".join(parts) + r" \\")

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description=(
            "Run the RNAcoder autoencoder once per batch, simultaneously saving "
            "reconstructions, latent embeddings, and RMSD scores, then generating "
            "a dashboard with UMAP, isostericity plots, and a performance summary."
        )
    )
    p.add_argument(
        "--model_name", type=str, required=True,
        help=(
            "Name of the run (e.g. 'my_run'). Paths are derived automatically:\n"
            "  checkpoint       = checkpoints/<mode>/<model_name>/best.pt\n"
            "  output_dir       = reconstructions/<mode>/<model_name>\n"
            "  embeddings_dir   = embeddings/<model_name>\n"
            "  output_csv       = scores/<mode>/<model_name>.csv\n"
            "  dashboard        = dashboard/<model_name>/"
        ),
    )
    p.add_argument("--dataset_path", type=Path, required=True,
                   help="Path to *_dataset_nr folder.")
    p.add_argument("--mode", type=str, required=True,
                   choices=["base_pairs", "backbone", "residues"])
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--skip_existing", action="store_true",
                   help="Skip writing reconstruction .pt files that already exist.")
    p.add_argument(
        "--debug", action="store_true",
        help=(
            "Run the full pipeline on a small subset (20 pairs) for fast iteration. "
            "All output paths are suffixed with '_debug' to avoid overwriting "
            "production files (e.g. embeddings/<model_name>_debug/, "
            "dashboard/<model_name>_debug/, etc.)."
        ),
    )
    p.add_argument(
        "--hparams", type=str, default=None,
        help=(
            "Architecture hyperparameters for checkpoints that lack 'model_config'. "
            "Accepts an inline JSON string or a path to a .json / .yaml file."
        ),
    )
    p.add_argument(
        "--compute_test_embeddings", action="store_true",
        help=(
            "If test-set embeddings are not found at "
            "embeddings/test_set_<model_name>/, compute them from the test "
            "RNA names in checkpoints/<mode>/<model_name>/splits.txt and save "
            "them before generating UMAP / isostericity plots. Use this when "
            "the model was trained before train.py was updated to save test "
            "embeddings automatically."
        ),
    )
    # ---- GNN downstream evaluation ------------------------------------------
    p.add_argument(
        "--run_gnn", action="store_true",
        help=(
            "After producing embeddings, train downstream GNNs on rna_site and "
            "rna_prot using those embeddings and report val/test metrics vs. a "
            "no-tokens baseline. The baseline is run once and cached in "
            "results/gnn_baseline/; the token model is always retrained."
        ),
    )
    p.add_argument(
        "--visualization", action=argparse.BooleanOptionalAction,
        default=True
    )
    p.add_argument(
        "--alignments_dir", type=Path,
        default=_REPO_ROOT / "latent_space_analysis" / "isostericity" / "alignments_processed",
        help=(
            "Directory containing *_alignment_processed.csv files used by "
            "plot_isostericity_evolution.py. Only relevant for --mode base_pairs. "
            "(default: latent_space_analysis/isostericity/alignments_processed/)"
        ),
    )
    p.add_argument(
        "--default_backbone_encoder", type=str, default="rnacoder_dinucleotide_5A_dim64",
        help=(
            "Name of the backbone encoder whose embeddings are used as companion "
            "edge tokens when --mode base_pairs. "
            "(default: rnacoder_dinucleotide_5A_dim64)"
        ),
    )
    p.add_argument(
        "--default_base_pairs_encoder", type=str, default="rnacoder_basepair_5A_dim64",
        help=(
            "Name of the base-pairs encoder whose embeddings are used as companion "
            "edge tokens when --mode backbone. "
            "(default: rnacoder_basepair_5A_dim64)"
        ),
    )
    p.add_argument(
        "--gnn_output", type=str, default="wandb",
        choices=["wandb", "tensorboard"],
        help="Logging backend for GNN training (default: wandb).",
    )
    p.add_argument(
        "--node_proj_dim", type=int, default=16,
        help=(
            "Project residue embeddings to this fixed dim before the GNN. "
            "Allows comparing models with different RNAcoder latent dims on an equal footing. "
            "(default: 16)"
        ),
    )
    p.add_argument(
        "--edge_proj_dim", type=int, default=16,
        help=(
            "Project base-pair / backbone embeddings to this fixed dim before the GNN. "
            "(default: 16)"
        ),
    )
    p.add_argument(
        "--display_name", type=str, default=None,
        help=(
            "Short, human-readable label for this model in the LaTeX results tables "
            "(e.g. 'EqV3 large' or 'v3'). If omitted, a label is derived automatically "
            "from the model name and stored in tables/results_registry.json, where it can "
            "also be edited manually."
        ),
    )
    p.add_argument(
        "--recompute", action="store_true", default=False,
        help=(
            "Force recomputation of dashboard plots that already exist on disk: "
            "benchmark_reconstructions.png, iso_vs_emb_idi_mat.png, "
            "iso_vs_emb_iso_mat.png, isostericity_evolution.png, umap_lw.png, "
            "umap_nt_pair.png. By default (False) these are skipped when present. "
            "performance_summary.txt is always recomputed regardless of this flag."
        ),
    )
    return p.parse_args()


if __name__ == "__main__":
    reconstruct_embed_score(parse_args())
