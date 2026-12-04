"""Consolidate a GNN-tasks token embeddings directory into one file per token type.

embeddings/GNN_tasks_<encoder>[_all_modifications]/ holds one subdirectory
per PDB, each with a small .pt file per token type built there: residues.pt,
backbone.pt, and/or base_pairs.pt. Usually just one of the three (an encoder
directory is normally built for a single mode), but when the SAME encoder is
reused as residue_encoder, base_pairs_encoder, and backbone_encoder at once
(RNAcoder's "unified encoder" configs), all three land in the same per-PDB
directory. RNAcoderGraphRepresentation.to_pyg() used to torch.load() one of
these files per PDB per epoch (until cache_representations warms up), which
for a task like rna_prot (852 structures) means ~850 tiny network-filesystem
reads per seed, redone independently by every seed process since that cache
is in-memory-only and never shared.

This script merges every per-PDB file of a given token type into a single
"consolidated_<stem>.pt" ({pdbid: token_dict}) placed alongside the per-PDB
files, so RNAcoderGraphRepresentation can load a whole encoder's tokens for
one type in a single read at __init__ time instead of one read per PDB per
epoch. It never touches or deletes the original per-PDB files.

Usage:
    python src/RNAcoder/GNN/consolidate_gnn_tokens.py
    python src/RNAcoder/GNN/consolidate_gnn_tokens.py --root embeddings --pattern "GNN_tasks_*"
    python src/RNAcoder/GNN/consolidate_gnn_tokens.py --force   # rebuild even if already present
    python src/RNAcoder/GNN/consolidate_gnn_tokens.py --num_workers 8
"""

import argparse
from pathlib import Path

import torch
from joblib import Parallel, delayed

TOKEN_STEMS = (
    "residues", "backbone", "base_pairs", "nucleotide_pairs",
)


def consolidated_path_for(embeddings_dir, stem: str) -> Path:
    return Path(embeddings_dir) / f"consolidated_{stem}.pt"


def _discover_stems(embeddings_dir: Path) -> set[str]:
    """Peek at PDB subdirectories until every token stem present is seen."""
    stems = set()
    for pdb_dir in embeddings_dir.iterdir():
        if not pdb_dir.is_dir():
            continue
        stems.update(p.stem for p in pdb_dir.glob("*.pt") if p.stem in TOKEN_STEMS)
        if len(stems) == len(TOKEN_STEMS):
            break
    return stems


def _load_one_pdb(pdb_dir: Path, stems: set[str]):
    """Return (pdbid, {stem: token_dict}) for whichever of *stems* this PDB
    directory has a file for, or None if it has none of them."""
    out = {}
    for p in pdb_dir.glob("*.pt"):
        if p.stem in stems:
            out[p.stem] = torch.load(p, weights_only=True)
    if not out:
        return None
    return pdb_dir.name, out


def consolidate_one(embeddings_dir: Path, force: bool = False, num_workers: int = 1) -> bool:
    """Build embeddings_dir/consolidated_<stem>.pt for each token stem present.

    The per-PDB reads are I/O-latency bound (many small files, typically on
    a network filesystem), not CPU bound, so *num_workers* > 1 reads them
    concurrently with threads (torch.load releases the GIL during I/O) --
    it does not spawn worker processes.

    Returns True if at least one consolidated file was (re)written, False if
    everything was already up to date (or there was nothing to consolidate).
    """
    embeddings_dir = Path(embeddings_dir)
    if not embeddings_dir.is_dir():
        return False

    stems = _discover_stems(embeddings_dir)
    if not stems:
        return False
    pending_stems = stems if force else {
        s for s in stems if not consolidated_path_for(embeddings_dir, s).exists()
    }
    if not pending_stems:
        return False

    pdb_dirs = sorted(p for p in embeddings_dir.iterdir() if p.is_dir())
    if num_workers > 1:
        results = Parallel(n_jobs=num_workers, prefer="threads")(
            delayed(_load_one_pdb)(pdb_dir, pending_stems) for pdb_dir in pdb_dirs
        )
    else:
        results = [_load_one_pdb(pdb_dir, pending_stems) for pdb_dir in pdb_dirs]

    merged_by_stem = {s: {} for s in pending_stems}
    for r in results:
        if r is None:
            continue
        pdbid, per_stem = r
        for stem, tokens in per_stem.items():
            merged_by_stem[stem][pdbid] = tokens

    wrote_any = False
    for stem, merged in merged_by_stem.items():
        if not merged:
            continue
        torch.save(merged, consolidated_path_for(embeddings_dir, stem))
        wrote_any = True
    return wrote_any


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="embeddings", help="Directory containing GNN_tasks_* token folders")
    parser.add_argument(
        "--pattern", default="GNN_tasks_*",
        help="Glob (relative to --root) selecting which token folders to consolidate",
    )
    parser.add_argument("--force", action="store_true", help="Rebuild consolidated files even if already present")
    parser.add_argument(
        "--num_workers", type=int, default=1,
        help="Threads used to read per-PDB files concurrently within each directory (I/O-bound, not CPU-bound)",
    )
    args = parser.parse_args()

    root = Path(args.root)
    dirs = sorted(d for d in root.glob(args.pattern) if d.is_dir())
    print(f"Found {len(dirs)} token directories matching {args.pattern!r} under {root}")

    n_done = 0
    for d in dirs:
        did = consolidate_one(d, force=args.force, num_workers=args.num_workers)
        n_done += did
        print(f"  {d.name}: {'consolidated' if did else 'skipped (up to date or empty)'}")
    print(f"Consolidated {n_done}/{len(dirs)} directories.")


if __name__ == "__main__":
    main()
