#!/usr/bin/env python3
"""Build a BiHiTo-embedding token cache for the GNN-tasks residues dataset, in the same
on-disk format RNAcoder's own residue autoencoders produce (see run_one_exp.py's
_encode_gnn_tasks_if_missing / RNAcoder.evaluation.embeddings._encode_dataset_streaming), so
it can be passed straight to run_one_exp.py as --residue_encoder bihito_meanpool
--use_residue_tokens --residue_tokens_dim 128, exactly like any RNAcoder residue-encoder
checkpoint.

BiHiTo (github.com/RuochongZheng/BiHiTo, AAAI 2026) is Bio2Token's hierarchical successor: a
bidirectional-Mamba, all-atom encoder whose FSQ quantizer runs 5 biologically-structured
levels (global topology -> sparse backbone -> complete cref/C3' backbone -> complete backbone
-> all atoms) and linearly mixes them back into one 128-d per-atom embedding -- see
src/RNAcoder/GNN/bihito/model.py's docstring. Every downstream GNN task here consumes
RESIDUE-level node features, so this script mean-pools BiHiTo's per-atom embeddings over each
residue's own atoms; mean (not attentive) pooling is deliberate, so that the baseline gets no
learned pooling that RNAcoder's tokens do not get either.

Coordinates are read directly from RNAcoder's own atom37 tensors (no PDB parsing) and
reordered into BiHiTo's canonical per-residue atom layout (12 backbone atoms with C3' as the
reference/"cref" atom, then 10/11/8/8 sidechain atoms for A/G/C/U). BiHiTo's hierarchical
quantizer also needs, per atom, whether it is the residue's reference atom (cref_mask) and
whether it is any backbone atom (bb_mask) -- both are derived here from the same
backbone/sidechain atom-order table. Only standard A/C/G/U residues are encoded, and within a
residue only atoms actually present (RNATOM37 atom_mask) are included.

Long chains are split into windows of at most --max_chunk_atoms atoms (default 4096, matching
upstream's own configs/data.yaml max_length).

Usage:
    python src/RNAcoder/GNN/build_bihito_tokens.py
    python src/RNAcoder/GNN/build_bihito_tokens.py --debug --recompute
    python src/RNAcoder/GNN/build_bihito_tokens.py --checkpoint_path /path/to/BiHiTo.pt

Without --checkpoint_path, the checkpoint is downloaded from the Hugging Face Hub with
huggingface_hub (installed by setup_env.sh).
"""

import argparse
import re
from pathlib import Path

import torch
from tqdm import tqdm

from RNAcoder.constants import NT_INDEX_TO_NT_TYPE
from RNAcoder.constants.atom_types import RNATOM37
from RNAcoder.dataset import ResiduePairDataset
from RNAcoder.GNN.bihito import BiHiTo
from RNAcoder.GNN.consolidate_gnn_tokens import consolidate_one

script_dir = Path(__file__).resolve().parent
repo_root = script_dir.parents[2]

# BiHiTo's canonical per-residue atom order (backbone, then sidechain) -- identical to
# Bio2Token's own; trimmed from upstream BiHiTo/data/utils/molecule_conventions.py's
# BB_ATOMS_RNA / SC_ATOMS_RNA / RNA_C_REF, restricted to the RNA entries.
_BB_ATOMS_RNA = ["P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "O2'", "C1'"]
_CREF_LOCAL_INDEX = 7  # C3' within _BB_ATOMS_RNA -- upstream's RNA_C_REF / BiHiTo's cref reference atom
_SC_ATOMS_RNA = {
    "A": ["N9", "C8", "N7", "C5", "C6", "N6", "N1", "C2", "N3", "C4"],
    "G": ["N9", "C8", "N7", "C5", "C6", "O6", "N1", "C2", "N2", "N3", "C4"],
    "C": ["N1", "C2", "O2", "C6", "C5", "N4", "N3", "C4"],
    "U": ["N1", "C2", "O2", "C6", "C5", "N3", "C4", "O4"],
}
_STANDARD_NT = frozenset(_SC_ATOMS_RNA)

# {nt: [RNATOM37 rank for each name in _BB_ATOMS_RNA + _SC_ATOMS_RNA[nt]]}, built once.
_ATOM_ORDER_RANKS = {
    nt: [
        {name: rank for rank, name in enumerate(RNATOM37[nt]) if name is not None}[atom_name]
        for atom_name in (_BB_ATOMS_RNA + _SC_ATOMS_RNA[nt])
    ]
    for nt in _STANDARD_NT
}

_THRESHOLD = 5.0  # matches residues_dataset_5A_GNN_tasks_all_modifications (see main() for why this dataset)


def _chain_sort_key(node_id: str):
    """Sort residues within a chain by residue number, falling back to a lexicographic key
    for the (rare) non-numeric residue id."""
    resid = node_id.split(".")[2]
    match = re.match(r"-?\d+", resid)
    # Insertion-code suffix as a tiebreaker ("21" < "21A" < "21B"), matching PDB file order.
    return (0, int(match.group()), resid[match.end():]) if match else (1, 0, resid)


def _residue_atoms(sample, nt_full):
    """Return (present_local_indices, coords[n_present, 3]) for one residue's sample dict,
    where present_local_indices index into _BB_ATOMS_RNA + _SC_ATOMS_RNA[nt_full] (i.e. 0-11
    is backbone -- index _CREF_LOCAL_INDEX is the cref/C3' atom -- and 12+ is sidechain)."""
    ranks = _ATOM_ORDER_RANKS[nt_full]
    atom_mask = sample["atom_mask"].reshape(-1, sample["atom_mask"].shape[-1])[0]
    coords = sample["coords"].reshape(-1, sample["coords"].shape[-2], 3)[0]
    present_local = [i for i, rank in enumerate(ranks) if bool(atom_mask[rank])]
    present_coords = coords[[ranks[i] for i in present_local]]
    return present_local, present_coords


def _build_variant_token_dict(rna_names, dataset, model, device, max_chunk_atoms, output_dir=None):
    """Return {rna_name: {node_id: embedding(128,)}} for every node in *rna_names* that has
    at least one standard-residue atom present."""
    by_rna: dict[str, dict[str, torch.Tensor]] = {}
    for rna_name, node_ids in tqdm(rna_names.items(), desc="[bihito] Encoding RNAs"):
        by_chain: dict[str, list[str]] = {}
        for node_id in node_ids:
            by_chain.setdefault(node_id.split(".")[1], []).append(node_id)

        token_dict: dict[str, torch.Tensor] = {}
        for chain, chain_node_ids in by_chain.items():
            chain_node_ids = sorted(chain_node_ids, key=_chain_sort_key)

            # Per residue: (node_id, local atom indices into BB+SC order, coords).
            residues = []
            for node_id in chain_node_ids:
                sample = dataset[dataset.all_residue_pairs[node_id]]
                # residue_types == -1 for residues with no RNATOM37 entry (nt_types="all") -- never standard A/C/G/U.
                nt_full = NT_INDEX_TO_NT_TYPE.get(int(sample["residue_types"].reshape(-1)[0]))
                if nt_full not in _STANDARD_NT:
                    continue
                present_local, present_coords = _residue_atoms(sample, nt_full)
                if not present_local:
                    continue
                residues.append((node_id, present_local, present_coords))
            if not residues:
                continue

            # Chunk by atom-count budget (never splitting a residue's own atoms across
            # chunks) -- see module docstring for why (BiHiTo's own training-length regime).
            chunk, chunk_atoms = [], 0
            chunks = []
            for residue in residues:
                n_atoms = len(residue[1])
                if chunk and chunk_atoms + n_atoms > max_chunk_atoms:
                    chunks.append(chunk)
                    chunk, chunk_atoms = [], 0
                chunk.append(residue)
                chunk_atoms += n_atoms
            if chunk:
                chunks.append(chunk)

            for res_chunk in chunks:
                coords_flat = torch.cat([r[2] for r in res_chunk], dim=0).float()  # (n_atoms_total, 3)
                residue_ids = torch.cat([
                    torch.full((len(r[1]),), i, dtype=torch.long) for i, r in enumerate(res_chunk)
                ])
                local_indices = torch.cat([torch.tensor(r[1], dtype=torch.long) for r in res_chunk])
                cref_mask = local_indices == _CREF_LOCAL_INDEX
                bb_mask = local_indices < len(_BB_ATOMS_RNA)  # includes cref, matching upstream's RNA_BB_REF+RNA_C_REF split

                structure = coords_flat - coords_flat.mean(dim=0, keepdim=True)  # upstream's own barycenter centering
                structure = structure[None].to(device)  # (1, n_atoms_total, 3)
                cref_mask = cref_mask[None].to(device)
                bb_mask = bb_mask[None].to(device)

                with torch.inference_mode():
                    embedding = model.encode(structure, cref_mask, bb_mask)[0].detach().cpu()  # (n_atoms_total, 128)

                n_residues = len(res_chunk)
                pooled = torch.zeros(n_residues, embedding.shape[-1])
                counts = torch.zeros(n_residues, 1)
                pooled.index_add_(0, residue_ids, embedding)
                counts.index_add_(0, residue_ids, torch.ones(residue_ids.shape[0], 1))
                pooled = pooled / counts.clamp(min=1)

                for i, (node_id, _, _) in enumerate(res_chunk):
                    token_dict[node_id] = pooled[i]

        if token_dict:
            by_rna[rna_name] = token_dict
            # Write each RNA as soon as it's encoded (not only at the very end), so an
            # interrupted/sharded run keeps its progress and can resume without --recompute.
            if output_dir is not None:
                (output_dir / rna_name).mkdir(parents=True, exist_ok=True)
                torch.save(token_dict, output_dir / rna_name / "residues.pt")
    return by_rna


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--checkpoint_path", default=None,
        help="Local path to the BiHiTo.pt checkpoint file. If omitted, it's downloaded from "
             "huggingface.co/wuming251/BiHiTo and cached under --cache_dir.",
    )
    parser.add_argument(
        "--cache_dir", default=None,
        help="Directory to cache the downloaded checkpoint in (default: ~/.cache/rnacoder_baselines).",
    )
    parser.add_argument(
        "--max_chunk_atoms", type=int, default=4096,
        help="Split each chain into windows of at most this many atoms before encoding "
             "(default: 4096, matching upstream BiHiTo/Bio2Token's own configs/data.yaml "
             "max_length -- see module docstring).",
    )
    parser.add_argument("--recompute", action="store_true", help="Re-encode RNAs that already have a residues.pt")
    parser.add_argument("--debug", action="store_true", help="Only encode the first 20 RNAs")
    parser.add_argument("--num_workers", type=int, default=4, help="ResiduePairDataset num_workers used only for construction bookkeeping")
    parser.add_argument(
        "--num_shards", type=int, default=1,
        help="Split the RNAs into this many shards (balanced by residue count) and encode only "
             "--shard_id's, so several jobs can encode in parallel. Consolidation is skipped "
             "when > 1: rerun once with the default --num_shards 1 (and no --recompute) after "
             "every shard finishes to build consolidated_*.pt.",
    )
    parser.add_argument("--shard_id", type=int, default=0, help="Which shard to encode, in [0, --num_shards).")
    args = parser.parse_args()

    encoder_name = "bihito_meanpool"
    output_dir = repo_root / "embeddings" / f"GNN_tasks_{encoder_name}"

    # The _all_modifications dataset (nt_types="all") skips local-frame canonicalization, so its
    # coords are the raw global-frame PDB coordinates this encoder needs: residues are fed as
    # a whole chain, so they must keep their true relative positions. The plain
    # residues_dataset_5A_GNN_tasks stores each residue in its own local frame (all residues
    # stacked at the origin), which is only valid for per-residue encoders.
    dataset_path = repo_root / "data" / f"residues_dataset_{int(_THRESHOLD)}A_GNN_tasks_all_modifications"
    if not dataset_path.exists():
        raise ValueError(f"Dataset path not found: {dataset_path}")
    dataset = ResiduePairDataset(
        pair_type="residues",
        residue_pair_dataset_path=str(dataset_path),
        build_graph=False,
        threshold=_THRESHOLD,
        nt_types="all",
    )
    print(f"[bihito GNN tasks dataset] {len(dataset.all_residue_pairs)} residues loaded from {dataset_path}")

    all_names = list(dataset.all_residue_pairs.keys())
    rna_names: dict[str, list[str]] = {}
    for node_id in all_names:
        rna_names.setdefault(node_id.split(".")[0], []).append(node_id)

    if args.num_shards > 1:
        # Round-robin over RNAs sorted by size (largest first), so each shard gets a similar
        # share of the few huge ribosomal RNAs that dominate the encoding time.
        by_size = sorted(rna_names, key=lambda rna: (-len(rna_names[rna]), rna))
        rna_names = {rna: rna_names[rna] for i, rna in enumerate(by_size) if i % args.num_shards == args.shard_id}
        print(f"[bihito] Shard {args.shard_id}/{args.num_shards}: {len(rna_names)} RNA(s).")

    if not args.recompute:
        before = len(rna_names)
        rna_names = {
            rna: nodes for rna, nodes in rna_names.items()
            if not (output_dir / rna / "residues.pt").exists()
        }
        if before != len(rna_names):
            print(f"[bihito] {before - len(rna_names)} RNA(s) already encoded -- encoding {len(rna_names)} of {before}.")

    if args.debug:
        rna_names = dict(list(rna_names.items())[:20])

    if not rna_names:
        print(f"[bihito] All embeddings already exist in {output_dir} -- skipping encoding.")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = BiHiTo.from_pretrained(args.checkpoint_path, cache_dir=args.cache_dir).to(device).eval()
        print(f"Loaded BiHiTo ({sum(p.numel() for p in model.parameters())} params)")

        output_dir.mkdir(parents=True, exist_ok=True)
        by_rna = _build_variant_token_dict(rna_names, dataset, model, device, args.max_chunk_atoms, output_dir=output_dir)
        print(f"[bihito] Embeddings written to {output_dir} ({len(by_rna)} RNA(s)).")

    if args.num_shards > 1:
        print("[bihito] Sharded run -- skipping consolidation (rerun with --num_shards 1 once every shard is done).")
        return
    consolidate_one(output_dir, force=args.recompute, num_workers=args.num_workers)
    print(f"\nUse with: --residue_encoder {encoder_name} --use_residue_tokens --residue_tokens_dim 128")


if __name__ == "__main__":
    main()
