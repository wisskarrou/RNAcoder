#!/usr/bin/env python3
"""Build POCKET-LEVEL RiboSphere / BiHiTo residue-token caches for a pocket task (rna_ligand by
default), i.e. each pocket of data/GNN/<task_data_dir>/dataset/*.json is encoded on its own, so
the encoder only sees the pocket's residues and none of the rest of the RNA.

The whole-RNA caches (build_ribosphere_tokens.py / build_bihito_tokens.py) encode every chain of
every GNN-tasks PDB entry in full, so a pocket residue's embedding there carries context from the
whole molecule. Here the exact same encoding code (each script's own _build_variant_token_dict,
imported, unchanged) is run with the pocket's node ids as the only residues: residues are still
grouped by chain and fed in chain sequence order, standard A/C/G/U only, with the same coordinates
(the global-frame residues_dataset_5A_GNN_tasks_all_modifications dataset both scripts read).
Only the context changes: the encoded sequence is the pocket's residues of that chain, so pocket
residues that are far apart in sequence become neighbours in the encoder's input (neither model
takes residue numbers -- RiboSphere's relative positions are torch.arange over the input).

Output: embeddings/GNN_tasks_<encoder_name>_pockets_<task_data_dir>/, in the usual
per-PDB-folder + consolidated_residues.pt layout ({pdbid: {node_id: token}}), which run_one_exp.py
reads with --pocket_level_tokens. Tokens are keyed by PDB id like every other cache (the
representation looks them up by graph.graph["pdbid"]): the pockets of one PDB entry are encoded
separately and their token dicts merged, which is only valid because no residue belongs to two
pockets of the same entry -- checked here, the script stops otherwise.

Usage:
    python src/RNAcoder/GNN/build_pocket_level_tokens.py --encoder ribosphere
    python src/RNAcoder/GNN/build_pocket_level_tokens.py --encoder bihito --cache_dir /path/to/cache
    python src/RNAcoder/GNN/build_pocket_level_tokens.py --encoder ribosphere --task_data_dir rna_ligand --recompute
"""

import argparse
import json
import shutil
from pathlib import Path

import torch

from RNAcoder.dataset import ResiduePairDataset
from RNAcoder.GNN import build_bihito_tokens, build_ribosphere_tokens
from RNAcoder.GNN.consolidate_gnn_tokens import consolidate_one

script_dir = Path(__file__).resolve().parent
repo_root = script_dir.parents[2]

_THRESHOLD = 5.0  # same dataset as build_ribosphere_tokens.py / build_bihito_tokens.py


def _load_pockets(task_dir: Path) -> dict[str, tuple[str, list[str]]]:
    """Return {pocket_name: (pdbid, [node_id, ...])} for every pocket JSON of *task_dir*/dataset."""
    pockets = {}
    for path in sorted((task_dir / "dataset").glob("*.json")):
        if path.name == "bidict.json":
            continue
        with open(path) as f:
            graph = json.load(f)
        pockets[graph["graph"]["name"]] = (graph["graph"]["pdbid"], [node["id"] for node in graph["nodes"]])
    if not pockets:
        raise ValueError(f"No pocket JSON in {task_dir / 'dataset'}")
    return pockets


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--encoder", required=True, choices=["ribosphere", "bihito"])
    parser.add_argument("--task_data_dir", default="rna_ligand", help="Pocket task folder under data/GNN/.")
    parser.add_argument(
        "--variant", default="backbone-base-vocab4375",
        help="RiboSphere checkpoint variant (as build_ribosphere_tokens.py; the default is the one of the "
             "whole-RNA cache used downstream, GNN_tasks_ribosphere_backbone_base_vocab4375).",
    )
    parser.add_argument("--hf_repo", default=build_ribosphere_tokens._HF_REPO, help="RiboSphere HF repo.")
    parser.add_argument("--checkpoint_path", default=None, help="BiHiTo: local BiHiTo.pt (as build_bihito_tokens.py).")
    parser.add_argument("--cache_dir", default=None, help="BiHiTo: checkpoint download cache (as build_bihito_tokens.py).")
    parser.add_argument("--max_chunk_residues", type=int, default=512, help="RiboSphere chunk size (pockets are far below it).")
    parser.add_argument("--max_chunk_atoms", type=int, default=4096, help="BiHiTo chunk size (pockets are far below it).")
    parser.add_argument("--recompute", action="store_true", help="Delete and rebuild an existing output folder.")
    args = parser.parse_args()

    task_dir = repo_root / "data" / "GNN" / args.task_data_dir
    if args.encoder == "ribosphere":
        encoder_name = f"ribosphere_{args.variant.replace('-', '_')}"
    else:
        encoder_name = "bihito_meanpool"
    output_dir = repo_root / "embeddings" / f"GNN_tasks_{encoder_name}_pockets_{args.task_data_dir}"
    if output_dir.exists():
        if not args.recompute:
            print(f"[pocket tokens] {output_dir} already exists -- pass --recompute to rebuild it.")
            return
        shutil.rmtree(output_dir)

    pockets = _load_pockets(task_dir)

    # Merging the pockets of one entry under its pdbid is only valid if they share no residue.
    owner: dict[str, str] = {}
    for pocket_name, (_, node_ids) in pockets.items():
        for node_id in node_ids:
            if node_id in owner:
                raise ValueError(
                    f"{node_id} belongs to pockets {owner[node_id]} and {pocket_name}: pocket-level tokens "
                    "keyed by pdbid would be ambiguous"
                )
            owner[node_id] = pocket_name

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
    print(f"[pocket tokens] {len(dataset.all_residue_pairs)} residues loaded from {dataset_path}")

    # Pocket residues absent from the dataset can't be encoded; they end up with the usual
    # "missing token" zero row downstream, exactly as in the whole-RNA caches.
    rna_names: dict[str, list[str]] = {}
    n_absent = 0
    for pocket_name, (_, node_ids) in pockets.items():
        present = [n for n in node_ids if n in dataset.all_residue_pairs]
        n_absent += len(node_ids) - len(present)
        if present:
            rna_names[pocket_name] = present
    n_nodes = sum(len(node_ids) for _, node_ids in pockets.values())
    print(f"[pocket tokens] {len(pockets)} pockets, {n_nodes} residues, {n_absent} absent from the dataset")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.encoder == "ribosphere":
        from RNAcoder.GNN.ribosphere import RiboSphere

        model = RiboSphere.from_pretrained(args.hf_repo, variant=args.variant).to(device).eval()
        by_pocket = build_ribosphere_tokens._build_variant_token_dict(
            rna_names, dataset, model, device, args.max_chunk_residues
        )
        tokens_dim = 512
    else:
        from RNAcoder.GNN.bihito import BiHiTo

        model = BiHiTo.from_pretrained(args.checkpoint_path, cache_dir=args.cache_dir).to(device).eval()
        by_pocket = build_bihito_tokens._build_variant_token_dict(
            rna_names, dataset, model, device, args.max_chunk_atoms
        )
        tokens_dim = 128

    by_pdbid: dict[str, dict[str, torch.Tensor]] = {}
    for pocket_name, token_dict in by_pocket.items():
        by_pdbid.setdefault(pockets[pocket_name][0], {}).update(token_dict)
    for pdbid, token_dict in by_pdbid.items():
        (output_dir / pdbid).mkdir(parents=True, exist_ok=True)
        torch.save(token_dict, output_dir / pdbid / "residues.pt")
    n_tokens = sum(len(t) for t in by_pdbid.values())
    print(
        f"[pocket tokens] {n_tokens}/{n_nodes} residues encoded ({len(by_pocket)}/{len(pockets)} pockets, "
        f"{len(by_pdbid)} PDB entries) -> {output_dir}"
    )

    consolidate_one(output_dir, force=True)
    print(
        f"\nUse with: --task_data_dir {args.task_data_dir} --residue_encoder {encoder_name} --use_residue_tokens "
        f"--residue_tokens_dim {tokens_dim} --pocket_level_tokens"
    )


if __name__ == "__main__":
    main()
