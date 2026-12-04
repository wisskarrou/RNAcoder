#!/usr/bin/env python3
"""Build a RiboSphere-embedding token cache for the GNN-tasks residues dataset,
in the same on-disk format RNAcoder's own residue autoencoders produce (see
run_one_exp.py's _encode_gnn_tasks_if_missing / RNAcoder.evaluation.embeddings
._encode_dataset_streaming), so it can be passed straight to run_one_exp.py as
--residue_encoder <variant> --use_residue_tokens --residue_tokens_dim 512,
exactly like any RNAcoder residue-encoder checkpoint.

RiboSphere (github.com/Zhangz312/RiboSphere) is a structural RNA tokenizer:
a geometric Transformer encodes each nucleotide's backbone + base-orientation
atoms into a continuous per-nucleotide embedding (`encoder_states`, 256-d),
which finite-scalar quantization then maps to one discrete token per
nucleotide. This script caches the *quantized* states (`quantized_states`,
512-d = n_channels_decoder for every released variant): the FSQ code of each
nucleotide's token, passed through the quantizer's output projection -- i.e. the
same per-token vector RiboSphere's own decoder is conditioned on
(model.decode -> quantizer.indices_to_codes). It takes one of at most
codebook_size distinct values, so the graph features are RiboSphere's discrete
structural tokens rather than its pre-quantization continuous embedding -- see
src/RNAcoder/GNN/ribosphere/ (vendored model code) for the encoder itself.

Coordinates are read directly from RNAcoder's own atom37 tensors (no PDB/
biotite parsing): for each residue, the 11 RiboSphere backbone-base atoms
(P, C5', C4', C3', C2', C1', O5', O4', O3', O2', N9-or-N1) are the RNATOM37
ranks [0, 4, 5, 7, 9, 12, 3, 6, 8, 10, 13] (see atom_types.RNATOM37's
per-residue-type tuples / the BACKBONE_ONLY_RNATOM37_RANKS comment for the
first 10; rank 13 is the glycosidic-bond atom, N9 for purines / N1 for
pyrimidines in every standard base). Matching upstream RiboSphere's own
prepare_rna_coordinates(), only standard A/C/G/U residues with all 11 atoms
present are encoded; every other residue is left out of the token dict
entirely, which RNAcoderGraphRepresentation already treats as "missing token"
(zero row + a missing flag) -- the same fallback used for any RNA whose
residue encoder simply hasn't covered it yet.

RiboSphere's Transformer attends across the full nucleotide sequence (local
window + rotary relative position), so residues are grouped by (pdbid, chain)
and fed through the encoder in chain sequence order -- concatenating chains
would introduce a fake adjacency at chain breaks that RiboSphere was never
trained on.

Long chains are additionally split into --max_chunk_residues-sized windows
before encoding (default 512, matching the max_residues default of upstream
RiboSphere's own prepare_rna_coordinates()): the model's PairwiseFeatureEmbedder
(n_channels_pair=64) materializes an O(L^2) (B, L, L, 64) tensor, so a single
very long chain (e.g. a full rRNA, thousands of nucleotides) can OOM even
though the ~41M-param encoder itself is tiny. Every residue still gets an
embedding this way; only the attention/pairwise context is confined to its
own chunk (local window_size=8 attention + rotary relative position mean this
mostly affects long-range context that a 16 GB GPU can't afford anyway).

Usage:
    python src/RNAcoder/GNN/build_ribosphere_tokens.py
    python src/RNAcoder/GNN/build_ribosphere_tokens.py --variant backbone-base-vocab1000
    python src/RNAcoder/GNN/build_ribosphere_tokens.py --debug --recompute

Requires `safetensors` and `huggingface_hub` (installed by setup_env.sh).
The first run downloads the selected checkpoint from
https://huggingface.co/zz312/RiboSphere (cached locally by huggingface_hub
afterwards).
"""

import argparse
import re
from pathlib import Path

import torch
from tqdm import tqdm

from RNAcoder.constants import NT_INDEX_TO_NT_TYPE
from RNAcoder.dataset import ResiduePairDataset
from RNAcoder.GNN.consolidate_gnn_tokens import consolidate_one
from RNAcoder.GNN.ribosphere import RiboSphere

script_dir = Path(__file__).resolve().parent
repo_root = script_dir.parents[2]

# RiboSphere's backbone-base ("a11") atom order is
# P, C5', C4', C3', C2', C1', O5', O4', O3', O2', N9/N1 -- expressed here as
# RNATOM37 ranks (identical across every RNATOM37 residue-type tuple; see
# this module's docstring).
_RIBOSPHERE_RANKS = [0, 4, 5, 7, 9, 12, 3, 6, 8, 10, 13]
_STANDARD_NT = frozenset({"A", "C", "G", "U"})

_HF_REPO = "zz312/RiboSphere"
_THRESHOLD = 5.0  # matches residues_dataset_5A_GNN_tasks_all_modifications (see main() for why this dataset)


def _chain_sort_key(node_id: str):
    """Sort residues within a chain by residue number, falling back to a
    lexicographic key for the (rare) non-numeric residue id."""
    resid = node_id.split(".")[2]
    match = re.match(r"-?\d+", resid)
    # Insertion-code suffix as a tiebreaker ("21" < "21A" < "21B"), matching PDB file order.
    return (0, int(match.group()), resid[match.end():]) if match else (1, 0, resid)


def _build_variant_token_dict(rna_names, dataset, model, device, max_chunk_residues, output_dir=None):
    """Return {rna_name: {node_id: quantized_state(512,)}} for every node in
    *rna_names* that has a complete standard-residue backbone-base geometry."""
    by_rna: dict[str, dict[str, torch.Tensor]] = {}
    for rna_name, node_ids in tqdm(rna_names.items(), desc="[ribosphere] Encoding RNAs"):
        by_chain: dict[str, list[str]] = {}
        for node_id in node_ids:
            by_chain.setdefault(node_id.split(".")[1], []).append(node_id)

        token_dict: dict[str, torch.Tensor] = {}
        for chain, chain_node_ids in by_chain.items():
            chain_node_ids = sorted(chain_node_ids, key=_chain_sort_key)

            coords_11, valid_node_ids = [], []
            for node_id in chain_node_ids:
                sample = dataset[dataset.all_residue_pairs[node_id]]
                # residue_types == -1 for residues with no RNATOM37 entry (nt_types="all") -- never standard A/C/G/U.
                nt_full = NT_INDEX_TO_NT_TYPE.get(int(sample["residue_types"].reshape(-1)[0]))
                if nt_full not in _STANDARD_NT:
                    continue
                atom_mask = sample["atom_mask"].reshape(-1, sample["atom_mask"].shape[-1])[0]
                if not bool(atom_mask[_RIBOSPHERE_RANKS].all()):
                    continue
                coords = sample["coords"].reshape(-1, sample["coords"].shape[-2], 3)[0]
                coords_11.append(coords[_RIBOSPHERE_RANKS])
                valid_node_ids.append(node_id)

            if not valid_node_ids:
                continue

            # Chunk long chains -- see module docstring (PairwiseFeatureEmbedder
            # is O(L^2) in memory).
            for start in range(0, len(valid_node_ids), max_chunk_residues):
                chunk_node_ids = valid_node_ids[start:start + max_chunk_residues]
                chunk_coords = torch.stack(coords_11[start:start + max_chunk_residues])
                chunk_coords = chunk_coords.unsqueeze(0).to(device)  # (1, l, 11, 3)
                with torch.inference_mode():
                    _, quantized_states, _ = model.encode(chunk_coords, preprocess=True)
                for i, node_id in enumerate(chunk_node_ids):
                    token_dict[node_id] = quantized_states[0, i].detach().cpu()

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
        "--variant", default="backbone-base-vocab4375",
        help="RiboSphere checkpoint variant (see https://huggingface.co/zz312/RiboSphere). "
             "Default uses the 11-atom backbone+base-anchor representation at the largest "
             "released FSQ vocabulary (4375) -- every variant shares the same 512-d quantized "
             "output, so the larger vocabulary costs nothing downstream while giving the best "
             "reported reconstruction fidelity among the backbone-base checkpoints.",
    )
    parser.add_argument("--hf_repo", default=_HF_REPO)
    parser.add_argument(
        "--max_chunk_residues", type=int, default=512,
        help="Split each chain into windows of at most this many residues before encoding "
             "(default: 512, matching upstream RiboSphere's own prepare_rna_coordinates() "
             "max_residues default). PairwiseFeatureEmbedder is O(L^2) in memory, so a very "
             "long chain (e.g. a full rRNA) can OOM a 16 GB GPU well before the ~41M-param "
             "encoder itself would -- lower this if you still hit CUDA OOM.",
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

    encoder_name = f"ribosphere_{args.variant.replace('-', '_')}"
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
    print(f"[ribosphere GNN tasks dataset] {len(dataset.all_residue_pairs)} residues loaded from {dataset_path}")

    all_names = list(dataset.all_residue_pairs.keys())
    rna_names: dict[str, list[str]] = {}
    for node_id in all_names:
        rna_names.setdefault(node_id.split(".")[0], []).append(node_id)

    if args.num_shards > 1:
        # Round-robin over RNAs sorted by size (largest first), so each shard gets a similar
        # share of the few huge ribosomal RNAs that dominate the encoding time.
        by_size = sorted(rna_names, key=lambda rna: (-len(rna_names[rna]), rna))
        rna_names = {rna: rna_names[rna] for i, rna in enumerate(by_size) if i % args.num_shards == args.shard_id}
        print(f"[ribosphere] Shard {args.shard_id}/{args.num_shards}: {len(rna_names)} RNA(s).")

    if not args.recompute:
        before = len(rna_names)
        rna_names = {
            rna: nodes for rna, nodes in rna_names.items()
            if not (output_dir / rna / "residues.pt").exists()
        }
        if before != len(rna_names):
            print(f"[ribosphere] {before - len(rna_names)} RNA(s) already encoded -- encoding {len(rna_names)} of {before}.")

    if args.debug:
        rna_names = dict(list(rna_names.items())[:20])

    if not rna_names:
        print(f"[ribosphere] All embeddings already exist in {output_dir} -- skipping encoding.")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = RiboSphere.from_pretrained(args.hf_repo, variant=args.variant).to(device).eval()
        print(f"Loaded RiboSphere variant '{args.variant}' from {args.hf_repo} ({model.num_parameters()} params)")

        output_dir.mkdir(parents=True, exist_ok=True)
        by_rna = _build_variant_token_dict(rna_names, dataset, model, device, args.max_chunk_residues, output_dir=output_dir)
        print(f"[ribosphere] Embeddings written to {output_dir} ({len(by_rna)} RNA(s)).")

    if args.num_shards > 1:
        print("[ribosphere] Sharded run -- skipping consolidation (rerun with --num_shards 1 once every shard is done).")
        return
    consolidate_one(output_dir, force=args.recompute, num_workers=args.num_workers)
    print(f"\nUse with: --residue_encoder {encoder_name} --use_residue_tokens --residue_tokens_dim 512")


if __name__ == "__main__":
    main()
