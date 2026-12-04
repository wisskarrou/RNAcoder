"""Build the nucleotide_pairs dataset used to train the nucleotide-pair autoencoder.

Unlike base_pairs (FR3D-annotated Leontis-Westhof edges only), nucleotide_pairs enumerates
every pair of residues that (a) are not sequence-consecutive and (b) have a C1'-C1' distance
below NUCLEOTIDE_PAIR_THRESHOLD -- a superset of base pairs that also captures stacking,
base-sugar and base-phosphate interactions, without depending on FR3D annotation quality (see
ResiduePairDataset's pair_type/nucleotide_pair_threshold docstring for the geometric rationale).

Restricted to RNAcoder.constants.autoencoder_split_ids, i.e. the same PDB structures already
covered by the train/val/test splits of the pretrained residue, base-pair and dinucleotide
(backbone) equiformerv3 autoencoders (see that constant's docstring) -- this keeps the nucleotide-pair
encoder directly comparable to those, and keeps the (much larger, see module note below)
candidate-pair count from ballooning over the full PDB corpus.

Uses the default nt_types (the 23 RNATOM37-catalogued types: 4 canonical + 19 modified sub-
types), matching exactly what the residues/base_pairs/backbone autoencoders were themselves
trained on -- NOT nt_types="all". Per ResiduePairDataset's own docstring, nt_types="all"
residues (novel/uncatalogued modifications beyond those 19) get all-empty atom37
coords/mask/atom_types placeholders (no valid reconstruction target) and are "usable only for
inference with a graph-based equivariant encoder" -- i.e. for the GNN-tasks companion dataset
(save_gnn_dataset_nucleotide_pairs.py, embedding-only, no training loss), not for training the
autoencoder itself.

Since a single-process pass over ~3100 RNAs (several of them large ribosomal assemblies) is
the actual bottleneck, this script shards `autoencoder_split_ids` across a multiprocessing
pool, has each worker build its shard into its own scratch directory (no shared files, so no
inter-process races), then merges the per-shard bidict.json/sampling_index.json/
missing_residues.json (with id offsetting, same scheme ResiduePairDataset itself uses to
resume a `complete_dataset=True` run) and moves every per-RNA subfolder into the final
output directory. On a cluster, match --n_jobs to the number of reserved CPU cores.

Usage:
    python src/RNAcoder/save_dataset_nucleotide_pairs.py --n_jobs 24
"""

import argparse
import json
import multiprocessing as mp
import os
import shutil
from pathlib import Path

from RNAcoder.dataset import ResiduePairDataset
from RNAcoder.constants import autoencoder_split_ids

current_dir = os.path.dirname(os.path.abspath(__file__))

# NOT all_atom_graphs_all_rnaglib -- that folder only holds graphs for rnaglib's own task
# datasets. The residues/backbone/base_pairs autoencoders (and autoencoder_split_ids, which is
# reverse-engineered from their splits.txt) are trained from the whole-PDB corpus in
# all_jsons instead; all_atom_graphs_all_rnaglib covers only 2571/3098 of
# autoencoder_split_ids, so building from it here silently dropped 527 RNAs (logged as
# "graphs were missing", not an error) instead of covering the full experimental split.
RAW_GRAPHS_PATH = os.path.join(current_dir, "..", "..", "data", "all_jsons", "default", "graphs")
OUTPUT_DIR = os.path.join(current_dir, "..", "..", "data", "nucleotide_pairs_dataset_5A_autoencoder_splits")

# C1'-C1' distance (Angstrom) below which a non-consecutive residue pair is a candidate.
# Generous enough to include every Leontis-Westhof base-pair family (canonical WC C1'-C1' is
# ~10.4 A; non-canonical families run up to ~12 A) with margin for geometric distortion in
# predicted structures, per ResiduePairDataset's nucleotide_pair_threshold docstring.
NUCLEOTIDE_PAIR_THRESHOLD = 12.0

# C1'-C1' distance (Angstrom) below which a candidate pair is dropped as a data artifact
# (duplicate/near-duplicate residue position -- crystallographic/NCS symmetry copy) rather
# than a real interaction. See ResiduePairDataset's nucleotide_pair_min_distance docstring
# for the evidence; left unfiltered, these produce a near-zero atom-atom edge vector that
# crashes equiformerv3's edge_rot_mat degeneracy assertion during training.
NUCLEOTIDE_PAIR_MIN_DISTANCE = 4.0

# Internal atom-graph distance threshold (5A, matching the rest of the "_5A_" dataset family)
# used by build_pt for the PyG graph within each residue/pair -- unrelated to
# NUCLEOTIDE_PAIR_THRESHOLD above, which selects *which* residue pairs enter the dataset.
ATOM_GRAPH_THRESHOLD = 5.0


def _build_shard(args):
    chunk_ids, shard_dir = args
    ResiduePairDataset(
        rna_dataset_path=RAW_GRAPHS_PATH,
        residue_pair_dataset_path=shard_dir,
        rna_id_subset=chunk_ids,
        pair_type="nucleotide_pairs",
        threshold=ATOM_GRAPH_THRESHOLD,
        nucleotide_pair_threshold=NUCLEOTIDE_PAIR_THRESHOLD,
        nucleotide_pair_min_distance=NUCLEOTIDE_PAIR_MIN_DISTANCE,
        # Pinned explicitly: ResiduePairDataset now defaults to "atom_contact", but this
        # script exists to reproduce the original C1'-C1'-below-12A dataset,
        # data/nucleotide_pairs_dataset_5A_autoencoder_splits/. Its atom-contact
        # counterpart (data/nucleotide_pairs_dataset_atomcontact4A_autoencoder_splits/)
        # is built by save_dataset_nucleotide_pairs_atomcontact4A.py.
        nucleotide_pair_criterion="c1_distance",
    )
    return shard_dir


def _merge_shards(shard_dirs, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    merged_bidict = {}
    merged_sampling_index = {}
    merged_missing = []
    metadata = None

    for shard_dir in shard_dirs:
        shard_dir = Path(shard_dir)

        with open(shard_dir / "bidict.json") as f:
            shard_bidict = json.load(f)
        offset = len(merged_bidict)
        merged_bidict.update({name: idx + offset for name, idx in shard_bidict.items()})

        with open(shard_dir / "sampling_index.json") as f:
            merged_sampling_index.update(json.load(f))

        with open(shard_dir / "missing_residues.json") as f:
            merged_missing.extend(json.load(f))

        if metadata is None:
            with open(shard_dir / "metadata.json") as f:
                metadata = json.load(f)

        for entry in shard_dir.iterdir():
            if entry.is_dir():
                shutil.move(str(entry), str(output_dir / entry.name))

    with open(output_dir / "bidict.json", "w") as f:
        json.dump(merged_bidict, f)
    with open(output_dir / "sampling_index.json", "w") as f:
        json.dump(merged_sampling_index, f)
    with open(output_dir / "missing_residues.json", "w") as f:
        json.dump(merged_missing, f)
    with open(output_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    for shard_dir in shard_dirs:
        shutil.rmtree(shard_dir, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n_jobs", type=int, default=8, help="Number of RNAs to process in parallel.")
    args = parser.parse_args()

    n_jobs = max(1, args.n_jobs)
    ids = sorted(autoencoder_split_ids)
    chunks = [ids[i::n_jobs] for i in range(n_jobs)]
    chunks = [chunk for chunk in chunks if chunk]
    shard_dirs = [f"{OUTPUT_DIR}_shard{i}" for i in range(len(chunks))]

    print(f">>> Building nucleotide_pairs dataset: {len(ids)} RNAs across {len(chunks)} shards")
    with mp.Pool(len(chunks)) as pool:
        pool.map(_build_shard, list(zip(chunks, shard_dirs)))

    print(f">>> Merging {len(shard_dirs)} shards into {OUTPUT_DIR}")
    _merge_shards(shard_dirs, OUTPUT_DIR)
    print(">>> Done.")


if __name__ == "__main__":
    main()
