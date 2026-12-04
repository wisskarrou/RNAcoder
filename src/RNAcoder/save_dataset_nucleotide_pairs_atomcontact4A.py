"""Build the nucleotide_pairs_dataset_atomcontact4A_autoencoder_splits dataset --
same experimental-only RNA set as save_dataset_nucleotide_pairs.py
(nucleotide_pairs_dataset_5A_autoencoder_splits), but with a different pairing
criterion, kept as a distinct dataset alongside the original rather than replacing it.

Original criterion (save_dataset_nucleotide_pairs.py): C1'-C1' distance below 12.0 A.
This criterion: at least one heavy atom in residue i is within 4.0 A of some heavy atom
in residue j (direct all-atom contact, independent of any single representative atom --
see ResiduePairDataset's nucleotide_pair_criterion="atom_contact" docstring). A coarse
C1'-C1' KD-tree (radius NUCLEOTIDE_PAIR_COARSE_RADIUS) still bounds the candidate set
before the precise all-atom check, purely for tractability on large RNAs -- it does not
change which pairs are selected as long as it generously bounds the true worst case
(see that parameter's docstring).

Unlike the original dataset (whose sampling_index.json had to be patched ex-post by
build_nucleotide_pair_sample_classes.py once the LW=="" majority class turned out to
badly need it -- see that script's module docstring for the two timed-out attempts this
took), this script computes sample_class natively: right after the raw pairs are built,
it calls build_nucleotide_pair_sample_classes.compute_and_write_sample_classes(...)
in-place on the freshly-written sampling_index.json, so the dataset is complete
(sample_class included) as soon as this script finishes.

Restricted to RNAcoder.constants.autoencoder_split_ids -- see save_dataset_nucleotide_pairs.py's
module docstring for why (keeps this comparable to the residues/base_pairs/backbone/
original-nucleotide_pairs autoencoders' train/val/test splits).

Restricting the RNAs equalises the *structures* against the base-pair dataset but not the
*samples*: every non-consecutive residue pair in all-atom contact is a sample here, so this
dataset came out at 4 457 749 pairs against base_pairs_dataset_nr_5A's 2 013 248, i.e. any
"nucleotide pairs vs base pairs" comparison on the raw datasets would also be comparing 2.2x
more training samples per epoch -- and paying for them in wall-clock time. A final stage
therefore writes a training selection sized to the reference's exact per-split counts (train
1 323 282, val 211 978, test 477 988), class-stratified so the class balance the
StratifiedQuotaSampler relies on is preserved rather than damaged. The dataset itself is left
untouched: the selection lands in <dataset>/pair_subset.txt and train.py honours it through
--pair_subset_file. See subsample_nucleotide_pairs.py's module docstring for the strategies,
for why the match is per split rather than on the total, and for why this has to run after
(not before) the sample_class stage. Disable with --skip_subsample, or point it at a different
reference with --subsample_match_dataset / --subsample_target_size.

Usage:
    python src/RNAcoder/save_dataset_nucleotide_pairs_atomcontact4A.py --n_jobs 24 --sample_class_workers 20
"""

import argparse
import json
import multiprocessing as mp
import os
import shutil
import sys
from pathlib import Path

from RNAcoder.dataset import ResiduePairDataset
from RNAcoder.constants import autoencoder_split_ids

current_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = Path(current_dir) / ".." / ".."
sys.path.insert(0, str(repo_root))  # for build_nucleotide_pair_sample_classes (repo-root script)
from build_nucleotide_pair_sample_classes import compute_and_write_sample_classes  # noqa: E402

from RNAcoder.subsample_nucleotide_pairs import (  # noqa: E402
    add_subsample_args,
    resolve_reference_path,
    resolve_target,
    write_pair_selection,
)

# Base-pair dataset this build is size-matched against by default: same RNAs
# (autoencoder_split_ids), 2 013 248 pairs.
DEFAULT_MATCH_DATASET = "data/base_pairs_dataset_nr_5A"

# Same raw-graph source as save_dataset_nucleotide_pairs.py -- see that script's module
# docstring for why NOT all_atom_graphs_all_rnaglib (only covers 2571/3098 RNAs here).
RAW_GRAPHS_PATH = os.path.join(current_dir, "..", "..", "data", "all_jsons", "default", "graphs")
OUTPUT_DIR = os.path.join(current_dir, "..", "..", "data", "nucleotide_pairs_dataset_atomcontact4A_autoencoder_splits")

ATOM_GRAPH_THRESHOLD = 5.0  # internal atom-graph edge threshold for build_pt, unrelated to the pairing criterion
NUCLEOTIDE_PAIR_MIN_DISTANCE = 4.0  # C1'-C1' de-duplication guard, see ResiduePairDataset's docstring
NUCLEOTIDE_PAIR_CONTACT_DISTANCE = 4.0  # the actual selection criterion: min all-atom distance
NUCLEOTIDE_PAIR_COARSE_RADIUS = 20.0  # KD-tree pre-filter bound, see ResiduePairDataset's docstring


def _build_shard(args):
    chunk_ids, shard_dir = args
    ResiduePairDataset(
        rna_dataset_path=RAW_GRAPHS_PATH,
        residue_pair_dataset_path=shard_dir,
        rna_id_subset=chunk_ids,
        pair_type="nucleotide_pairs",
        threshold=ATOM_GRAPH_THRESHOLD,
        nucleotide_pair_criterion="atom_contact",
        nucleotide_pair_min_distance=NUCLEOTIDE_PAIR_MIN_DISTANCE,
        nucleotide_pair_contact_distance=NUCLEOTIDE_PAIR_CONTACT_DISTANCE,
        nucleotide_pair_coarse_radius=NUCLEOTIDE_PAIR_COARSE_RADIUS,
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
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n_jobs", type=int, default=8, help="Number of RNAs to process in parallel (raw pair build).")
    parser.add_argument("--sample_class_n_clusters", type=int, default=24)
    parser.add_argument("--sample_class_fit_sample_size", type=int, default=500_000)
    parser.add_argument("--sample_class_workers", type=int, default=8,
                         help="Workers for the native sample_class computation stage (FR3D + clustering).")
    parser.add_argument("--skip_sample_class", action="store_true",
                         help="Skip native sample_class computation (e.g. to only rebuild raw pairs).")
    add_subsample_args(parser, default_match_dataset=DEFAULT_MATCH_DATASET)
    args = parser.parse_args()

    n_jobs = max(1, args.n_jobs)
    ids = sorted(autoencoder_split_ids)
    chunks = [ids[i::n_jobs] for i in range(n_jobs)]
    chunks = [chunk for chunk in chunks if chunk]
    shard_dirs = [f"{OUTPUT_DIR}_shard{i}" for i in range(len(chunks))]

    print(f">>> Building nucleotide_pairs (atom_contact criterion) dataset: "
          f"{len(ids)} RNAs across {len(chunks)} shards")
    with mp.Pool(len(chunks)) as pool:
        pool.map(_build_shard, list(zip(chunks, shard_dirs)))

    print(f">>> Merging {len(shard_dirs)} shards into {OUTPUT_DIR}")
    _merge_shards(shard_dirs, OUTPUT_DIR)

    if not args.skip_sample_class:
        print(">>> Natively computing sample_class (FR3D gap-category reclassification + "
              "geometric clustering of the residual) -- no ex-post revision needed...")
        compute_and_write_sample_classes(
            dataset_path=OUTPUT_DIR,
            n_clusters=args.sample_class_n_clusters,
            fit_sample_size=args.sample_class_fit_sample_size,
            num_workers=args.sample_class_workers,
            in_place=True,
        )

    reference_path = resolve_reference_path(args, repo_root)
    target = resolve_target(args, repo_root)
    # Split matching needs a reference dataset to read per-split counts from, so an explicit
    # --subsample_target_size (which names no reference) falls back to matching the total.
    match_splits = args.subsample_match_splits and reference_path is not None \
        and args.subsample_target_size is None
    if target is not None:
        if args.skip_sample_class:
            print(">>> WARNING: --skip_sample_class was passed, so the subsampling below can "
                  "only stratify on the raw rnaglib LW label (\"\" for the ~90% majority), "
                  "not on sample_class.")
        print(f">>> Writing a {target}-pair training selection "
              f"(strategy '{args.subsample_strategy}', "
              f"{'split-matched' if match_splits else 'total only'}) to size-match "
              f"{args.subsample_target_size or args.subsample_match_dataset}...")
        write_pair_selection(
            dataset_path=OUTPUT_DIR,
            target=target,
            strategy=args.subsample_strategy,
            min_per_class=args.subsample_min_per_class,
            keep_modified=args.subsample_keep_modified,
            seed=args.subsample_seed,
            reference_path=reference_path,
            match_splits=match_splits,
            val_split=args.subsample_val_split,
            test_split=args.subsample_test_split,
            output_name=args.subsample_output_name,
        )
    print(">>> Done.")


if __name__ == "__main__":
    main()
