"""Build the nucleotide_pairs GNN-tasks dataset used by run_one_exp.py's
--base_pair_edge_source distance (see RNAcoder.GNN.run_one_exp and
RNAcoder.GNN.rnacoder_graph.RNAcoderGraphRepresentation): every non-consecutive residue pair
within NUCLEOTIDE_PAIR_THRESHOLD (C1'-C1') for every RNA covered by the rnaglib downstream
tasks (rna_site, rna_prot, rna_ligand). This is the "GNN tasks" counterpart of
data/nucleotide_pairs_dataset_5A_autoencoder_splits/ (built by
save_dataset_nucleotide_pairs.py for pretraining the autoencoder) -- same pair_type and
threshold, but restricted to the tasks' own RNAs instead of the autoencoder splits, mirroring
exactly how save_gnn_dataset.py builds the base_pairs/backbone/residues GNN-tasks datasets.

Run save_gnn_dataset.py's create_rnaglib_dataset() first (creates data/GNN/<task>/task.csv
for rna_site and rna_prot; rna_ligand comes with the data release), since extract_rna_ids()
reads the task.csv of every folder in TASK_DIRS below.

Usage:
    python src/RNAcoder/save_gnn_dataset_nucleotide_pairs.py --n_jobs 24

--n_jobs > 1 splits the RNAs round-robin into that many shards, builds each shard in its own
process (into <out_dir>_shard<i>/), then merges them into out_dir -- same scheme as
save_dataset_nucleotide_pairs_atomcontact4A.py.
"""

import argparse
import csv
import json
import multiprocessing as mp
import shutil
from pathlib import Path

from RNAcoder.dataset import ResiduePairDataset

script_dir = Path(__file__).resolve().parent

TASK_DIRS = ("rna_site", "rna_prot", "rna_ligand")

# Must match the nucleotide-pair autoencoder's own pretraining threshold (see
# save_dataset_nucleotide_pairs.py) and run_one_exp.py's --nucleotide_pair_threshold default.
NUCLEOTIDE_PAIR_THRESHOLD = 12.0
# Excludes duplicate/near-duplicate residue positions (crystallographic/NCS symmetry copies) --
# see ResiduePairDataset's nucleotide_pair_min_distance docstring. Must match
# save_dataset_nucleotide_pairs.py / run_one_exp.py's --nucleotide_pair_min_distance default.
NUCLEOTIDE_PAIR_MIN_DISTANCE = 4.0
# Pair-selection criterion. atom_contact (any heavy atom of residue i within
# NUCLEOTIDE_PAIR_CONTACT_DISTANCE of any heavy atom of residue j) matches what the
# nucleotide-pair encoders are trained on (data/nucleotide_pairs_dataset_atomcontact4A_*,
# built by save_dataset_nucleotide_pairs_atomcontact4A.py). Must match run_one_exp.py's
# --nucleotide_pair_criterion, or the pairs embedded here aren't the pairs the GNN looks up.
NUCLEOTIDE_PAIR_CRITERION = "atom_contact"
NUCLEOTIDE_PAIR_CONTACT_DISTANCE = 4.0
NUCLEOTIDE_PAIR_COARSE_RADIUS = 20.0
ATOM_GRAPH_THRESHOLD = 5.0


def extract_rna_ids() -> list[str]:
    """Same convention as save_gnn_dataset.py's extract_rna_ids()."""
    pdb_ids = set()
    for task_dir in TASK_DIRS:
        task_csv = script_dir.parents[1] / "data" / "GNN" / task_dir / "task.csv"
        if not task_csv.exists():
            print(
                f"[save_gnn_dataset_nucleotide_pairs] Skipping {task_dir}: {task_csv} not found "
                "(run save_gnn_dataset.py's create_rnaglib_dataset() for it first)"
            )
            continue
        with open(task_csv, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rna_name = row["residue"].split(".")[0]
                pdb_id = rna_name.split("_")[0]
                pdb_ids.add(pdb_id)
    return sorted(pdb_ids)


GRAPHS_PATH = script_dir.parents[1] / "data" / "all_atom_graphs_all_rnaglib" / "default" / "graphs"
OUT_DIR = (
    script_dir.parents[1] / "data"
    / f"nucleotide_pairs_dataset_{int(ATOM_GRAPH_THRESHOLD)}A_GNN_tasks_all_modifications"
)


def _build(rna_ids, out_dir):
    return ResiduePairDataset(
        rna_dataset_path=str(GRAPHS_PATH),
        residue_pair_dataset_path=str(out_dir),
        threshold=ATOM_GRAPH_THRESHOLD,
        pair_type="nucleotide_pairs",
        nucleotide_pair_threshold=NUCLEOTIDE_PAIR_THRESHOLD,
        nucleotide_pair_min_distance=NUCLEOTIDE_PAIR_MIN_DISTANCE,
        nucleotide_pair_criterion=NUCLEOTIDE_PAIR_CRITERION,
        nucleotide_pair_contact_distance=NUCLEOTIDE_PAIR_CONTACT_DISTANCE,
        nucleotide_pair_coarse_radius=NUCLEOTIDE_PAIR_COARSE_RADIUS,
        rna_id_subset=rna_ids,
        complete_dataset=False,
        nt_types="all",
    )


def _build_shard(args):
    chunk_ids, shard_dir = args
    _build(chunk_ids, shard_dir)
    return shard_dir


def _merge_shards(shard_dirs, output_dir):
    """Same as save_dataset_nucleotide_pairs_atomcontact4A.py's _merge_shards (copied rather than
    imported, since importing that module pulls in its sample-class/subsampling dependencies)."""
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
    parser.add_argument("--n_jobs", type=int, default=1, help="Number of shards built in parallel (1 = single process).")
    args = parser.parse_args()

    task_rna_ids = extract_rna_ids()
    if not task_rna_ids:
        raise RuntimeError("No task RNAs found -- see extract_rna_ids()'s printed skip reasons above.")

    out_dir = OUT_DIR
    # complete_dataset=False (unlike save_gnn_dataset.py's base_pairs/backbone/residues GNN-tasks
    # datasets, which extend a pre-existing folder in place): this is a from-scratch build, and
    # complete_dataset=True would try to read a bidict.json/missing_residues.json that don't exist
    # yet. Re-run this script (unchanged) to pick up new task RNAs later -- ResiduePairDataset
    # rebuilds the whole dataset directory when residue_pair_dataset_path already exists and
    # complete_dataset=False, so delete out_dir first if task_rna_ids has grown.
    n_jobs = max(1, args.n_jobs)
    if n_jobs == 1:
        ds = _build(task_rna_ids, out_dir)
        print(f"Built {len(ds.all_residue_pairs)} nucleotide pairs across {len(task_rna_ids)} RNAs at {out_dir}")
        return

    # An existing out_dir or shard dir would be loaded instead of rebuilt (ResiduePairDataset only
    # builds when its path doesn't exist), and _merge_shards would move shard subfolders into
    # same-named leftovers -- so refuse rather than silently mixing in stale/partial output.
    chunks = [chunk for chunk in (task_rna_ids[i::n_jobs] for i in range(n_jobs)) if chunk]
    shard_dirs = [Path(f"{out_dir}_shard{i}") for i in range(len(chunks))]
    stale = [p for p in [out_dir, *shard_dirs] if p.exists()]
    if stale:
        raise RuntimeError(f"Remove these (partial/stale) directories first: {[str(p) for p in stale]}")

    print(f">>> Building {len(task_rna_ids)} RNAs across {len(chunks)} shards")
    with mp.Pool(len(chunks)) as pool:
        pool.map(_build_shard, list(zip(chunks, shard_dirs)))
    print(f">>> Merging {len(shard_dirs)} shards into {out_dir}")
    _merge_shards(shard_dirs, out_dir)
    with open(out_dir / "bidict.json") as f:
        n_pairs = len(json.load(f))
    print(f"Built {n_pairs} nucleotide pairs across {len(task_rna_ids)} RNAs at {out_dir}")


if __name__ == "__main__":
    main()
