"""Build the data used by the downstream GNN tasks (src/RNAcoder/GNN/run_one_exp.py).

This documents how the GNN-task folders of the RNAcoder data release were built. It reads
rnaglib all-atom graphs of the PDB RNAs (``data/all_atom_graphs_{all,nr}_rnaglib/default/graphs``,
built with ``rnaglib.prepare_data.main.build_graph_from_cif(..., atom_coords_to_store=["all_atom"])``)
and writes, under ``data/``:

1. ``GNN/<task>/``: the rnaglib task (splits, labels, ``task.csv``) for ``rna_site``
   and ``rna_prot``. The pocket-level ligand task ``GNN/rna_ligand/`` is distributed
   as is in the data release;
2. ``<pair_type>_dataset_5A_GNN_tasks[_all_modifications]/`` for pair_type in
   ``residues``, ``base_pairs`` and ``backbone``: the RNAcoder datasets of every RNA used by
   these tasks, from which run_one_exp.py computes the RNAcoder tokens on first use. The
   ``_all_modifications`` variant also includes residues without an RNATOM37 entry (needed by
   ``run_one_exp.py --all_modifications``).

Usage (from the repository root):
    python src/RNAcoder/save_gnn_dataset.py
"""

import csv
import os
from pathlib import Path

from rnaglib.tasks import get_task

from RNAcoder.dataset import ResiduePairDataset

script_dir = Path(__file__).resolve().parent
repo_root = script_dir.parents[1]

TASKS = ("rna_site", "rna_prot")
# Graph collection each task is built from: all PDB RNAs, or the non-redundant set.
REDUNDANCY = {
    "rna_site": "all",
    "rna_prot": "nr",
}
# Task folders under data/GNN/ whose RNAs the RNAcoder GNN-tasks datasets must cover.
TASK_DIRS = ("rna_site", "rna_prot", "rna_ligand")
PAIR_TYPES = ("residues", "base_pairs", "backbone")
THRESHOLD = 5.0  # Angstrom; must match the cutoff of the encoders (5 A for the reference ones)


def create_rnaglib_dataset(task):
    """Build the rnaglib task folder data/GNN/<task>/."""
    task_root = os.path.join(repo_root, f"data/GNN/{task}")
    redundancy = REDUNDANCY[task]
    task_args = {
        "recompute": True,
        "debug": False,
        "graph_path": os.path.join(repo_root, f"data/all_atom_graphs_{redundancy}_rnaglib/default/graphs"),
        "root": task_root,
        "in_memory": False,
        "redundancy_removal": True,
        "precomputed": False,
    }
    if task == "rna_prot":
        task_args["exclude_chaperone_contacts"] = True
    get_task(task_id=task, **task_args)


def extract_rna_ids():
    """Extract the set of PDB ids covered by the GNN tasks' train/val/test splits.

    Reads data/GNN/<task folder>/task.csv for every folder in TASK_DIRS. Each row's "residue"
    column has the form "<rna_name>.<chain>.<index>". The rna_name itself can be
    "<pdb_id>_<sub_component_index>" when the rnaglib graph represents a
    sub-component (e.g. a biological assembly) of a PDB entry rather than the
    entry as a whole, so the PDB id is obtained by stripping that suffix.
    """
    pdb_ids = set()
    for task_dir in TASK_DIRS:
        task_csv = os.path.join(repo_root, f"data/GNN/{task_dir}/task.csv")
        with open(task_csv, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rna_name = row["residue"].split(".")[0]
                pdb_id = rna_name.split("_")[0]
                pdb_ids.add(pdb_id)
    return sorted(pdb_ids)


def create_rnacoder_dataset(task_rna_ids, all_modifications=False):
    """Build the per-aspect GNN-tasks ResiduePairDataset folders.

    If *all_modifications* is True, each dataset is built with nt_types="all" (also
    including residues whose nt_full has no RNATOM37 entry -- see ResiduePairDataset's
    nt_types docstring) and its folder name gets an "_all_modifications" suffix, so it
    doesn't collide with the default (nt_types=RNATOM37-only) dataset.
    complete_dataset=True resumes an interrupted build instead of starting over.
    """
    graphs_path = os.path.join(repo_root, "data/all_atom_graphs_all_rnaglib/default/graphs")
    suffix = "_all_modifications" if all_modifications else ""
    extra_kwargs = {"nt_types": "all"} if all_modifications else {}
    for pair_type in PAIR_TYPES:
        ResiduePairDataset(
            rna_dataset_path=graphs_path,
            residue_pair_dataset_path=os.path.join(
                repo_root, f"data/{pair_type}_dataset_{int(THRESHOLD)}A_GNN_tasks{suffix}"
            ),
            threshold=THRESHOLD,
            pair_type=pair_type,
            rna_id_subset=task_rna_ids,
            complete_dataset=True,
            **extra_kwargs,
        )


if __name__ == "__main__":
    # The tasks are built first: extract_rna_ids() reads their task.csv files.
    for task in TASKS:
        create_rnaglib_dataset(task)

    task_rna_ids = extract_rna_ids()
    create_rnacoder_dataset(task_rna_ids, all_modifications=False)
    create_rnacoder_dataset(task_rna_ids, all_modifications=True)
