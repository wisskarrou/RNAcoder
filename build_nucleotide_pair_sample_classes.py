"""Compute and write the "sample_class" field into a nucleotide_pairs dataset's
sampling_index.json, for consumption by sampler.py's StratifiedQuotaSampler
(see the "sample_class" fallback added there).

This is the production version of the feasibility check in
analyze_nucleotide_pair_clustering.py (imports its descriptor/FR3D-gap-category
logic directly, unchanged), scaled to the WHOLE dataset instead of a small
representative subset. For every entry whose original rnaglib "LW" field is ""
(no basepair/stacking edge in the graph -- the ~90% majority class), this
assigns:
  1. A real interaction-type label (e.g. "BPh", "BR") if our own FR3D run --
     requesting categories rnaglib's graph construction never asks for
     ("backbone", "sugar_ribose", "sO") -- finds one, for every PDB structure
     with a cached raw CIF at ~/.rnaglib/structures/.
  2. Otherwise, a "geom_cluster_<k>" label from unsupervised MiniBatchKMeans
     clustering (fit once on a random subsample) of the 18-dim base-centric +
     backbone-atom descriptor.

Entries with a non-empty "LW" already, or for which a descriptor cannot be
computed (missing .pt, incomplete ring/backbone atoms -- a small residual, see
analyze_nucleotide_pair_clustering.py's skip counts), are left untouched (no
"sample_class" key written) -- sampler.py falls back to "LW" for those.

Writes a NEW sampling_index.json by default (never touches the original
in-place unless --in_place is passed, which then writes a timestamped .bak
first), since this mutates a multi-GB dataset artifact that training runs may
already be using.

Resumable: PDB structures vary hugely in size (a handful of large multi-chain
assemblies can have tens of thousands of residual pairs vs. a few hundred for
a typical small structure), so oversized PDBs are split into
--max_pairs_per_task-sized sub-tasks (never one task per PDB) and every
multiprocessing.Pool call uses chunksize=1. The cluster-assignment step (by
far the most expensive -- computing an 18-dim descriptor for every
genuinely-unannotated pair) checkpoints its progress every
--checkpoint_interval_seconds to <dataset_path>/sample_class_checkpoint.json
(+ a sibling .model.pkl with the fitted scaler/kmeans, so a resumed run reuses
the exact same clustering rather than re-fitting a different one); rerunning
this script after an interruption picks up from there instead of starting over.

Two full-scale attempts (jobs 5183854, 5184200) both hit the 12h sbatch time
limit with the assign step making literally zero progress (no completed
tasks, no checkpoint ever written), despite the FR3D and fit steps -- which
also fork a worker pool after the ~1.5GB sampling_index.json is already
loaded -- completing quickly both times. The one thing that differed in the
assign step: every one of its (many more, smaller) tasks carried a copy of
the fitted (scaler, kmeans) to be re-pickled and piped to a worker. Suspecting
either that repeated per-task pickling, or fork-inherited heap bloat from the
already-loaded sampling_index (copy-on-write pages get dirtied just by
refcounting/GC touching objects, even without writes) compounding over many
more dispatches, every Pool here now: (a) uses the "spawn" start method, so
workers are fresh interpreters that never inherit the parent's heap at all,
and (b) receives constants (dataset_path, thr_str, and for the assign step,
the fitted model) once via a Pool initializer instead of embedded in every
task tuple. Workers also print a start/done heartbeat per task so a future
stall shows exactly where, instead of total silence.

Usage (full dataset, ~11.27M entries -- run via sbatch, not interactively):
    python build_nucleotide_pair_sample_classes.py \\
        --dataset_path data/nucleotide_pairs_dataset_5A_autoencoder_splits \\
        --n_clusters 24 --fit_sample_size 500000 --num_workers 20
"""
from __future__ import annotations

import argparse
import datetime
import json
import multiprocessing as mp
import pickle
import random
import re
import shutil
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from analyze_nucleotide_pair_clustering import (
    STRUCTURES_DIR, GAP_CATEGORIES,
    compute_descriptor, run_fr3d_gap_categories, load_pdb_ids_in_dataset,
)
from RNAcoder.utils.atom37_tensors import graph_tensors_to_atom37_arrays

# spawn, not fork: the main process already has the full sampling_index.json (1.5GB+)
# loaded by the time these pools are created; fork would have every worker inherit that
# heap via copy-on-write, and Python's refcounting/cyclic GC touches object headers even
# on read-only access, which can dirty (and thus copy) far more of it than the workers
# actually need. spawn starts each worker as a fresh interpreter that only receives what
# the initializer/task explicitly passes it.
_MP_CTX = mp.get_context("spawn")

# Set once per worker process via Pool(initializer=...) instead of being re-pickled into
# every task tuple.
_worker_state: dict = {}


def compute_pair_descriptor_from_pt(pt_path: Path):
    if not pt_path.exists():
        return None
    bundle = torch.load(pt_path, weights_only=True)
    coords, atom_mask, atom_types, _ = graph_tensors_to_atom37_arrays(
        bundle["pos_flat"], bundle["x_flat"], bundle["residue_membership"],
        bundle["residue_types"], compute_broad_atom_types=False,
    )
    return compute_descriptor(coords, atom_mask, atom_types, bundle["residue_types"])


def _chunk_by_pdb(by_pdb: dict[str, list[str]], max_per_task: int) -> list[tuple[str, list[str]]]:
    """Splits any PDB with more than max_per_task keys into several (pdbid, sub_keys)
    tasks, so one oversized structure can't monopolize a single worker while chunkmates
    (or, without chunksize=1, other tasks in the same dispatch batch) wait on it."""
    tasks = []
    for pdbid, keys in by_pdb.items():
        for i in range(0, len(keys), max_per_task):
            tasks.append((pdbid, keys[i:i + max_per_task]))
    return tasks


def _fit_init(dataset_path: Path, thr_str: str) -> None:
    _worker_state["dataset_path"] = dataset_path
    _worker_state["thr_str"] = thr_str


def _fit_worker(args):
    pdbid, keys = args
    dataset_path, thr_str = _worker_state["dataset_path"], _worker_state["thr_str"]
    print(f"[fit-worker] start pdbid={pdbid} n={len(keys)}", flush=True)
    out = []
    for key in keys:
        pt_path = dataset_path / pdbid / f"{key}_threshold_{thr_str}.pt"
        try:
            d = compute_pair_descriptor_from_pt(pt_path)
        except Exception:
            print(f"[fit-worker] FAILED on {key}:\n{traceback.format_exc()}", flush=True)
            continue
        if d is not None:
            out.append((key, d))
    print(f"[fit-worker] done pdbid={pdbid} n={len(keys)} got={len(out)}", flush=True)
    return out


def _assign_init(dataset_path: Path, thr_str: str, model_path: Path) -> None:
    _worker_state["dataset_path"] = dataset_path
    _worker_state["thr_str"] = thr_str
    with open(model_path, "rb") as f:
        _worker_state["scaler"], _worker_state["kmeans"] = pickle.load(f)


def _assign_worker(args):
    """Runs in a worker process: compute descriptors for one sub-task's residual
    truly-unannotated keys and predict their cluster with the fitted model."""
    pdbid, keys = args
    dataset_path, thr_str = _worker_state["dataset_path"], _worker_state["thr_str"]
    scaler, kmeans = _worker_state["scaler"], _worker_state["kmeans"]
    print(f"[assign-worker] start pdbid={pdbid} n={len(keys)}", flush=True)
    results = {}
    n_skipped = 0
    descriptors, valid_keys = [], []
    for key in keys:
        pt_path = dataset_path / pdbid / f"{key}_threshold_{thr_str}.pt"
        try:
            d = compute_pair_descriptor_from_pt(pt_path)
        except Exception:
            print(f"[assign-worker] FAILED on {key}:\n{traceback.format_exc()}", flush=True)
            d = None
        if d is None:
            n_skipped += 1
            continue
        descriptors.append(d)
        valid_keys.append(key)
    if descriptors:
        X = scaler.transform(np.stack(descriptors))
        cluster_ids = kmeans.predict(X)
        for key, c in zip(valid_keys, cluster_ids):
            results[key] = f"geom_cluster_{int(c)}"
    print(f"[assign-worker] done pdbid={pdbid} n={len(keys)} assigned={len(results)} "
          f"skipped={n_skipped}", flush=True)
    return results, n_skipped


# sample_class values only this script's FR3D pass can produce. Used to tell which structures
# it actually covered: rnaglib's own LW labels and the geom_cluster_<k> fallbacks never match.
_FR3D_EXTRA_LABEL = re.compile(r"^(BR|BPh|n?s[35]O[P235]?[0-9\']*)$")


def patch_missing_fr3d_labels(
    dataset_path: str | Path,
    num_workers: int = 8,
    in_place: bool = False,
    only_missing: bool = True,
    dry_run: bool = False,
) -> dict:
    """Add FR3D gap labels for structures the original pass could not read, changing nothing else.

    The original pass read ~/.rnaglib/structures, a partial mirror, so structures with no CIF
    there got no BR/BPh/sO label and their pairs fell through to a geom_cluster_<k> one. With
    the full mirror now readable (see analyze_nucleotide_pair_clustering._default_structures_dir),
    those labels can be recovered without touching anything else:

      * entries with an LW family                      -- untouched
      * entries already carrying an FR3D label         -- untouched
      * entries with a geom_cluster_<k> label that FR3D can now label -- upgraded
      * every other geom_cluster_<k> label             -- kept exactly as assigned

    So the clustering is not re-fit and not re-assigned: a geom_cluster_<k> means after this
    exactly what it meant before, and only its membership shrinks. That is the difference
    between this and a full recompute, which would re-fit the clusters on a different residual
    and renumber every one of them. It also skips the assign step, which is ~85% of the cost.

    :param dataset_path: Dataset whose sampling_index.json to patch.
    :param num_workers: Workers for the FR3D pass.
    :param in_place: Overwrite sampling_index.json (after a timestamped .bak) rather than
        writing sampling_index_with_sample_class.json beside it.
    :param only_missing: Run FR3D only on structures that currently carry no FR3D label at all.
        False re-runs every structure with a readable CIF (slower, same result unless FR3D
        itself changed).
    :param dry_run: Report what would change and write nothing.
    :returns: A summary dict.
    """
    t0 = time.time()
    dataset_path = Path(dataset_path)
    print(f"[load] reading {dataset_path / 'sampling_index.json'} ...")
    with open(dataset_path / "sampling_index.json") as f:
        sampling_index = json.load(f)
    print(f"[load] {len(sampling_index)} total entries")

    covered: set[str] = set()
    for key, entry in sampling_index.items():
        if _FR3D_EXTRA_LABEL.match(entry.get("sample_class") or ""):
            covered.add(key.split(".", 1)[0])

    all_pdb_ids = sorted(load_pdb_ids_in_dataset(dataset_path))
    with_cif = [p for p in all_pdb_ids if (STRUCTURES_DIR / f"{p}.cif").exists()]
    todo = [p for p in with_cif if p not in covered] if only_missing else with_cif
    print(f"[fr3d] reading CIFs from {STRUCTURES_DIR}")
    print(f"[fr3d] {len(all_pdb_ids)} structures in dataset | {len(with_cif)} have a CIF | "
          f"{len(covered)} already carry FR3D labels | {len(todo)} to process")
    still_missing = len(all_pdb_ids) - len(with_cif)
    if still_missing:
        print(f"[fr3d] WARNING: {still_missing} structures still have NO CIF and keep their "
              f"geom_cluster labels. Set RNACODER_STRUCTURES_DIR if the full mirror is elsewhere.")
    if not todo:
        print("[fr3d] nothing to do.")
        return {"processed": 0, "upgraded": 0}

    gap_labels, gap_category_counts = run_fr3d_gap_categories(todo, num_workers=num_workers)
    print(f"[fr3d] raw gap-category hits: {dict(gap_category_counts)}")
    print(f"[fr3d] {len(gap_labels)} pair-keys resolved ({time.time() - t0:.0f}s elapsed)")

    upgraded: Counter = Counter()
    from_cluster: Counter = Counter()
    for key, label in gap_labels.items():
        entry = sampling_index.get(key)
        if entry is None or entry["LW"]:
            continue                      # not in this dataset, or already an LW family
        current = entry.get("sample_class") or ""
        if _FR3D_EXTRA_LABEL.match(current):
            continue                      # already had an FR3D label -- leave it
        if not dry_run:
            entry["sample_class"] = label
        upgraded[label] += 1
        from_cluster[current or "(none)"] += 1

    total = sum(upgraded.values())
    print(f"[patch] {total} entries upgraded from a geometric cluster to an FR3D label")
    print(f"[patch] into: {dict(upgraded.most_common(10))}")
    print(f"[patch] out of: {dict(from_cluster.most_common(10))}")
    if dry_run:
        print("[patch] dry run: nothing written.")
        return {"processed": len(todo), "upgraded": total, "dry_run": True}

    out_path = dataset_path / "sampling_index.json"
    if in_place:
        backup = dataset_path / f"sampling_index.json.bak.{datetime.datetime.now():%Y%m%d_%H%M%S}"
        print(f"[write] --in_place: backing up original to {backup}")
        shutil.copy2(out_path, backup)
    else:
        out_path = dataset_path / "sampling_index_with_sample_class.json"
    with open(out_path, "w") as f:
        json.dump(sampling_index, f)
    print(f"[done] wrote {out_path} ({time.time() - t0:.0f}s total)")
    return {"processed": len(todo), "upgraded": total}


def compute_and_write_sample_classes(
    dataset_path: str | Path,
    n_clusters: int = 24,
    fit_sample_size: int = 500_000,
    max_pairs_per_task: int = 2_000,
    checkpoint_interval_seconds: float = 300,
    seed: int = 0,
    num_workers: int = 8,
    in_place: bool = False,
    skip_fr3d: bool = False,
) -> None:
    """Compute the "sample_class" field for every LW=="" entry of a nucleotide_pairs
    dataset's sampling_index.json and write it (see module docstring for the full
    algorithm). Reusable directly -- e.g. called by a dataset-build script right after
    the raw pairs are built, so a brand-new dataset never needs this done ex-post; see
    save_dataset_nucleotide_pairs_atomcontact4A.py.
    """
    t0 = time.time()
    dataset_path = Path(dataset_path)
    with open(dataset_path / "metadata.json") as f:
        threshold = json.load(f)["threshold"]
    thr_str = f"{threshold:.1f}"

    checkpoint_path = dataset_path / "sample_class_checkpoint.json"
    model_path = dataset_path / "sample_class_checkpoint.model.pkl"

    print(f"[load] reading {dataset_path / 'sampling_index.json'} ...")
    with open(dataset_path / "sampling_index.json") as f:
        sampling_index = json.load(f)
    print(f"[load] {len(sampling_index)} total entries")

    all_pdb_ids = sorted(load_pdb_ids_in_dataset(dataset_path))

    # --- Step 1: FR3D gap-category re-annotation (here, not in rnaglib) ---
    # Cheap enough (with num_workers parallelism) to always recompute rather than
    # cache: avoids staleness against the CIF cache / dataset / FR3D version, at
    # a fraction of the assign step's cost.
    gap_labels: dict[str, str] = {}
    if not skip_fr3d:
        cached_pdb_ids = [p for p in all_pdb_ids if (STRUCTURES_DIR / f"{p}.cif").exists()]
        missing = len(all_pdb_ids) - len(cached_pdb_ids)
        print(f"[fr3d] reading CIFs from {STRUCTURES_DIR}")
        if missing:
            # Every structure without a CIF silently loses its BR/BPh/sO labels and falls back
            # to a geometric cluster, so say so loudly rather than letting it pass as normal.
            print(f"[fr3d] WARNING: {missing}/{len(all_pdb_ids)} structures have NO CIF there and "
                  f"will get geom_cluster labels instead of FR3D ones. Set "
                  f"RNACODER_STRUCTURES_DIR if the full mirror lives elsewhere.")
        print(f"[fr3d] {len(cached_pdb_ids)}/{len(all_pdb_ids)} PDB structures have a cached CIF; "
              f"re-running FR3D with category='{GAP_CATEGORIES}' on those (structures without a "
              f"cached CIF are skipped -- their '' pairs go straight to geometric clustering) "
              f"using {num_workers} workers...")
        gap_labels, gap_category_counts = run_fr3d_gap_categories(cached_pdb_ids, num_workers=num_workers)
        print(f"[fr3d] raw gap-category hits: {dict(gap_category_counts)}")
        print(f"[fr3d] {len(gap_labels)} pair-keys (both directions) resolved to a gap label "
              f"({time.time() - t0:.0f}s elapsed)")
    else:
        print("[fr3d] --skip_fr3d: no gap-category re-annotation, all '' entries go to clustering")

    # --- Step 2: partition entries ---
    reclassified: dict[str, str] = {}   # key -> gap label
    residual_by_pdb: dict[str, list[str]] = {}
    n_lw_annotated = 0
    for key, entry in sampling_index.items():
        if entry["LW"]:
            n_lw_annotated += 1
            continue
        gap_label = gap_labels.get(key)
        if gap_label is not None:
            reclassified[key] = gap_label
        else:
            residual_by_pdb.setdefault(key.split(".", 1)[0], []).append(key)
    n_residual = sum(len(v) for v in residual_by_pdb.values())
    print(f"[partition] {n_lw_annotated} already LW-annotated, {len(reclassified)} newly "
          f"reclassified via FR3D gap categories, {n_residual} residual (truly unannotated, "
          f"to be geometrically clustered)")

    # --- Resume support: drop already-checkpointed keys, reuse their fitted model ---
    cluster_assignments: dict[str, str] = {}
    scaler, kmeans = None, None
    if checkpoint_path.exists() and model_path.exists():
        with open(checkpoint_path) as f:
            cluster_assignments = json.load(f)
        with open(model_path, "rb") as f:
            scaler, kmeans = pickle.load(f)
        print(f"[resume] loaded {len(cluster_assignments)} previously-assigned pairs from "
              f"{checkpoint_path} and the cached clustering model from {model_path}")
        for pdbid in list(residual_by_pdb.keys()):
            remaining = [k for k in residual_by_pdb[pdbid] if k not in cluster_assignments]
            if remaining:
                residual_by_pdb[pdbid] = remaining
            else:
                del residual_by_pdb[pdbid]
        n_residual = sum(len(v) for v in residual_by_pdb.values())
        print(f"[resume] {n_residual} pairs still need assignment")

    # --- Step 3: fit clustering on a random subsample of the residual pool (skipped on resume) ---
    if scaler is None:
        rng = random.Random(seed)
        residual_keys_flat = [k for keys in residual_by_pdb.values() for k in keys]
        fit_keys = rng.sample(residual_keys_flat, min(fit_sample_size, len(residual_keys_flat)))
        fit_by_pdb: dict[str, list[str]] = {}
        for k in fit_keys:
            fit_by_pdb.setdefault(k.split(".", 1)[0], []).append(k)

        fit_tasks = _chunk_by_pdb(fit_by_pdb, max_pairs_per_task)
        print(f"[fit] computing descriptors for {len(fit_keys)} fit-sample pairs "
              f"({len(fit_by_pdb)} PDBs, {len(fit_tasks)} tasks) using {num_workers} workers...")
        with _MP_CTX.Pool(num_workers, initializer=_fit_init, initargs=(dataset_path, thr_str)) as pool:
            fit_results = pool.map(_fit_worker, fit_tasks, chunksize=1)
        fit_pairs = [pair for shard in fit_results for pair in shard]
        print(f"[fit] {len(fit_pairs)}/{len(fit_keys)} descriptors computed "
              f"({time.time() - t0:.0f}s elapsed)")

        X_fit = np.stack([d for _, d in fit_pairs])
        from sklearn.preprocessing import StandardScaler
        from sklearn.cluster import MiniBatchKMeans

        scaler = StandardScaler().fit(X_fit)
        kmeans = MiniBatchKMeans(n_clusters=n_clusters, random_state=seed,
                                  n_init=10, batch_size=min(4096, len(X_fit)))
        kmeans.fit(scaler.transform(X_fit))
        print(f"[fit] MiniBatchKMeans fit with {n_clusters} clusters "
              f"({time.time() - t0:.0f}s elapsed)")
        with open(model_path, "wb") as f:
            pickle.dump((scaler, kmeans), f)

    # --- Step 4: assign every remaining residual pair to its nearest cluster ---
    assign_tasks = _chunk_by_pdb(residual_by_pdb, max_pairs_per_task)
    print(f"[assign] computing descriptors + cluster assignment for {n_residual} residual "
          f"pairs across {len(assign_tasks)} tasks using {num_workers} workers "
          f"(checkpointing every {checkpoint_interval_seconds:.0f}s to {checkpoint_path})...")

    def _save_checkpoint():
        tmp_path = checkpoint_path.with_suffix(".json.tmp")
        with open(tmp_path, "w") as f:
            json.dump(cluster_assignments, f)
        tmp_path.replace(checkpoint_path)

    n_skipped_total = 0
    last_checkpoint_time = time.time()
    with _MP_CTX.Pool(num_workers, initializer=_assign_init,
                       initargs=(dataset_path, thr_str, model_path)) as pool:
        for i, (results, n_skipped) in enumerate(pool.imap_unordered(_assign_worker, assign_tasks, chunksize=1)):
            cluster_assignments.update(results)
            n_skipped_total += n_skipped
            if (i + 1) % 500 == 0:
                print(f"[assign] {i + 1}/{len(assign_tasks)} tasks done, "
                      f"{len(cluster_assignments)} assigned so far "
                      f"({time.time() - t0:.0f}s elapsed)")
            if time.time() - last_checkpoint_time > checkpoint_interval_seconds:
                _save_checkpoint()
                last_checkpoint_time = time.time()
    _save_checkpoint()
    print(f"[assign] done: {len(cluster_assignments)} assigned total, {n_skipped_total} skipped "
          f"this run (missing .pt or incomplete ring/backbone atoms) ({time.time() - t0:.0f}s elapsed)")

    # --- Step 5: write sample_class into sampling_index and save ---
    n_written = 0
    for key, label in reclassified.items():
        sampling_index[key]["sample_class"] = label
        n_written += 1
    for key, label in cluster_assignments.items():
        sampling_index[key]["sample_class"] = label
        n_written += 1
    print(f"[write] {n_written} entries given a sample_class "
          f"({len(reclassified)} FR3D gap label, {len(cluster_assignments)} geom_cluster)")

    index_path = dataset_path / "sampling_index.json"
    if in_place:
        backup_path = index_path.with_suffix(
            f".json.bak.{datetime.datetime.now():%Y%m%d_%H%M%S}")
        print(f"[write] --in_place: backing up original to {backup_path}")
        index_path.rename(backup_path)
        out_path = index_path
    else:
        out_path = dataset_path / "sampling_index_with_sample_class.json"

    with open(out_path, "w") as f:
        json.dump(sampling_index, f)
    print(f"[done] wrote {out_path} ({time.time() - t0:.0f}s total)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset_path", default="data/nucleotide_pairs_dataset_5A_autoencoder_splits")
    ap.add_argument("--n_clusters", type=int, default=24)
    ap.add_argument("--fit_sample_size", type=int, default=500_000,
                     help="Random subsample of the truly-unannotated pool used to fit MiniBatchKMeans.")
    ap.add_argument("--max_pairs_per_task", type=int, default=2_000,
                     help="Cap on pairs per multiprocessing task; larger PDBs are split into "
                          "several sub-tasks so they can't stall a whole worker for hours.")
    ap.add_argument("--checkpoint_interval_seconds", type=float, default=300,
                     help="How often to persist cluster-assignment progress during the (by far "
                          "most expensive) assign step, so an interruption loses at most this much.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--in_place", action="store_true",
                     help="Overwrite the dataset's sampling_index.json (after writing a timestamped .bak). "
                          "Default: write sampling_index_with_sample_class.json alongside it instead.")
    ap.add_argument("--skip_fr3d", action="store_true",
                     help="Skip the FR3D gap-category re-annotation pass (e.g. to re-run only the "
                          "clustering step with cached results); every '' entry then goes straight "
                          "to geometric clustering.")
    ap.add_argument("--fr3d_patch_only", action="store_true",
                     help="Only add FR3D labels for structures the original pass could not read, "
                          "leaving every existing geom_cluster_<k> assignment exactly as it is "
                          "(see patch_missing_fr3d_labels). Skips the fit and assign steps, so "
                          "clusters keep their identity -- geom_cluster_7 still means what it "
                          "meant before, with fewer members.")
    ap.add_argument("--fr3d_patch_all", action="store_true",
                     help="[--fr3d_patch_only] Re-run FR3D on every structure with a CIF, not just "
                          "those currently carrying no FR3D label.")
    ap.add_argument("--dry_run", action="store_true",
                     help="[--fr3d_patch_only] Report what would change and write nothing.")
    args = ap.parse_args()
    if args.fr3d_patch_only:
        patch_missing_fr3d_labels(
            dataset_path=args.dataset_path,
            num_workers=args.num_workers,
            in_place=args.in_place,
            only_missing=not args.fr3d_patch_all,
            dry_run=args.dry_run,
        )
        return
    compute_and_write_sample_classes(
        dataset_path=args.dataset_path,
        n_clusters=args.n_clusters,
        fit_sample_size=args.fit_sample_size,
        max_pairs_per_task=args.max_pairs_per_task,
        checkpoint_interval_seconds=args.checkpoint_interval_seconds,
        seed=args.seed,
        num_workers=args.num_workers,
        in_place=args.in_place,
        skip_fr3d=args.skip_fr3d,
    )


if __name__ == "__main__":
    main()
