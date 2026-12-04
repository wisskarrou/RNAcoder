"""Offline feasibility check for geometry-based subsampling of nucleotide_pairs.

Context: the nucleotide_pairs_dataset_* folders (built by save_dataset_nucleotide_pairs.py)
enumerate ALL nucleotide pairs within a geometric threshold, not just annotated
FR3D base pairs/stacking. ~90% of pairs carry LW == "" (residue_pair_dataset.py's
sentinel for "no FR3D edge in the rnaglib graph"). rnaglib's own graph-building
pipeline (rnaglib.prepare_data.fr3d_2_graphs) only ever requests FR3D's "basepair"/"stacking"
categories, so real base-phosphate (BPh), base-ribose (BR), sugar-ribose and
base-oxygen-stacking (sO) contacts are invisible to it and silently fall into
that same "" bucket alongside genuinely non-interacting geometric neighbors.

This version of the script closes that gap itself (without touching rnaglib):
it re-runs FR3D directly, requesting the categories rnaglib never asks for
("backbone" -> BPh/BR, plus "sugar_ribose" and "sO"), and uses those results to
promote as many "" pairs as possible to a real interaction-type label *before*
any clustering happens. Unsupervised clustering (on an expanded, backbone-aware
but still base-centric-frame descriptor) is then applied only to whatever
remains after that -- i.e. pairs FR3D itself does not attribute to any known
interaction category.

Method:
  1. Pick a small representative subset of PDB structures (both present in the
     dataset and already cached as raw mmCIF at ~/.rnaglib/structures/, needed to
     re-run FR3D). Biased toward smaller structures on disk size so the FR3D
     pass stays fast.
  2. Re-run FR3D with category="backbone,sugar_ribose,sO" on those structures'
     raw CIF files (rnaglib's graphs never request these categories -- see
     rnaglib.prepare_data.fr3d_2_graphs, which only ever passes "basepair"/"basepair,stacking").
     Build a lookup from residue-pair -> interaction family (BPh/BR from
     "backbone", raw FR3D label otherwise).
  3. For every nucleotide-pair sample of the selected structures, assign
     sample_class = existing LW (if non-empty) else the fresh FR3D gap label
     (if found) else "" (now a strictly smaller, more genuinely-unannotated set).
  4. Compute an 18-dim descriptor for residue j's pose in residue i's frame:
     the original 9-dim base-centric descriptor (origin/ring-normal/in-plane
     axis, via frame_utils.build_frame's exact convention) plus C1', P and O2'
     positions, to give backbone-proximate contacts more discriminating signal
     -- while keeping the same base-centric frame (no change to how the frame
     itself is defined). Coords are already in residue i's local frame at
     dataset-build time (residue_pair_dataset.py:507-556), so no realignment
     is needed.
  5. Fit MiniBatchKMeans only on sample_class == "" (the residual, still
     genuinely unannotated bucket). Report cluster purity for cWW and other
     real LW families (held out of fitting, assigned to nearest centroid) as a
     sanity check that the descriptor still captures known interaction
     geometry, plus how many "" pairs got reclassified per newly-recovered
     category.

Does not modify train.py/sampler.py/dataset code -- purely a standalone check.

Usage:
    python analyze_nucleotide_pair_clustering.py \\
        --dataset_path data/nucleotide_pairs_dataset_5A_autoencoder_splits \\
        --n_pdbs 40 --n_clusters 24 --seed 0
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from RNAcoder.constants import NT_INDEX_TO_NT_TYPE, UNKNOWN_RESIDUE_TYPE
from RNAcoder.constants.atom_types import ATOM_IDX_TO_NAME
from RNAcoder.utils.atom37_tensors import graph_tensors_to_atom37_arrays
from RNAcoder.utils.frame_utils import build_frame

def _default_structures_dir() -> Path:
    """Where to look for the raw mmCIF files the gap-category FR3D run needs.

    ``~/.rnaglib/structures`` only holds whatever rnaglib happened to download on demand, so it
    may be a partial set; a full mirror of the mmCIF files can be placed next to the repository,
    in ``<repo>/../structures``, or pointed to with ``RNACODER_STRUCTURES_DIR``. Pointing
    at a partial cache is not a crash but a silent quality loss -- structures without a CIF
    get no BR/BPh/sO label and fall through to a geom_cluster_<k> one, and because PDB ids are
    handed out chronologically that gap concentrates in the newest entries, which an
    alphabetically ordered train/val/test split then turns into a label shift between splits.
    Override with the ``RNACODER_STRUCTURES_DIR`` environment variable.

    :returns: The structures directory to read CIFs from.
    """
    override = os.environ.get("RNACODER_STRUCTURES_DIR")
    if override:
        return Path(override)
    sibling = Path(__file__).resolve().parent.parent / "structures"
    if sibling.is_dir():
        return sibling
    return Path.home() / ".rnaglib" / "structures"


STRUCTURES_DIR = _default_structures_dir()

# Categories rnaglib's own graph-building pipeline never requests (it only ever
# asks FR3D for "basepair"/"basepair,stacking", see rnaglib.prepare_data.fr3d_2_graphs).
# "backbone" yields both base-phosphate (BPh) and base-ribose (BR) annotations.
GAP_CATEGORIES = "backbone,sugar_ribose,sO"

BACKBONE_FAMILY_RE = re.compile(r"^n?\d*(BPh|BR)$")

BACKBONE_ATOM_NAMES = ["C1'", "P", "O2'"]


def atom37_row_to_dict(coords_row, mask_row, types_row) -> dict[str, list[float]]:
    d = {}
    for k in range(coords_row.shape[0]):
        if mask_row[k]:
            name = ATOM_IDX_TO_NAME.get(int(types_row[k]))
            if name is not None:
                d[name] = coords_row[k].tolist()
    return d


def compute_descriptor(coords, atom_mask, atom_types, residue_types) -> np.ndarray | None:
    """18-dim descriptor for residue j (index 1)'s pose in residue i's frame
    (already the storage frame -- see module docstring):
      [origin(3), ring_normal(3), in_plane_axis(3), C1'(3), P(3), O2'(3)]
    The first 9 dims re-derive residue j's own base frame via
    frame_utils.build_frame's exact convention (same as used to build the
    pair's stored frame in the first place, just applied to residue j). The
    last 9 dims add backbone-proximate atom positions -- still expressed in
    the same base-centric frame, no change to how that frame is defined --
    so contacts near the phosphate/ribose (BPh/BR-like geometry) have more
    signal to be told apart from pure base-base geometry.
    """
    res_type_j = int(residue_types[1])
    if res_type_j == UNKNOWN_RESIDUE_TYPE or res_type_j not in NT_INDEX_TO_NT_TYPE:
        return None
    nt_type_j = NT_INDEX_TO_NT_TYPE[res_type_j]
    heavy_j = atom37_row_to_dict(coords[1], atom_mask[1], atom_types[1])
    try:
        frame_j = build_frame({"heavy_atoms": heavy_j}, {}, nt_type_j, "base_pairs", "base")
    except Exception:
        return None
    origin = frame_j["origin"]
    z_vec, x_vec = frame_j["axes"][2], frame_j["axes"][0]

    backbone_coords = []
    for name in BACKBONE_ATOM_NAMES:
        xyz = heavy_j.get(name)
        if xyz is None:
            return None
        backbone_coords.append(xyz)

    return np.concatenate([origin, z_vec, x_vec, *backbone_coords]).astype(np.float32)


def load_pdb_ids_in_dataset(dataset_path: Path) -> set[str]:
    return {p.name for p in dataset_path.iterdir() if p.is_dir()}


def select_representative_pdbs(dataset_path: Path, n_pdbs: int, seed: int) -> list[str]:
    in_dataset = load_pdb_ids_in_dataset(dataset_path)
    cif_files = {p.stem.lower(): p for p in STRUCTURES_DIR.glob("*.cif")}
    candidates = sorted(in_dataset & cif_files.keys())
    if not candidates:
        raise RuntimeError("No PDB ids found both in the dataset and in ~/.rnaglib/structures/")
    # Bias toward smaller structures on disk (cheap proxy for #chains/#residues)
    # so the FR3D re-annotation pass stays fast, per "not too long".
    candidates_by_size = sorted(candidates, key=lambda pid: cif_files[pid].stat().st_size)
    pool = candidates_by_size[: max(n_pdbs * 3, 60)]
    rng = random.Random(seed)
    chosen = rng.sample(pool, min(n_pdbs, len(pool)))
    return chosen


def load_relevant_sampling_index(dataset_path: Path, pdb_ids: set[str]) -> dict:
    with open(dataset_path / "sampling_index.json") as f:
        full = json.load(f)
    filtered = {k: v for k, v in full.items() if k.split(".", 1)[0] in pdb_ids}
    del full
    return filtered


def parse_fr3d_unit_id(raw: str) -> str:
    parts = raw.split("|")
    pdbid, chain, pos = parts[0].lower(), parts[2], parts[4]
    icode = parts[5].strip() if len(parts) > 5 and parts[5] else ""
    return f"{pdbid}.{chain}.{pos}{icode}"


def normalize_gap_label(category: str, interaction: str) -> str:
    interaction = interaction.strip()
    if category == "backbone":
        m = BACKBONE_FAMILY_RE.match(interaction)
        return m.group(1) if m else interaction
    return interaction  # sugar_ribose / sO: keep the raw FR3D label


def _fr3d_gap_worker(pdbid: str) -> tuple[dict[str, str], Counter]:
    """Runs FR3D for one PDB. Module-level (not a closure) so it's picklable
    for multiprocessing."""
    from fr3d.classifiers.NA_pairwise_interactions import generatePairwiseAnnotation_import

    gap_labels: dict[str, str] = {}
    category_counts: Counter = Counter()
    cif_path = STRUCTURES_DIR / f"{pdbid}.cif"
    try:
        df = generatePairwiseAnnotation_import(str(cif_path), category=GAP_CATEGORIES)
    except Exception as e:
        print(f"[fr3d] {pdbid}: FAILED ({e})")
        return gap_labels, category_counts
    if df is None or len(df) == 0:
        return gap_labels, category_counts
    for _, row in df.iterrows():
        category = str(row["category"]).strip()
        if category == "basepair":
            # generatePairwiseAnnotation_import always returns basepair rows
            # regardless of the requested category string (confirmed empirically);
            # this is redundant with rnaglib's own LW field, not a "gap" category.
            continue
        family = normalize_gap_label(category, str(row["interaction"]))
        try:
            a = parse_fr3d_unit_id(str(row["source"]))
            b = parse_fr3d_unit_id(str(row["target"]))
        except Exception:
            continue
        gap_labels.setdefault(f"{a}_{b}", family)
        gap_labels.setdefault(f"{b}_{a}", family)
        category_counts[family] += 1
    return gap_labels, category_counts


def run_fr3d_gap_categories(pdb_ids: list[str], num_workers: int = 1) -> tuple[dict[str, str], Counter]:
    """Re-runs FR3D (here, not in rnaglib) for the categories rnaglib's own graph
    construction never requests. Returns (pair_key -> family label, per-category hit counts).
    Both residue orderings of each pair are added to the lookup. Embarrassingly parallel
    over PDBs -- num_workers>1 uses a process pool (chunksize=1, since per-structure FR3D
    cost varies a lot and a bigger default chunk would let one large structure stall a
    whole batch of otherwise-fast ones behind it)."""
    gap_labels: dict[str, str] = {}
    category_counts: Counter = Counter()
    if num_workers <= 1:
        for pdbid in pdb_ids:
            local_labels, local_counts = _fr3d_gap_worker(pdbid)
            gap_labels.update(local_labels)
            category_counts.update(local_counts)
    else:
        import multiprocessing as mp
        # spawn, not fork: the caller may already have a large dataset index loaded in
        # memory (sampling_index.json can be 1GB+) -- fork would have every worker
        # inherit that heap via copy-on-write, and Python's refcounting/cyclic GC touches
        # object headers even on read-only access, which can silently balloon each
        # worker's private memory footprint. spawn starts each worker as a fresh
        # interpreter that only receives the pdbid string it's given.
        ctx = mp.get_context("spawn")
        with ctx.Pool(num_workers) as pool:
            for local_labels, local_counts in pool.imap_unordered(_fr3d_gap_worker, pdb_ids, chunksize=1):
                gap_labels.update(local_labels)
                category_counts.update(local_counts)
    return gap_labels, category_counts


def collect_records(dataset_path: Path, entries: dict, gap_labels: dict[str, str],
                     threshold: float, max_pairs_per_pdb: int, seed: int):
    rng = random.Random(seed)
    by_pdb: dict[str, list[str]] = {}
    for key in entries:
        by_pdb.setdefault(key.split(".", 1)[0], []).append(key)

    records = []
    n_missing_pt, n_bad_descriptor = 0, 0
    reclassified_counts: Counter = Counter()
    thr_str = f"{threshold:.1f}"
    for pdbid, keys in by_pdb.items():
        if len(keys) > max_pairs_per_pdb:
            keys = rng.sample(keys, max_pairs_per_pdb)
        for key in keys:
            pt_path = dataset_path / pdbid / f"{key}_threshold_{thr_str}.pt"
            if not pt_path.exists():
                n_missing_pt += 1
                continue
            bundle = torch.load(pt_path, weights_only=True)
            coords, atom_mask, atom_types, _ = graph_tensors_to_atom37_arrays(
                bundle["pos_flat"], bundle["x_flat"], bundle["residue_membership"],
                bundle["residue_types"], compute_broad_atom_types=False,
            )
            descriptor = compute_descriptor(coords, atom_mask, atom_types, bundle["residue_types"])
            if descriptor is None:
                n_bad_descriptor += 1
                continue
            meta = entries[key]
            sample_class = meta["LW"]
            reclassified = False
            if not sample_class:
                gap_label = gap_labels.get(key)
                if gap_label is not None:
                    sample_class = gap_label
                    reclassified = True
                    reclassified_counts[gap_label] += 1
            records.append({
                "sample_name": key, "pdbid": pdbid,
                "LW": meta["LW"], "sample_class": sample_class, "reclassified": reclassified,
                "is_modified": meta["is_modified"], "descriptor": descriptor,
            })
    print(f"[collect] {len(records)} descriptors built, {n_missing_pt} missing .pt, "
          f"{n_bad_descriptor} skipped (incomplete ring/backbone atoms)")
    print(f"[reclassify] previously-'' pairs promoted to a real FR3D gap-category label: "
          f"{dict(reclassified_counts)}")
    return records


def purity(cluster_ids: np.ndarray, label_mask: np.ndarray) -> tuple[float, int, Counter]:
    sub = cluster_ids[label_mask]
    if len(sub) == 0:
        return float("nan"), 0, Counter()
    counts = Counter(sub.tolist())
    top_count = counts.most_common(1)[0][1]
    return top_count / len(sub), len(sub), counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset_path", default="data/nucleotide_pairs_dataset_5A_autoencoder_splits")
    ap.add_argument("--n_pdbs", type=int, default=40)
    ap.add_argument("--n_clusters", type=int, default=24)
    ap.add_argument("--max_pairs_per_pdb", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output_dir", default="nucleotide_pair_clustering_analysis")
    args = ap.parse_args()

    t0 = time.time()
    dataset_path = Path(args.dataset_path)
    with open(dataset_path / "metadata.json") as f:
        threshold = json.load(f)["threshold"]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pdb_ids = select_representative_pdbs(dataset_path, args.n_pdbs, args.seed)
    print(f"[select] using {len(pdb_ids)} representative PDB structures: {pdb_ids}")

    entries = load_relevant_sampling_index(dataset_path, set(pdb_ids))
    print(f"[index] {len(entries)} candidate pairs across selected structures")

    print(f"[fr3d] re-running FR3D here (not in rnaglib) with category='{GAP_CATEGORIES}' -- "
          f"the categories rnaglib's own graph construction never requests...")
    gap_labels, gap_category_counts = run_fr3d_gap_categories(pdb_ids)
    print(f"[fr3d] raw gap-category hits found: {dict(gap_category_counts)}")

    records = collect_records(dataset_path, entries, gap_labels, threshold, args.max_pairs_per_pdb, args.seed)
    if len(records) < args.n_clusters * 10:
        raise RuntimeError(f"Too few descriptors ({len(records)}) for {args.n_clusters} clusters; "
                            f"increase --n_pdbs or --max_pairs_per_pdb.")

    X = np.stack([r["descriptor"] for r in records])
    sample_class = np.array([r["sample_class"] for r in records])
    LW = np.array([r["LW"] for r in records])
    fit_mask = sample_class == ""
    print(f"[fit] {fit_mask.sum()} genuinely unannotated pairs to fit clustering on "
          f"(after FR3D gap-category reclassification), {(~fit_mask).sum()} have a real "
          f"interaction-type label (original LW or newly-recovered gap category) and are "
          f"held out of fitting")

    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import MiniBatchKMeans

    scaler = StandardScaler().fit(X[fit_mask])
    X_scaled = scaler.transform(X)
    kmeans = MiniBatchKMeans(n_clusters=args.n_clusters, random_state=args.seed,
                              n_init=10, batch_size=min(1024, fit_mask.sum()))
    kmeans.fit(X_scaled[fit_mask])
    cluster_ids = kmeans.predict(X_scaled)

    fit_cluster_counts = Counter(cluster_ids[fit_mask].tolist())
    print(f"[clusters] size distribution over the fit (genuinely unannotated) set: "
          f"{sorted(fit_cluster_counts.items())}")

    report = {
        "n_pdbs_used": len(pdb_ids), "pdb_ids": pdb_ids,
        "n_samples_total": len(records), "n_samples_fit": int(fit_mask.sum()),
        "n_clusters": args.n_clusters,
        "gap_category_raw_hits": dict(gap_category_counts),
        "reclassified_counts": dict(Counter(r["sample_class"] for r in records if r["reclassified"])),
        "cluster_size_counts_fit_set": dict(fit_cluster_counts),
    }

    # --- cWW validation (uses existing LW annotations already in sampling_index.json) ---
    cWW_mask = LW == "cWW"
    p, n, counts = purity(cluster_ids, cWW_mask)
    print(f"[cWW] n={n}, purity (top-cluster fraction)={p:.3f}, "
          f"top clusters={counts.most_common(3)}")
    report["cWW"] = {"n": n, "purity": p, "top_clusters": counts.most_common(5)}

    # Purity for every other original (rnaglib) LW/stacking family present, for context.
    other_lw_purity = {}
    for lw_val in sorted(set(LW) - {"", "cWW"}):
        mask = LW == lw_val
        p2, n2, counts2 = purity(cluster_ids, mask)
        if n2 >= 5:
            other_lw_purity[lw_val] = {"n": n2, "purity": p2, "top_clusters": counts2.most_common(3)}
    report["other_lw_purity"] = other_lw_purity

    # --- FYI diagnostic: where would the newly-recovered gap-category pairs have landed
    # if we'd clustered them instead of giving them their own explicit label? Not used for
    # anything (they're excluded from the fit set by construction) -- purely informative,
    # to see whether the descriptor's geometry alone would have separated them too.
    gap_diag = {}
    for fam in sorted(set(r["sample_class"] for r in records if r["reclassified"])):
        mask = np.array([r["reclassified"] and r["sample_class"] == fam for r in records])
        p4, n4, counts4 = purity(cluster_ids, mask)
        gap_diag[fam] = {"n": n4, "purity_if_clustered": p4, "top_clusters": counts4.most_common(3)}
        print(f"[{fam} diag] n={n4}, purity-if-clustered={p4:.3f}, top clusters={counts4.most_common(3)}")
    report["gap_category_cluster_diagnostic"] = gap_diag

    if "BPh" in gap_diag and "BR" in gap_diag and gap_diag["BPh"]["n"] >= 5 and gap_diag["BR"]["n"] >= 5:
        from sklearn.metrics import normalized_mutual_info_score
        bph_mask = np.array([r["reclassified"] and r["sample_class"] == "BPh" for r in records])
        br_mask = np.array([r["reclassified"] and r["sample_class"] == "BR" for r in records])
        y = np.array([0] * bph_mask.sum() + [1] * br_mask.sum())
        c = np.concatenate([cluster_ids[bph_mask], cluster_ids[br_mask]])
        nmi = normalized_mutual_info_score(y, c)
        print(f"[BPh vs BR diag] normalized mutual info between cluster id and BPh/BR identity: {nmi:.3f}")
        report["bph_br_nmi_diagnostic"] = nmi

    # --- quick 2D visualization ---
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.decomposition import PCA

        proj = PCA(n_components=2, random_state=args.seed).fit(X_scaled[fit_mask]).transform(X_scaled)
        fig, ax = plt.subplots(figsize=(7, 7))
        ax.scatter(proj[fit_mask, 0], proj[fit_mask, 1], c=cluster_ids[fit_mask],
                   cmap="tab20", s=3, alpha=0.3, label="unannotated (fit set)")
        if cWW_mask.sum():
            ax.scatter(proj[cWW_mask, 0], proj[cWW_mask, 1], c="black", marker="x", s=25, label="cWW")
        markers = {"BPh": ("red", "^"), "BR": ("blue", "s")}
        for fam, (color, marker) in markers.items():
            mask = np.array([r["reclassified"] and r["sample_class"] == fam for r in records])
            if mask.sum():
                ax.scatter(proj[mask, 0], proj[mask, 1], c=color, marker=marker, s=35, label=fam)
        ax.set_title("Nucleotide-pair geometry clusters (PCA projection)")
        ax.legend(markerscale=2)
        fig.savefig(output_dir / "clusters_pca.png", dpi=150)
        print(f"[plot] saved {output_dir / 'clusters_pca.png'}")
    except Exception as e:
        print(f"[plot] skipped ({e})")

    report["elapsed_seconds"] = time.time() - t0
    with open(output_dir / "report.json", "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"[done] report written to {output_dir / 'report.json'} "
          f"({report['elapsed_seconds']:.1f}s total)")


if __name__ == "__main__":
    main()
