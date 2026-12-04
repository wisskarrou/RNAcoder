"""
Compare autoencoder latent-space geometry against Leontis-Westhof isostericity.

Produces a single square figure whose rows/columns are the 18 LW families:
  • Upper triangle  — pairwise isostericity  (from rnaglib, higher = more isosteric)
  • Lower triangle  — pairwise cosine similarity of per-family mean embeddings
  • Diagonal        — masked (grey), annotated with family labels
  • Summary stat    — Spearman ρ between the two flattened triangles (printed on plot)

Design rationale
----------------
The split-triangle layout is the canonical way to compare two symmetric pairwise
measures in the same figure without doubling the ink. It is standard in
Representational Similarity Analysis (RSA) figures published at NeurIPS/ICML/ICLR
(Kriegeskorte et al., 2008; Kornblith et al. ICML 2019 CKA paper) and in
neuroscience journals.

Row/column order is determined by hierarchical clustering on the *isostericity*
matrix (Ward linkage, 1 – normalised-iso as distance), so the biological ground-
truth defines the axis ordering.  This makes structural agreement – or disagreement
– between the two triangles immediately readable.

Usage
-----
    python plot_isostericity_vs_embedding.py \\
        --embeddings_dir RNAcoder/src/embeddings/debug \\
        --sampling_index data/base_pairs_dataset_nr_5A/sampling_index.json

Dependencies: torch, numpy, scipy, matplotlib, rnaglib
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
import torch

# ── rnaglib imports ────────────────────────────────────────────────────────────
try:
    from rnaglib.config import iso_mat, EDGE_MAP_RGLIB
except ImportError:
    sys.exit(
        "[ERROR] rnaglib not installed or iso_mat/EDGE_MAP_RGLIB not available.\n"
        "Install with: pip install rnaglib"
    )

from RNAcoder.constants import LW_FAMILIES, N_FAM, idi_mat

# ══════════════════════════════════════════════════════════════════════════════
# 1. Build the 18×18 isostericity matrix from rnaglib
# ══════════════════════════════════════════════════════════════════════════════

def build_iso_matrix() -> np.ndarray:
    """
    Extract the 18×18 sub-matrix of iso_mat corresponding to LW_FAMILIES.
    iso_mat is 20×20 and includes 'B3%' and 'B53' (backbone entries) that we
    drop.  Values are isostericity indices: 1 = perfectly isosteric (identity),
    0 = minimally isosteric (total dissimilarity).
    Returns a float64 array of shape (18, 18).
    """
    # EDGE_MAP_RGLIB maps family-name → column index in iso_mat
    try:
        idx = [EDGE_MAP_RGLIB[fam] for fam in LW_FAMILIES]
    except KeyError as e:
        sys.exit(f"[ERROR] Family {e} not found in EDGE_MAP_RGLIB. "
                 f"Available keys: {list(EDGE_MAP_RGLIB.keys())}")

    iso_arr = np.array(iso_mat, dtype=float)
    sub = iso_arr[np.ix_(idx, idx)]
    return sub


# ══════════════════════════════════════════════════════════════════════════════
# 2. Load embeddings and compute per-family mean embeddings
# ══════════════════════════════════════════════════════════════════════════════

def load_embeddings(embeddings_dir: Path) -> tuple[list[str], np.ndarray]:
    names: list[str] = []
    vectors: list[np.ndarray] = []

    rna_dirs = sorted(p for p in embeddings_dir.iterdir() if p.is_dir())
    if not rna_dirs:
        sys.exit(f"[ERROR] No RNA sub-folders found in {embeddings_dir}")

    for rna_dir in rna_dirs:
        bp_file = rna_dir / "base_pairs.pt"
        if not bp_file.exists():
            continue
        data: dict = torch.load(bp_file, map_location="cpu")
        print(bp_file)
        for bp_name, tensor in data.items():
            names.append(bp_name)
            vectors.append(tensor.detach().cpu().numpy().flatten())

    if not vectors:
        sys.exit("[ERROR] No embeddings loaded.")

    return names, np.stack(vectors, axis=0)


def load_lw_labels(sampling_index_path: Path) -> dict[str, str]:
    if not sampling_index_path.exists():
        sys.exit(f"[ERROR] sampling_index.json not found at {sampling_index_path}")
    with open(sampling_index_path) as f:
        index = json.load(f)
    return {bp: entry.get("LW", "unknown") for bp, entry in index.items()}


def per_family_mean_embeddings(
    names: list[str],
    matrix: np.ndarray,
    lw_labels: dict[str, str],
) -> tuple[np.ndarray, list[str]]:
    """
    Return (means, present_families) where means[i] is the centroid of all
    embeddings belonging to LW_FAMILIES[i].  Families with zero samples are
    filled with NaN and reported as warnings.
    """
    buckets: dict[str, list[np.ndarray]] = defaultdict(list)
    for name, vec in zip(names, matrix):
        fam = lw_labels.get(name, "unknown")
        if fam in LW_FAMILIES:
            buckets[fam].append(vec)

    dim = matrix.shape[1]
    means = np.full((N_FAM, dim), np.nan)
    present = []
    for i, fam in enumerate(LW_FAMILIES):
        if fam in buckets:
            means[i] = np.mean(buckets[fam], axis=0)
            present.append(fam)
        else:
            print(f"  [WARN] No embeddings for family '{fam}' — will be excluded.")

    print(f"[INFO] Mean embeddings computed for {len(present)}/{N_FAM} families.")
    return means, present


def cosine_similarity_matrix(means: np.ndarray) -> np.ndarray:
    """
    Compute an 18×18 matrix of pairwise cosine similarities between family
    mean embeddings.  NaN rows/cols (missing families) yield NaN entries.
    """
    norms = np.linalg.norm(means, axis=1, keepdims=True)
    # avoid division by zero for all-NaN rows
    with np.errstate(invalid="ignore"):
        normed = np.where(norms > 0, means / norms, np.nan)
    sim = normed @ normed.T  # (18, 18)
    np.fill_diagonal(sim, np.nan)  # diagonal will be masked
    return sim


# ══════════════════════════════════════════════════════════════════════════════
# 3. Hierarchical clustering reorder  (on isostericity — the ground truth)
# ══════════════════════════════════════════════════════════════════════════════

def cluster_order(iso_sub: np.ndarray) -> np.ndarray:
    """
    Ward-linkage hierarchical clustering on the normalised isostericity
    distance matrix.  Returns the leaf order as a permutation of range(18).

    Using the biological ground truth (isostericity) to define the axis order
    is the principled choice: it groups structurally similar families together,
    making any agreement or disagreement between the two triangles immediately
    visible as diagonal blocks.
    """
    # normalise similarity to [0, 1] then convert to distance = 1 - similarity
    iso_norm = iso_sub.copy()
    finite = iso_norm[np.isfinite(iso_norm)]
    if finite.max() > finite.min():
        iso_norm = (iso_norm - finite.min()) / (finite.max() - finite.min())

    # replace NaN with 0.0 (minimum similarity = maximum distance)
    iso_norm = np.nan_to_num(iso_norm, nan=0.0)
    np.fill_diagonal(iso_norm, 1.0)   # self-similarity = 1 → distance = 0

    # convert similarity → distance for Ward linkage
    dist_mat = 1.0 - iso_norm

    # squareform expects a condensed distance vector
    condensed = squareform(dist_mat, checks=False)
    Z = linkage(condensed, method="ward")
    return leaves_list(Z)


# ══════════════════════════════════════════════════════════════════════════════
# 4. Plot
# ══════════════════════════════════════════════════════════════════════════════

def _spearman_between_triangles(
    iso_sub: np.ndarray,
    cos_sim: np.ndarray,
) -> tuple[float, float]:
    """
    Compute Spearman ρ between vectorised upper triangle of iso_sub and
    lower triangle of cos_sim (matching cell pairs).

    Following RSA best practice (Kriegeskorte et al. 2008; Kornblith et al.
    ICML 2019): correlate flattened triangles of the two matrices.
    Both iso_sub (1 = isosteric) and cos_sim (1 = identical direction) are on
    a "higher = more similar" scale, so no sign flip is needed.
    """
    ii, jj = np.triu_indices(N_FAM, k=1)
    iso_vec = iso_sub[ii, jj]
    cos_vec = cos_sim[jj, ii]  # lower triangle, matching cells

    mask = np.isfinite(iso_vec) & np.isfinite(cos_vec)
    if mask.sum() < 3:
        return float("nan"), float("nan")

    # both measures: higher = more similar — correlate directly
    rho, pval = spearmanr(iso_vec[mask], cos_vec[mask])
    return float(rho), float(pval)


def plot(
    iso_sub: np.ndarray,
    cos_sim: np.ndarray,
    order: np.ndarray,
    output_path: Path,
    encoder_name: str,
    matrix_type: str,
) -> None:
    """
    Draw the split-triangle comparison matrix.

    Upper triangle  = isostericity index   (own colormap + colorbar)
    Lower triangle  = cosine similarity    (own colormap + colorbar)
    Diagonal        = grey, family labels
    """
    # ── reorder both matrices ─────────────────────────────────────────────────
    iso_r  = iso_sub[np.ix_(order, order)].copy()
    cos_r  = cos_sim[np.ix_(order, order)].copy()
    labels = [LW_FAMILIES[i] for i in order]

    # ── normalise isostericity to [0, 1]  (1 = most isosteric) ───────────────
    finite = iso_r[np.isfinite(iso_r)]
    vmin_iso, vmax_iso = float(finite.min()), float(finite.max())
    iso_norm = (iso_r - vmin_iso) / (vmax_iso - vmin_iso + 1e-9)

    # ── compose the display matrix ────────────────────────────────────────────
    #    We build a single (N, N) array for the image, using two separate
    #    colour mappings applied via RGBA compositing.
    #
    #    Strategy:
    #      - Render the full matrix with imshow twice (upper / lower), using
    #        triangle masks so each imshow only colours its own triangle.
    #      - A third imshow fills the diagonal with a neutral grey.

    fig, ax = plt.subplots(figsize=(10, 9))

    # ── upper triangle: isostericity ─────────────────────────────────────────
    # colourmap: YlGn — low (not isosteric) = light yellow, high (isosteric) = dark green
    cmap_iso = plt.cm.YlGn
    norm_iso = Normalize(vmin=0, vmax=1)

    upper_mask = np.full((N_FAM, N_FAM), np.nan)
    ri, ci = np.triu_indices(N_FAM, k=1)
    upper_mask[ri, ci] = iso_norm[ri, ci]
    im_iso = ax.imshow(upper_mask, cmap=cmap_iso, norm=norm_iso,
                       origin="upper", aspect="equal", interpolation="nearest")

    # ── lower triangle: cosine similarity ────────────────────────────────────
    # colourmap: PuBu — low similarity = white/light, high = dark blue
    cmap_cos = plt.cm.PuBu
    vmin_cos = np.nanmin(cos_r)
    vmax_cos = np.nanmax(cos_r)
    norm_cos = Normalize(vmin=vmin_cos, vmax=vmax_cos)

    lower_mask = np.full((N_FAM, N_FAM), np.nan)
    li, lj = np.tril_indices(N_FAM, k=-1)
    lower_mask[li, lj] = cos_r[li, lj]
    im_cos = ax.imshow(lower_mask, cmap=cmap_cos, norm=norm_cos,
                       origin="upper", aspect="equal", interpolation="nearest")

    # ── diagonal: neutral grey ────────────────────────────────────────────────
    for d in range(N_FAM):
        ax.add_patch(
            mpatches.FancyBboxPatch(
                (d - 0.5, d - 0.5), 1.0, 1.0,
                boxstyle="square,pad=0",
                facecolor="#d8d8d8", edgecolor="none", zorder=3,
            )
        )
        ax.text(d, d, labels[d],
                ha="center", va="center",
                fontsize=6.5, fontweight="bold", color="#333333", zorder=4)

    # ── grid lines ───────────────────────────────────────────────────────────
    for x in np.arange(-0.5, N_FAM, 1):
        ax.axhline(x, color="white", linewidth=0.4, zorder=5)
        ax.axvline(x, color="white", linewidth=0.4, zorder=5)

    # ── axes labels ───────────────────────────────────────────────────────────
    ax.set_xticks(range(N_FAM))
    ax.set_yticks(range(N_FAM))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    ax.tick_params(length=0)

    # ── Spearman summary ──────────────────────────────────────────────────────
    rho, pval = _spearman_between_triangles(iso_r, cos_r)
    pval_str = f"p = {pval:.3f}" if pval >= 0.001 else "p < 0.001"
    ax.set_title(
        f"{'Isostericity'  if matrix_type=='iso_mat' else 'Isodiscreapancy index (IDI)'} vs Embedding Similarity — {encoder_name}\n"
        f"Spearman ρ = {rho:.3f}  ({pval_str})   "
        f"[upper = {'isostericity ↑ more similar'  if matrix_type=='iso_mat' else 'isodiscreapancy index ↑ less similar'}  |  lower = cosine sim ↑ more similar]",
        fontsize=10, pad=12,
    )

    # ── triangle labels (in the margins) ─────────────────────────────────────
    ax.text(0.75, 0.98, "Isostericity\n(upper triangle)",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=8, color=cmap_iso(0.85), fontweight="bold")
    ax.text(0.25, 0.02, "Cosine similarity\n(lower triangle)",
            transform=ax.transAxes, ha="left", va="bottom",
            fontsize=8, color=cmap_cos(0.85), fontweight="bold")

    # ── colorbars ─────────────────────────────────────────────────────────────
    # isostericity — right side
    cb_iso = fig.colorbar(im_iso, ax=ax, fraction=0.035, pad=0.02,
                          shrink=0.55, anchor=(0.0, 0.85))
    cb_iso.set_label("Isostericity index\n(1 = isosteric, 0 = dissimilar)", fontsize=8)
    cb_iso.ax.tick_params(labelsize=7)
    # map ticks back to original scale
    tick_vals = np.linspace(0, 1, 5)
    tick_labels = [f"{v * (vmax_iso - vmin_iso) + vmin_iso:.1f}" for v in tick_vals]
    cb_iso.set_ticks(tick_vals)
    cb_iso.set_ticklabels(tick_labels)

    # cosine similarity — bottom
    cb_cos = fig.colorbar(im_cos, ax=ax, fraction=0.035, pad=0.04,
                          orientation="horizontal", shrink=0.55,
                          anchor=(0.15, 1.0))
    cb_cos.set_label("Cosine similarity of mean embeddings", fontsize=8)
    cb_cos.ax.tick_params(labelsize=7)

    # ── dendrogram annotation line (subtle diagonal) ──────────────────────────
    ax.plot([-0.5, N_FAM - 0.5], [-0.5, N_FAM - 0.5],
            color="black", linewidth=0.8, linestyle="--", alpha=0.3, zorder=6)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"[INFO] Plot saved to {output_path}")
    print(f"[INFO] Spearman ρ = {rho:.4f}  ({pval_str})")
    plt.show()


# ══════════════════════════════════════════════════════════════════════════════
# 5. CLI
# ══════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split-triangle matrix: isostericity vs autoencoder embedding similarity."
    )
    parser.add_argument("--matrix", type=str, required=True, choices=["iso_mat", "idi_mat"],
                        help="iso_mat: Isostericity matrix (RNAglib)/idi_mat: Isodiscreapancy index matrix (Frequency and isostericity of RNA base pairs , Stombaugh et al., 2009)")
    parser.add_argument("--embeddings_dir", type=Path, required=True,
                        help="Path to the encoder embeddings folder.")
    parser.add_argument("--sampling_index", type=Path, default=None,
                        help="Path to sampling_index.json.")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output PNG path (default: <embeddings_dir>/iso_vs_emb.png).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    embeddings_dir: Path = args.embeddings_dir.resolve()
    if not embeddings_dir.is_dir():
        sys.exit(f"[ERROR] embeddings_dir does not exist: {embeddings_dir}")

    if args.sampling_index is not None:
        sampling_index_path = args.sampling_index.resolve()
    else:
        script_dir = Path(__file__).resolve().parent
        sampling_index_path = (
            script_dir.parents[1] / "data/base_pairs_dataset_nr_5A/sampling_index.json"
        )
        if not sampling_index_path.exists():
            sampling_index_path = Path(
                "data/base_pairs_dataset_nr_5A/sampling_index.json"
            ).resolve()

    output_path = args.output or (embeddings_dir / f"iso_vs_emb_{args.matrix}.png")
    encoder_name = embeddings_dir.name

    # ── pipeline ──────────────────────────────────────────────────────────────
    
    if args.matrix=="iso_mat":
        print("[INFO] Building isostericity matrix from rnaglib …")
        iso_sub = build_iso_matrix()                         # (18, 18)
    else:
        iso_sub = idi_mat

    print("[INFO] Loading embeddings …")
    names, matrix = load_embeddings(embeddings_dir)
    lw_labels     = load_lw_labels(sampling_index_path)

    print("[INFO] Computing per-family mean embeddings …")
    means, present = per_family_mean_embeddings(names, matrix, lw_labels)

    print("[INFO] Computing cosine similarity matrix …")
    cos_sim = cosine_similarity_matrix(means)            # (18, 18), NaN on diag

    print("[INFO] Clustering families by isostericity (Ward linkage) …")
    order = cluster_order(iso_sub)

    plot(iso_sub, cos_sim, order, output_path, encoder_name, matrix_type=args.matrix)


if __name__ == "__main__":
    main()