"""Isostericity / isodiscrepancy correlation analysis (base_pairs mode only).

Compares embedding-space geometry (cosine similarity/distance) against
biological ground truth for base-pair substitutability: the rnaglib
isostericity matrix, the Stombaugh 2009 isodiscrepancy index, and
per-instance IDI computed directly from 3D coordinates.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

from RNAcoder.evaluation.latent_viz import _REPO_ROOT, _load_module
from RNAcoder.utils.isodiscrepancy import compute_isodiscrepancy_index


def _run_isostericity_evolution_plot(
    embeddings_dir: Path,
    alignments_dir: Path,
    output_path: Path,
    model_name: str,
    dataset_dir: Path | None = None,
) -> None:
    """
    Run plot_isostericity_evolution.py on the given embeddings directory.

    Loads alignment CSVs, ribosome embeddings, recomputes the aligned pairs'
    cosine_sim and the all-vs-all cosine-distance sample live from *this
    model's* embeddings (cached per *model_name*, invalidated automatically
    when a different model_name is seen), reuses the model-agnostic all-vs-all
    IDI sample (computed once from *dataset_dir*, the ribosome base-pair
    dataset holding the coordinate bundles needed for IDI, and shared across
    every encoder since IDI depends only on 3D geometry), and saves the figure
    to *output_path*.

    Only meaningful for base_pairs mode (ribosome embeddings are base-pair
    embeddings).  Silently skips if *alignments_dir* does not exist.
    """
    if not alignments_dir.exists():
        print(
            f"[Dashboard] isostericity evolution: alignments_dir not found at "
            f"{alignments_dir} — skipping."
        )
        return

    piev = _load_module(
        _REPO_ROOT / "latent_space_analysis" / "isostericity"
        / "plot_isostericity_evolution.py"
    )

    print("[Dashboard] isostericity evolution: loading alignment CSVs …")
    df = piev.load_all_csvs(alignments_dir)
    print(f"[Dashboard] isostericity evolution: {len(df):,} rows loaded.")

    print("[Dashboard] isostericity evolution: loading ribosome embeddings …")
    embeddings_dict = piev.load_all_embeddings(embeddings_dir)

    print(f"[Dashboard] isostericity evolution: aligned cosine_sim for model '{model_name}' …")
    df["cosine_sim"] = piev.load_or_compute_aligned_cosine_sim(df, embeddings_dict, model_name)

    print("[Dashboard] isostericity evolution: loading all-vs-all IDI sample (model-agnostic) …")
    sampled_pairs, all_vs_all_idi = piev.load_or_compute_all_vs_all_idi(
        piev.ALL_VS_ALL_IDI_CACHE_PATH, embeddings_dict, dataset_dir,
    )

    print(f"[Dashboard] isostericity evolution: all-vs-all cosine distance for model '{model_name}' …")
    all_vs_all_cosine = piev.load_or_compute_all_vs_all_cosine(
        sampled_pairs, embeddings_dict, model_name,
    )

    # Filtered independently: IDI stays model-agnostic, so it must not be
    # pruned based on which entries have a non-finite cosine distance for
    # this particular model.
    all_vs_all_cosine = all_vs_all_cosine[np.isfinite(all_vs_all_cosine)]
    all_vs_all_idi = all_vs_all_idi[np.isfinite(all_vs_all_idi)]
    print(
        f"[Dashboard] isostericity evolution: {len(all_vs_all_cosine):,} "
        f"all-vs-all cosine pairs, {len(all_vs_all_idi):,} all-vs-all IDI pairs available."
    )

    print("[Dashboard] isostericity evolution: loading IDI KS statistics (model-agnostic) …")
    idi_ks = piev.load_or_compute_idi_ks(piev.IDI_KS_CACHE_PATH, all_vs_all_idi, df)

    piev.make_figure(all_vs_all_cosine, all_vs_all_idi, df, idi_ks, output_path,
                      model_name=model_name)
    print(f"[Dashboard] isostericity evolution → {output_path}")


def _run_isostericity_plot(
    embeddings_dir: Path,
    sampling_index_path: Path,
    output_path: Path,
    encoder_name: str,
    matrix_type: str,
) -> tuple[float, float]:
    """
    Run plot_isostericity_vs_embedding.py pipeline, save plot, return (rho, pval).
    matrix_type: 'iso_mat' or 'idi_mat'.
    """
    pive = _load_module(
        _REPO_ROOT / "latent_space_analysis" / "isostericity"
        / "plot_isostericity_vs_embedding.py"
    )

    iso_sub = pive.build_iso_matrix() if matrix_type == "iso_mat" else pive.idi_mat

    names, matrix   = pive.load_embeddings(embeddings_dir)
    lw_labels       = pive.load_lw_labels(sampling_index_path)
    means, present  = pive.per_family_mean_embeddings(names, matrix, lw_labels)
    cos_sim         = pive.cosine_similarity_matrix(means)
    order           = pive.cluster_order(iso_sub)
    rho, pval       = pive._spearman_between_triangles(iso_sub, cos_sim)
    pive.plot(iso_sub, cos_sim, order, output_path, encoder_name, matrix_type)
    print(f"[Dashboard] Isostericity plot ({matrix_type}) → {output_path}")
    return rho, pval


def _compute_instance_correlations(
    embeddings_by_rna: dict[str, dict[str, torch.Tensor]],
    coords_by_name: dict[str, np.ndarray],
    atom_masks_by_name: dict[str, np.ndarray],
    n_subsample: int = 500,
    seed: int = 42,
    dashboard_dir: Path | None = None,
    model_name: str = "",
) -> tuple[float, float, float, float, int]:
    """
    Spearman ρ and Pearson r between pairwise cosine distances in embedding
    space and pairwise isodiscrepancy indices (IDI) at the instance level.

    For each pair of individual base-pair instances (i, j) drawn from a random
    subsample, this function computes:
      - cosine distance between their embeddings
      - IDI between their actual 3D structures via ``compute_isodiscrepancy_index``

    Both Spearman and Pearson correlations between these two arrays are returned.
    A positive correlation indicates that geometrically more dissimilar pairs
    (higher IDI) are encoded further apart in latent space.

    When *dashboard_dir* is given, a publication-ready scatter plot is saved to
    ``dashboard_dir / "idi_vs_cosine_distance.png"``.

    Returns
    -------
    (spearman_rho, spearman_pval, pearson_r, pearson_pval, n_pairs)
    Returns ``(nan, nan, nan, nan, 0)`` if IDI computation is not yet implemented
    or if too few valid pairs are available.
    """
    # Collect all (pair_name, embedding) entries
    all_names: list[str] = []
    all_embs: list[np.ndarray] = []
    for emb_dict in embeddings_by_rna.values():
        for pair_name, emb_tensor in emb_dict.items():
            if pair_name in coords_by_name:
                all_names.append(pair_name)
                all_embs.append(emb_tensor.cpu().numpy().flatten())

    if len(all_embs) < 10:
        return float("nan"), float("nan"), float("nan"), float("nan"), 0

    # Subsample uniformly
    rng = np.random.default_rng(seed)
    n   = min(len(all_embs), n_subsample)
    idx = rng.choice(len(all_embs), size=n, replace=False)
    sub_names = [all_names[i] for i in idx]
    sub_embs  = np.stack([all_embs[i] for i in idx])   # (N, D)

    # Cosine distance matrix (vectorised)
    norms        = np.linalg.norm(sub_embs, axis=1, keepdims=True)
    normed       = sub_embs / np.where(norms > 0, norms, 1.0)
    cos_dist_mat = 1.0 - normed @ normed.T              # (N, N)

    # Per-pair IDI — upper triangle only
    ii, jj = np.triu_indices(n, k=1)
    emb_distances: list[float] = []
    idi_distances: list[float] = []
    for a, b in zip(ii, jj):
        name_a, name_b = sub_names[a], sub_names[b]
        isodisc = compute_isodiscrepancy_index(
            coords_by_name[name_a],
            atom_masks_by_name[name_a],
            coords_by_name[name_b],
            atom_masks_by_name[name_b],
        )
        emb_distances.append(float(cos_dist_mat[a, b]))
        idi_distances.append(float(isodisc))

    emb_arr = np.array(emb_distances)
    idi_arr = np.array(idi_distances)
    valid   = np.isfinite(emb_arr) & np.isfinite(idi_arr)

    if valid.sum() < 3:
        return float("nan"), float("nan"), float("nan"), float("nan"), 0

    sp_rho, sp_pval = spearmanr(emb_arr[valid], idi_arr[valid])
    pe_r,   pe_pval = pearsonr(emb_arr[valid], idi_arr[valid])

    if dashboard_dir is not None:
        _save_idi_scatter(
            emb_arr[valid], idi_arr[valid],
            float(sp_rho), float(sp_pval),
            float(pe_r),   float(pe_pval),
            dashboard_dir, model_name, seed,
        )

    return float(sp_rho), float(sp_pval), float(pe_r), float(pe_pval), int(valid.sum())


def _save_idi_scatter(
    emb_distances: np.ndarray,
    idi_distances: np.ndarray,
    sp_rho: float,
    sp_pval: float,
    pe_r: float,
    pe_pval: float,
    dashboard_dir: Path,
    model_name: str,
    seed: int = 42,
) -> None:
    """Save a publication-ready scatter plot of IDI vs. cosine distance.

    All valid pairs are used for statistics; a random subsample of up to
    *_SCATTER_DISPLAY_N* pairs is shown as scatter points, coloured by local
    point density so crowded regions remain interpretable.
    """
    import matplotlib.pyplot as plt
    from scipy.stats import gaussian_kde

    _SCATTER_DISPLAY_N = 2500

    n_total = len(emb_distances)
    rng = np.random.default_rng(seed)
    n_display = min(n_total, _SCATTER_DISPLAY_N)
    disp_idx  = rng.choice(n_total, size=n_display, replace=False)
    emb_plot  = emb_distances[disp_idx]
    idi_plot  = idi_distances[disp_idx]

    # Density-colour the display points (KDE on displayed subset)
    try:
        xy      = np.vstack([emb_plot, idi_plot])
        density = gaussian_kde(xy)(xy)
        order   = density.argsort()
        point_colors = density[order]
    except Exception:
        order        = np.arange(n_display)
        point_colors = np.ones(n_display)

    # ── Figure ────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 5.5))

    sc = ax.scatter(
        emb_plot[order], idi_plot[order],
        c=point_colors, cmap="viridis",
        s=7, alpha=0.55, linewidths=0, rasterized=True,
        zorder=2,
    )
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Local point density", fontsize=10)
    cbar.ax.tick_params(labelsize=9)

    # Linear fit on all valid pairs
    m, b    = np.polyfit(emb_distances, idi_distances, 1)
    x_range = np.linspace(emb_distances.min(), emb_distances.max(), 300)
    ax.plot(
        x_range, m * x_range + b,
        color="#d62728", linewidth=2, label="Linear fit", zorder=3,
    )

    # Stats annotation
    def _pstr(p: float) -> str:
        return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"

    stats_text = (
        f"Spearman ρ = {sp_rho:.3f}  ({_pstr(sp_pval)})\n"
        f"Pearson  r = {pe_r:.3f}  ({_pstr(pe_pval)})\n"
        f"n = {n_total:,} pairs  ({int(n_total ** 0.5 * 2 ** 0.5):.0f} instances)"
    )
    ax.text(
        0.97, 0.05, stats_text,
        transform=ax.transAxes,
        ha="right", va="bottom", fontsize=10,
        bbox=dict(
            boxstyle="round,pad=0.4",
            facecolor="white", alpha=0.88, edgecolor="#bbbbbb",
        ),
        zorder=4,
    )

    ax.set_xlabel("Cosine distance (embedding space)", fontsize=13)
    ax.set_ylabel("Isodiscrepancy Index (Å)", fontsize=13)
    title = f"IDI vs. Embedding Distance"
    if model_name:
        title += f" — {model_name}"
    ax.set_title(title, fontsize=14, fontweight="bold", pad=10)
    ax.tick_params(labelsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=10, loc="upper left", framealpha=0.85)

    if n_display < n_total:
        ax.text(
            0.97, 0.97,
            f"Showing {n_display:,} of {n_total:,} pairs",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=8, color="#666666",
        )

    plt.tight_layout()
    out_path = dashboard_dir / "idi_vs_cosine_distance.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Dashboard] IDI vs cosine distance scatter → {out_path}")
