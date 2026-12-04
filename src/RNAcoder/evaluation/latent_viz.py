"""UMAP sample selection and UMAP dashboard rendering.

Wraps the standalone scripts in ``latent_space_analysis/`` (loaded via
``_load_module`` since that folder is not an installable package) to select
a fixed, model-independent sample list and render static + interactive UMAPs.
"""

from __future__ import annotations

import importlib.util
from collections import defaultdict
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_module(script_path: Path):
    """Load a Python script as a module via importlib."""
    spec   = importlib.util.spec_from_file_location(script_path.stem, script_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _select_umap_samples(
    all_names: list[str],
    sampling_index_path: Path,
    mode: str,
    plot_cap: int = 300,
    seed: int = 42,
) -> list[str]:
    """
    Deterministically select the fixed list of samples to display on the
    interactive UMAP.

    Replicates the stratified subsampling from
    ``visualize_latent_space_interactive.run_interactive`` (up to *plot_cap*
    samples per primary-criterion class, using the same fixed seed=42).
    The result is model-independent given the same *all_names* ordering and
    *sampling_index_path*, so the list can be computed before running the
    decoder and saved to disk as a stable reference.

    For ``mode == "residues"``, samples are re-stratified by nucleotide type
    with a water-filled per-class cap (via ``vls.water_filling_caps`` /
    ``vls.subsample_for_plot``), mirroring
    ``visualize_latent_space[_interactive].py``: rare modified-residue
    families are kept in full, common ones are capped, and standard bases
    (A/U/C/G) are capped hardest of all — while the total sample-list size
    stays the same as the plain per-class cap on the primary criterion would
    have produced.
    """
    vls = _load_module(
        _REPO_ROOT / "latent_space_analysis" / "visualize_latent_space.py"
    )
    color_by_options  = vls.COLOR_BY_PER_MODE.get(mode, ["lw"])
    primary_criterion = color_by_options[0]
    labels = vls.load_labels_by(sampling_index_path, primary_criterion)

    fam_arr = np.array([labels.get(n, "unknown") for n in all_names])

    selection_key = None
    selection_caps = None
    if mode == "residues":
        nt_type_map = vls.load_labels_by(sampling_index_path, "nt_type")
        nt_type_labels = [nt_type_map.get(n, "unknown") for n in all_names]
        nt_type_counts: dict = defaultdict(int)
        for lbl in nt_type_labels:
            nt_type_counts[lbl] += 1
        fam_counts: dict = defaultdict(int)
        for f in fam_arr:
            fam_counts[f] += 1
        budget = sum(min(c, plot_cap) for c in fam_counts.values())
        selection_key = nt_type_labels
        selection_caps = vls.water_filling_caps(nt_type_counts, budget)

    # subsample_for_plot operates on a 2D "embedding" array and returns the
    # subsampled rows; feed it row indices as a dummy (N, 1) embedding so we
    # can recover which names were kept.
    idx_as_2d = np.arange(len(all_names)).reshape(-1, 1)
    kept_idx_2d, _ = vls.subsample_for_plot(
        idx_as_2d, fam_arr.tolist(), plot_cap, seed,
        selection_key=selection_key, selection_caps=selection_caps,
    )
    return [all_names[i] for i in kept_idx_2d[:, 0]]


def _run_all_umap_visualizations(
    embeddings_dir: Path,
    sampling_index_path: Path,
    dashboard_dir: Path,
    encoder_name: str,
    mode: str,
) -> None:
    """
    Fit UMAP once on the primary coloring criterion, then save one PNG per
    applicable criterion to avoid redundant UMAP refits.

    Criterion mapping per mode:
      base_pairs → lw (primary), nt_pair
      backbone   → nt_pair (primary), secondary_element
      residue    → nt_type (primary), secondary_element
    """
    vls = _load_module(_REPO_ROOT / "latent_space_analysis" / "visualize_latent_space.py")

    color_by_options = vls.COLOR_BY_PER_MODE.get(mode, ["lw"])
    _base_palettes   = {
        "lw":                vls.LW_PALETTE,
        "nt_pair":           vls.NT_PAIR_PALETTE,
        "nt_type":           vls.NT_TYPE_PALETTE,
        "secondary_element": vls.SEC_ELEM_PALETTE,
    }

    names, matrix = vls.load_embeddings(embeddings_dir, mode)

    # Re-balance nucleotide-type composition (residues mode only): rare
    # modified-residue families are shown in full, common ones are capped,
    # and standard bases (A/U/C/G) are capped hardest of all, via water
    # filling — regardless of which criterion (secondary_element or nt_type)
    # is used for coloring. Mirrors visualize_latent_space.py's CLI pipeline.
    selection_key = None
    nt_type_counts: dict = {}
    if mode == "residues":
        nt_type_map = vls.load_labels_by(sampling_index_path, "nt_type")
        nt_type_labels = [nt_type_map.get(n, "unknown") for n in names]
        nt_type_counts = defaultdict(int)
        for lbl in nt_type_labels:
            nt_type_counts[lbl] += 1
        selection_key = nt_type_labels

    # Load primary criterion and fit UMAP
    primary_key     = color_by_options[0]
    primary_labels  = vls.load_labels_by(sampling_index_path, primary_key)
    primary_palette = vls.make_palette(set(primary_labels.values()),
                                        _base_palettes[primary_key])
    primary_families, _, _ = vls.assign_colors(names, primary_labels, primary_palette)

    freq: dict = defaultdict(int)
    for f in primary_families:
        freq[f] += 1
    vls.summarise(primary_families, freq,
                    label_order=vls.LW_FAMILIES if primary_key == "lw" else None,
                    title=f"{vls.COLOR_BY_LABELS[primary_key]} distribution")

    selection_caps_fit = None
    if mode == "residues":
        fit_budget = sum(min(c, 500) for c in freq.values())
        selection_caps_fit = vls.water_filling_caps(nt_type_counts, fit_budget)

    embedding_2d = vls.run_umap_balanced(
        matrix, primary_families,
        n_neighbors=100, min_dist=0.05, seed=42, balance_cap=500,
        selection_key=selection_key, selection_caps=selection_caps_fit,
    )
    # Plot for each criterion, reusing the same embedding
    for crit_key in color_by_options:
        crit_label  = vls.COLOR_BY_LABELS[crit_key]
        crit_labels = vls.load_labels_by(sampling_index_path, crit_key)
        if crit_key == "nt_pair":
            crit_labels = vls.filter_top_n_labels(crit_labels, top_n=vls._NT_PAIR_TOP_N)
        crit_palette = vls.make_palette(set(crit_labels.values()),
                                        _base_palettes[crit_key])
        families, colors, palette = vls.assign_colors(names, crit_labels, crit_palette)
        label_order = vls.LW_FAMILIES if crit_key == "lw" else None
        out_png = dashboard_dir / f"umap_{crit_key}.png"

        selection_caps_plot = None
        if mode == "residues":
            crit_freq: dict = defaultdict(int)
            for f in families:
                crit_freq[f] += 1
            plot_budget = sum(min(c, 300) for c in crit_freq.values())
            selection_caps_plot = vls.water_filling_caps(nt_type_counts, plot_budget)

        vls.plot(
            embedding_2d, families, colors, palette, out_png, encoder_name,
            balance_cap=500, plot_cap=300, seed=42,
            label_order=label_order, color_by_label=crit_label,
            mode=mode, selection_key=selection_key, selection_caps=selection_caps_plot,
        )
        print(f"[Dashboard] UMAP plot ({crit_label}) → {out_png}")


def _run_umap_interactive_visualization(
    embeddings_dir: Path,
    sampling_index_path: Path,
    output_path: Path,
    encoder_name: str,
    mode: str = "base_pairs",
    cif_dir: Path | None = None,
    umap_names: list[str] | None = None,
    num_workers: int = 4,
) -> None:
    """Generate interactive HTML UMAP from visualize_latent_space_interactive.py.

    The precomputed PDB → (title, RNA type) mapping produced by
    ``build_pdb_rna_type_mapping.py`` is loaded here (offline) and passed to the
    renderer so samples can be colored by RNA type and the info panel shows the
    PDB structure title + an RNA-type badge.
    """
    builder = _load_module(
        _REPO_ROOT / "latent_space_analysis" / "build_pdb_rna_type_mapping.py"
    )
    rna_type_map = builder.load_rna_type_mapping() or None

    vli = _load_module(
        _REPO_ROOT / "latent_space_analysis" / "visualize_latent_space_interactive.py"
    )
    vli.run_interactive(
        embeddings_dir      = embeddings_dir,
        sampling_index_path = sampling_index_path,
        output_path         = output_path,
        encoder_name        = encoder_name,
        mode                = mode,
        cif_dir             = cif_dir,
        n_neighbors         = 100,
        min_dist            = 0.05,
        seed                = 42,
        balance_cap         = 500,
        plot_cap            = 300,
        max_renders         = 20_000,
        num_workers         = num_workers,
        umap_names          = umap_names,
        rna_type_map        = rna_type_map,
        rna_type_palette    = builder.RNA_TYPE_PALETTE,
    )
