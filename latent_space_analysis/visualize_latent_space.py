"""
Visualize RNA base pair embeddings in latent space using UMAP,
colored by Leontis-Westhof (LW) family classification, nucleotide identity or secondary structure element.

Usage:
    python visualize_latent_space.py --embeddings_dir RNAcoder/src/embeddings/debug

Class-imbalance strategy
------------------------
cWW pairs are heavily over-represented in any non-redundant RNA dataset.
If UMAP is fit on the raw (imbalanced) data the manifold geometry is
dominated by cWW, and minority families are compressed into small, hard-to-
read blobs.
"""

import argparse
import json
import sys
from pathlib import Path
from collections import defaultdict

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from umap import UMAP

from RNAcoder.constants.atom_types import MODIFIED_RESIDUE_NAMES


# ── Leontis-Westhof family colour palette ─────────────────────────────────────
LW_FAMILIES = [
    "cWW", "tWW",
    "cWH", "tWH", "cHW", "tHW",
    "cWS", "tWS", "cSW", "tSW",
    "cHS", "tHS", "cSH", "tSH",
    "cHH", "tHH",
    "cSS", "tSS",
]

_LW_COLORS = [
    "#e6194b", "#ff8080",   # cWW / tWW  — reds
    "#f58231", "#ffc080",   # cWH / tWH  — oranges
    "#c07000", "#ffe680",   # cHW / tHW  — golds
    "#3cb44b", "#a0e0a0",   # cWS / tWS  — greens
    "#006030", "#80c080",   # cSW / tSW  — dark greens
    "#4363d8", "#80a0ff",   # cHS / tHS  — blues
    "#000075", "#6060c0",   # cSH / tSH  — navy/purples
    "#911eb4", "#d080e0",   # cHH / tHH  — purples
    "#800000", "#c06060",   # cSS / tSS  — dark reds
]

LW_PALETTE: dict[str, str] = dict(zip(LW_FAMILIES, _LW_COLORS))
LW_PALETTE["unknown"] = "#cccccc"

# ── Per-nucleotide-type palette ────────────────────────────────────────────────
# Standard bases get vivid colours; modified variants get softer shades of the
# same hue family so the grouping remains legible.
NT_TYPE_PALETTE: dict[str, str] = {
    # Standard
    "A": "#e6194b", "G": "#4363d8", "U": "#3cb44b", "C": "#f58231",
    # A-family (methylated adenosines)
    "1MA": "#ff8080", "2MA": "#ff6060", "MA6": "#c03030", "A2M": "#e04040",
    # G-family
    "1MG": "#80a0ff", "2MG": "#6080e0", "7MG": "#2040b0", "G7M": "#5070c0", "OMG": "#90b0ff",
    # U-family
    "2MU": "#a0e0a0", "4SU": "#60c060", "5MU": "#40a040", "H2U": "#80d080",
    "OMU": "#b0f0b0", "PSU": "#50b050",
    # C-family
    "5MC": "#ffc080", "OMC": "#e0a060",
    # Other
    "I": "#911eb4",   # inosine
    "6MZ": "#d080e0",
    "unknown": "#cccccc",
}

# ── Nucleotide-pair palette (left_nt_type • right_nt_type) ────────────────────
# Watson-Crick and wobble pairs are most common; the rest are treated as "other".
NT_PAIR_PALETTE: dict[str, str] = {
    # Watson-Crick
    "G • C": "#e6194b", "C • G": "#ff8080",
    "A • U": "#3cb44b", "U • A": "#a0e0a0",
    # Wobble
    "G • U": "#f58231", "U • G": "#ffc080",
    # Purine–purine
    "A • A": "#4363d8", "G • G": "#6080e0", "A • G": "#000075", "G • A": "#2060c0",
    # Pyrimidine–pyrimidine
    "C • C": "#911eb4", "U • U": "#d080e0", "C • U": "#800000", "U • C": "#c06060",
    # Purine–pyrimidine (non-WC)
    "A • C": "#c07000", "C • A": "#ffe680",
    "other":   "#999999",
    "unknown": "#cccccc",
}

# ── Secondary-structure element palette ───────────────────────────────────────
SEC_ELEM_PALETTE: dict[str, str] = {
    "stem":       "#4363d8",
    "hairpin":    "#e6194b",
    "internal":   "#3cb44b",
    "loop":       "#3cb44b",
    "multiloop":  "#f58231",
    "junction":   "#17becf",
    "external":   "#911eb4",
    "pseudoknot": "#ff8080",
    "unknown":    "#cccccc",
}

# ── Criteria registry ─────────────────────────────────────────────────────────
COLOR_BY_PER_MODE: dict[str, list[str]] = {
    "base_pairs": ["lw", "nt_pair"],
    "backbone":   ["secondary_element", "nt_pair"],
    "residues":   ["secondary_element", "nt_type"],
}

COLOR_BY_LABELS: dict[str, str] = {
    "lw":                "LW Family",
    "nt_pair":           "Nucleotide Pair",
    "nt_type":           "Residue Type",
    "secondary_element": "Secondary Structure",
}

# ── Per-mode entity name (used in the plot title) ─────────────────────────────
MODE_ENTITY_LABEL: dict[str, str] = {
    "base_pairs": "base-pair",
    "backbone":   "backbone",
    "residues":   "nucleotide",
}


def _auto_color(label: str) -> str:
    """Deterministic colour from a string hash (HSV with fixed S/V)."""
    import colorsys
    h = abs(hash(label)) % 360 / 360.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.70, 0.82)
    return "#{:02x}{:02x}{:02x}".format(int(r * 255), int(g * 255), int(b * 255))


def make_palette(labels: set[str], base_palette: dict[str, str]) -> dict[str, str]:
    """
    Return a palette dict covering every string in *labels*.
    Values already in *base_palette* keep their colour; unlisted values
    receive a deterministic auto-colour so the palette is always complete.
    """
    palette = dict(base_palette)
    for label in sorted(l for l in labels if l is not None):
        if label not in palette:
            palette[label] = _auto_color(label)
    if "unknown" not in palette:
        palette["unknown"] = "#cccccc"
    return palette


_NT_PAIR_TOP_N = 20


def filter_top_n_labels(
    labels: dict[str, str],
    top_n: int = _NT_PAIR_TOP_N,
) -> dict[str, str]:
    """Keep only the top_n most frequent labels; remap the rest to 'other'."""
    freq: dict[str, int] = defaultdict(int)
    for v in labels.values():
        if v != "unknown":
            freq[v] += 1
    top = {lbl for lbl, _ in sorted(freq.items(), key=lambda x: -x[1])[:top_n]}
    return {name: (lbl if (lbl in top or lbl == "unknown") else "other")
            for name, lbl in labels.items()}


def load_labels_by(
    sampling_index_path: Path,
    color_by: str,
) -> dict[str, str]:
    """
    Load per-sample string labels for the requested coloring criterion.

    color_by values:
      'lw'                LW family          (base_pairs)
      'nt_pair'           left+right nt type (base_pairs / backbone)
      'nt_type'           nucleotide type    (residue)
      'secondary_element' secondary struct.  (backbone / residue)
    """
    if not sampling_index_path.exists():
        sys.exit(f"[ERROR] sampling_index.json not found at {sampling_index_path}")
    with open(sampling_index_path) as f:
        index: dict = json.load(f)

    labels: dict[str, str] = {}
    for name, meta in index.items():
        if color_by == "lw":
            labels[name] = meta.get("LW", "unknown")
        elif color_by == "nt_pair":
            left  = meta.get("left_nt_type",  "")
            right = meta.get("right_nt_type", "")
            pair  = f"{left} • {right}" if left and right else ""
            labels[name] = pair if pair else "unknown"
        elif color_by == "nt_type":
            labels[name] = meta.get("nt_type", "unknown")
        elif color_by == "secondary_element":
            for key in ("secondary_element", "context"):
                val = meta.get(key)
                if val is not None:
                    labels[name] = val
                    break
            else:
                labels[name] = "unknown"
        else:
            raise ValueError(f"Unknown color_by: {color_by!r}. "
                             f"Choose from: {list(COLOR_BY_LABELS)}")
    return labels


def load_embeddings(embeddings_dir: Path, mode: str = "base_pairs") -> tuple[list[str], np.ndarray]:
    """
    Walk embeddings_dir/<rna_id>/<mode>.pt and collect all
    (sample_name, embedding_tensor) pairs.
    """
    names: list[str] = []
    vectors: list[np.ndarray] = []

    rna_dirs = sorted(p for p in embeddings_dir.iterdir() if p.is_dir())
    if not rna_dirs:
        sys.exit(f"[ERROR] No RNA sub-folders found in {embeddings_dir}")

    for rna_dir in rna_dirs:
        emb_file = rna_dir / f"{mode}.pt"
        if not emb_file.exists():
            print(f"  [WARN] {emb_file} not found – skipping {rna_dir.name}")
            continue

        data: dict = torch.load(emb_file, map_location="cpu")
        for sample_name, tensor in data.items():
            names.append(sample_name)
            vec = tensor.detach().cpu().numpy().flatten()
            vectors.append(vec)

    if not vectors:
        sys.exit("[ERROR] No embeddings loaded – check the embeddings directory.")

    matrix = np.stack(vectors, axis=0)
    print(f"[INFO] Loaded {len(names)} samples ({mode}) from {len(rna_dirs)} RNA(s).")
    print(f"[INFO] Embedding dimensionality: {matrix.shape[1]}")
    return names, matrix


def load_lw_labels(sampling_index_path: Path) -> dict[str, str]:
    """Load Leontis-Westhof family labels from sampling_index.json."""
    if not sampling_index_path.exists():
        sys.exit(f"[ERROR] sampling_index.json not found at {sampling_index_path}")
    with open(sampling_index_path) as f:
        index: dict = json.load(f)
    return {bp: entry.get("LW", "unknown") for bp, entry in index.items()}


def assign_colors(
    names: list[str],
    label_map: dict[str, str],
    palette: dict[str, str] | None = None,
) -> tuple[list[str], list[str], dict[str, str]]:
    """
    For every sample return its label string and hex colour.

    *palette* defaults to LW_PALETTE (backward-compatible).  Pass a
    palette built by :func:`make_palette` for non-LW criteria.
    """
    _palette = palette if palette is not None else LW_PALETTE
    families: list[str] = []
    colors:   list[str] = []

    for name in names:
        label = label_map.get(name, "unknown")
        if label not in _palette:
            label = "unknown"
        families.append(label)
        colors.append(_palette.get(label, "#cccccc"))

    return families, colors, _palette


# ── Balanced subsampling ───────────────────────────────────────────────────────

def water_filling_caps(counts: dict[str, int], budget: int) -> dict[str, int]:
    """
    Allocate a fixed total *budget* across classes as evenly as possible.

    Classes smaller than the resulting "water level" keep every one of their
    samples; classes at or above the water level are all capped at that same
    level, so the sum of allocations matches *budget* as closely as an
    integer solution allows.

    Used to re-balance residue-type composition (e.g. nucleotide type) within
    a fixed display/fit budget: small modified-residue families are shown in
    full, common modified families are capped, and standard bases (by far
    the largest classes) end up capped hardest of all — without growing the
    total number of points shown.
    """
    items = sorted(counts.items(), key=lambda kv: kv[1])
    n = len(items)
    caps: dict[str, int] = {}
    remaining_budget = budget
    remaining_n = n
    for i, (name, cnt) in enumerate(items):
        if remaining_n == 0:
            caps[name] = 0
            continue
        share = remaining_budget / remaining_n
        if cnt <= share:
            caps[name] = cnt
            remaining_budget -= cnt
            remaining_n -= 1
        else:
            waterline = max(1, round(share))
            for name2, cnt2 in items[i:]:
                caps[name2] = min(cnt2, waterline)
            break
    return caps


def balanced_subsample(
    matrix: np.ndarray,
    families: list[str],
    cap: int,
    seed: int,
    selection_key: list[str] | None = None,
    selection_caps: dict[str, int] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """
    Return a class-balanced subsample of `matrix`.

    For each present class at most `cap` rows are drawn (without replacement
    when the class has >= cap members — so every class is represented by
    exactly min(n_class, cap) points).

    This is the standard "stratified undersampling of the majority class"
    recommended for UMAP when labels are available [UMAP docs; densMAP paper].

    *selection_key* / *selection_caps*, when given, stratify and cap rows by
    *selection_key* (e.g. nucleotide type, typically with per-class caps from
    `water_filling_caps`) instead of by *families* — used to re-balance
    residue-type composition in residue mode independent of whichever
    criterion *families* represents. `families` is still returned unchanged
    (only used for coloring) for the selected rows.
    """
    family_arr = np.array(families)
    group_arr = np.array(selection_key) if selection_key is not None else family_arr
    unique_groups = np.unique(group_arr)

    sub_idx: list[int] = []
    rng = np.random.default_rng(seed)

    for grp in unique_groups:
        idx = np.where(group_arr == grp)[0]
        n = min(len(idx), selection_caps.get(grp, cap) if selection_caps is not None else cap)
        if n == 0:
            continue
        chosen = rng.choice(idx, size=n, replace=False)
        sub_idx.extend(chosen.tolist())

    sub_idx_arr = np.array(sub_idx)
    if selection_caps is not None:
        print(
            f"[INFO] Balanced subsample: {len(sub_idx_arr)} points "
            f"({len(unique_groups)} classes present, water-filled per-class caps)."
        )
    else:
        print(
            f"[INFO] Balanced subsample: {len(sub_idx_arr)} points "
            f"(cap={cap} per class, {len(unique_groups)} classes present)."
        )
    return matrix[sub_idx_arr], family_arr[sub_idx_arr].tolist()


def run_umap_balanced(
    matrix: np.ndarray,
    families: list[str],
    n_neighbors: int,
    min_dist: float,
    seed: int,
    balance_cap: int,
    selection_key: list[str] | None = None,
    selection_caps: dict[str, int] | None = None,
) -> np.ndarray:
    """
    Two-stage balanced UMAP:
      1. Fit on a class-balanced stratified subsample.
      2. Transform the full dataset into the learned space.

    This prevents the majority class (cWW) from dominating the manifold
    geometry while still showing every point in the final plot.

    *selection_key* / *selection_caps* re-balance by a different key (e.g.
    nucleotide type) than *families* — see `balanced_subsample`.
    """
    sub_matrix, sub_families = balanced_subsample(
        matrix, families, cap=balance_cap, seed=seed,
        selection_key=selection_key, selection_caps=selection_caps,
    )

    print(
        f"[INFO] Fitting UMAP on balanced subsample "
        f"(n={len(sub_matrix)}, n_neighbors={n_neighbors}, min_dist={min_dist}) …"
    )
    reducer = UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=seed,
        verbose=False,
    )
    reducer.fit(sub_matrix)
    print("[INFO] UMAP fit done. Transforming full dataset …")
    embedding_2d = reducer.transform(matrix)
    print("[INFO] Transform done.")
    return embedding_2d


def _marker_sizes(families: list[str], freq: dict[str, int]) -> np.ndarray:
    """
    Return per-point marker sizes that scale inversely with class frequency.

    Rare families get larger markers so they remain visible even when their
    cluster is small. Size is clamped to [s_min, s_max].
    """
    s_min, s_max = 8, 80
    total = len(families)
    sizes = np.empty(len(families))
    for i, fam in enumerate(families):
        n = freq[fam]
        # inverse-frequency: minority gets larger markers
        raw = total / n
        # log-scale and clamp
        sizes[i] = np.clip(s_min + np.log1p(raw) * 4, s_min, s_max)
    return sizes


def subsample_for_plot(
    embedding_2d: np.ndarray,
    families: list[str],
    plot_cap: int,
    seed: int,
    selection_key: list[str] | None = None,
    selection_caps: dict[str, int] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Subsample at most `plot_cap` points per class for display.

    *selection_key* / *selection_caps*, when given, stratify and cap rows by
    *selection_key* (e.g. nucleotide type) instead of by *families* — see
    `balanced_subsample`.
    """
    family_arr = np.array(families)
    group_arr = np.array(selection_key) if selection_key is not None else family_arr
    rng = np.random.default_rng(seed)
    keep: list[int] = []
    for grp in np.unique(group_arr):
        idx = np.where(group_arr == grp)[0]
        n = min(len(idx), selection_caps.get(grp, plot_cap) if selection_caps is not None else plot_cap)
        if n == 0:
            continue
        keep.extend(rng.choice(idx, size=n, replace=False).tolist())
    keep_arr = np.array(keep)
    if selection_caps is not None:
        print(f"[INFO] Plot subsample: {len(keep_arr)} points (water-filled per-class caps).")
    else:
        print(f"[INFO] Plot subsample: {len(keep_arr)} points (cap={plot_cap} per class).")
    return embedding_2d[keep_arr], family_arr[keep_arr].tolist()


def plot(
    embedding_2d: np.ndarray,
    families: list[str],
    colors: list[str],
    palette: dict[str, str],
    output_path: Path,
    encoder_name: str,
    balance_cap: int,
    plot_cap: int,
    seed: int,
    *,
    label_order: list[str] | None = None,
    color_by_label: str = "LW family",
    mode: str = "base_pairs",
    selection_key: list[str] | None = None,
    selection_caps: dict[str, int] | None = None,
) -> None:
    """Scatter-plot UMAP projection coloured by the chosen criterion.

    *label_order* controls the drawing and legend order.  Defaults to
    LW_FAMILIES for backward compatibility when coloring by LW family.
    *color_by_label* is used as the legend title and plot subtitle.
    *mode* selects the entity name ("base-pair" / "backbone" / "nucleotide")
    shown in the plot title.
    *selection_key* / *selection_caps* re-balance the plot-cap subsampling by
    a different key (e.g. nucleotide type) than *families* — see
    `subsample_for_plot`.
    """
    freq: dict[str, int] = defaultdict(int)
    for f in families:
        freq[f] += 1

    if plot_cap > 0:
        embedding_2d, families = subsample_for_plot(
            embedding_2d, families, plot_cap, seed,
            selection_key=selection_key, selection_caps=selection_caps,
        )

    sizes = _marker_sizes(families, freq)

    fig, ax = plt.subplots(figsize=(11, 8))
    family_arr = np.array(families)

    # Use provided order, or LW_FAMILIES for LW mode, or sorted unique values.
    if label_order is None:
        label_order = LW_FAMILIES if color_by_label == "LW family" else sorted(freq)

    for fam in label_order:
        if fam == "unknown" or freq.get(fam, 0) == 0:
            continue
        mask = family_arr == fam
        ax.scatter(
            embedding_2d[mask, 0],
            embedding_2d[mask, 1],
            c=palette.get(fam, "#cccccc"),
            s=sizes[mask],
            alpha=0.35,
            linewidths=0,
            rasterized=True,
            zorder=2,
        )

    if freq.get("unknown", 0) > 0:
        mask = family_arr == "unknown"
        ax.scatter(
            embedding_2d[mask, 0],
            embedding_2d[mask, 1],
            c=palette.get("unknown", "#cccccc"),
            s=sizes[mask],
            alpha=0.25,
            linewidths=0,
            rasterized=True,
            zorder=1,
        )

    shown = len(families)
    entity_label = MODE_ENTITY_LABEL.get(mode, "base-pair")
    ax.set_title(
        f"UMAP of {entity_label} embeddings — {encoder_name}\n"
        f"coloured by {color_by_label}  "
        f"[balanced fit: ≤{balance_cap} per class, {shown} points shown"
        + (f" (≤{plot_cap}/class)]" if plot_cap > 0 else "]"),
        fontsize=12,
    )
    ax.set_xlabel("UMAP 1", fontsize=11)
    ax.set_ylabel("UMAP 2", fontsize=11)
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)

    legend_handles = []
    for fam in label_order:
        n = freq.get(fam, 0)
        if n > 0:
            legend_handles.append(
                mpatches.Patch(facecolor=palette.get(fam, "#cccccc"), edgecolor="none",
                               linewidth=0.5, label=f"{fam}  (n={n})")
            )
        elif color_by_label == "LW family":
            # show absent LW families as greyed-out entries (preserve original look)
            legend_handles.append(
                mpatches.Patch(facecolor="#e8e8e8", edgecolor="#bbbbbb",
                               linewidth=0.5, label=f"{fam}  —")
            )
    if freq.get("unknown", 0) > 0:
        legend_handles.append(
            mpatches.Patch(facecolor=palette.get("unknown", "#cccccc"), edgecolor="none",
                           label=f"unknown  (n={freq['unknown']})")
        )

    ax.legend(
        handles=legend_handles,
        title=color_by_label,
        title_fontsize=9,
        fontsize=8,
        loc="upper left",
        bbox_to_anchor=(1.01, 1),
        borderaxespad=0,
        framealpha=0.85,
        ncol=1,
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"[INFO] Plot saved to {output_path}")
    plt.show()


def summarise(
    families: list[str],
    freq: dict,
    label_order: list[str] | None = None,
    title: str = "LW family distribution",
) -> None:
    """Print a distribution table.  Defaults to canonical LW order."""
    print(f"\n── {title} ──────────────────────")
    total = len(families)
    if label_order is None:
        label_order = LW_FAMILIES
    ordered = [(fam, freq.get(fam, 0)) for fam in label_order]
    # Append any labels not in the preset order
    covered = set(label_order)
    for fam, cnt in sorted(freq.items(), key=lambda x: -x[1]):
        if fam not in covered and fam != "unknown":
            ordered.append((fam, cnt))
    if freq.get("unknown", 0):
        ordered.append(("unknown", freq["unknown"]))
    for fam, cnt in ordered:
        if cnt == 0:
            continue
        bar = "█" * min(40, int(40 * cnt / total))
        print(f"  {fam:12s}  {cnt:5d} ({100*cnt/total:5.1f}%)  {bar}")
    print(f"  {'TOTAL':12s}  {total:5d}")
    print("────────────────────────────────────────────────\n")


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="UMAP visualisation of RNA latent space coloured by a chosen criterion."
    )
    parser.add_argument(
        "--embeddings_dir", type=Path, required=True,
        help="Path to the encoder embeddings folder.",
    )
    parser.add_argument(
        "--sampling_index", type=Path, default=None,
        help="Path to sampling_index.json.",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Where to save the PNG plot (default: <embeddings_dir>/umap_<color_by>.png).",
    )
    parser.add_argument(
        "--mode", type=str, default="base_pairs",
        choices=list(COLOR_BY_PER_MODE),
        help="Dataset mode — determines which --color_by options are available "
             "(default: base_pairs).",
    )
    parser.add_argument(
        "--color_by", type=str, default=None,
        choices=list(COLOR_BY_LABELS),
        help="Coloring criterion. Defaults to 'lw' for base_pairs, 'nt_pair' for "
             "backbone, 'nt_type' for residue.",
    )
    parser.add_argument("--n_neighbors",  type=int,   default=100)
    parser.add_argument("--min_dist",     type=float, default=0.05)
    parser.add_argument("--seed",         type=int,   default=42)
    parser.add_argument(
        "--balance_cap", type=int, default=500,
        help="Maximum number of samples per class used to FIT the UMAP manifold "
             "(default: 500). Set to 0 to disable balancing.",
    )
    parser.add_argument(
        "--plot_cap", type=int, default=300,
        help="Maximum number of points per class shown in the scatter plot "
             "(default: 300). Set to 0 to show all points.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    embeddings_dir: Path = args.embeddings_dir.resolve()
    if not embeddings_dir.is_dir():
        sys.exit(f"[ERROR] embeddings_dir does not exist: {embeddings_dir}")

    # ── Determine coloring criterion ──────────────────────────────────────────
    color_by = args.color_by or COLOR_BY_PER_MODE[args.mode][0]
    if color_by not in COLOR_BY_PER_MODE[args.mode]:
        sys.exit(
            f"[ERROR] --color_by '{color_by}' is not available for mode '{args.mode}'. "
            f"Available: {COLOR_BY_PER_MODE[args.mode]}"
        )
    color_by_label = COLOR_BY_LABELS[color_by]

    if args.sampling_index is not None:
        sampling_index_path = args.sampling_index.resolve()
    else:
        script_dir = Path(__file__).resolve().parent
        sampling_index_path = (
            script_dir.parent / "data/base_pairs_dataset_nr_5A/sampling_index.json"
        )
        if not sampling_index_path.exists():
            sampling_index_path = Path(
                "data/base_pairs_dataset_nr_5A/sampling_index.json"
            ).resolve()

    output_path: Path = args.output or (embeddings_dir / f"umap_{color_by}.png")
    encoder_name = embeddings_dir.name

    # ── Build palette for the chosen criterion ────────────────────────────────
    _BASE_PALETTES = {
        "lw":                LW_PALETTE,
        "nt_pair":           NT_PAIR_PALETTE,
        "nt_type":           NT_TYPE_PALETTE,
        "secondary_element": SEC_ELEM_PALETTE,
    }

    # ── Pipeline ──────────────────────────────────────────────────────────────
    names, matrix = load_embeddings(embeddings_dir, mode=args.mode)
    label_map     = load_labels_by(sampling_index_path, color_by)
    if color_by == "nt_pair":
        label_map = filter_top_n_labels(label_map, top_n=_NT_PAIR_TOP_N)
    palette       = make_palette(set(label_map.values()), _BASE_PALETTES[color_by])
    families, colors, palette = assign_colors(names, label_map, palette)

    freq: dict = defaultdict(int)
    for f in families:
        freq[f] += 1

    # Canonical order: LW_FAMILIES for lw, alphabetical otherwise
    label_order = LW_FAMILIES if color_by == "lw" else None
    summarise(families, freq, label_order=label_order, title=f"{color_by_label} distribution")

    # ── Re-balance nucleotide-type composition (residues mode only) ────────────
    # Standard bases (A/U/C/G) heavily outnumber modified residues, so a plain
    # per-class balance/subsample (especially when coloring by something else
    # than nt_type, e.g. secondary_element) dilutes modified residues to
    # near-invisibility. Re-stratify by nt_type with a water-filled per-class
    # cap instead: rare modified families are shown in full, common ones are
    # capped, and standard bases are capped hardest of all — while the total
    # number of points stays the same as the plain per-class cap would have
    # produced (budget = what the chosen color_by criterion would have
    # yielded on its own).
    selection_key: list[str] | None = None
    selection_caps_fit: dict[str, int] | None = None
    selection_caps_plot: dict[str, int] | None = None
    if args.mode == "residues":
        nt_type_map = load_labels_by(sampling_index_path, "nt_type")
        nt_type_labels = [nt_type_map.get(name, "unknown") for name in names]
        nt_type_counts: dict = defaultdict(int)
        for lbl in nt_type_labels:
            nt_type_counts[lbl] += 1
        selection_key = nt_type_labels

        n_modified_types = sum(1 for k in nt_type_counts if k in MODIFIED_RESIDUE_NAMES)
        if args.balance_cap > 0:
            fit_budget = sum(min(c, args.balance_cap) for c in freq.values())
            selection_caps_fit = water_filling_caps(nt_type_counts, fit_budget)
        if args.plot_cap > 0:
            plot_budget = sum(min(c, args.plot_cap) for c in freq.values())
            selection_caps_plot = water_filling_caps(nt_type_counts, plot_budget)
        print(
            f"[INFO] Residue mode: re-balancing {len(nt_type_counts)} nucleotide "
            f"types ({n_modified_types} modified) via water-filling — "
            f"fit budget={fit_budget if args.balance_cap > 0 else 'n/a'}, "
            f"plot budget={plot_budget if args.plot_cap > 0 else 'n/a'} "
            "(totals unchanged, redistributed toward modified residues)."
        )

    if args.balance_cap > 0:
        embedding_2d = run_umap_balanced(
            matrix, families,
            n_neighbors=args.n_neighbors,
            min_dist=args.min_dist,
            seed=args.seed,
            balance_cap=args.balance_cap,
            selection_key=selection_key,
            selection_caps=selection_caps_fit,
        )
    else:
        print(f"[INFO] Running UMAP unbalanced (balance_cap=0) …")
        reducer = UMAP(
            n_components=2,
            n_neighbors=args.n_neighbors,
            min_dist=args.min_dist,
            random_state=args.seed,
            verbose=False,
            metric="cosine",
        )
        embedding_2d = reducer.fit_transform(matrix)
        print("[INFO] UMAP done.")

    plot(
        embedding_2d, families, colors, palette, output_path, encoder_name,
        balance_cap=args.balance_cap, plot_cap=args.plot_cap, seed=args.seed,
        label_order=label_order, color_by_label=color_by_label,
        mode=args.mode, selection_key=selection_key, selection_caps=selection_caps_plot,
    )


if __name__ == "__main__":
    main()