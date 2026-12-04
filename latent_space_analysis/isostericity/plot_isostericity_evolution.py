"""
Plot distributions of cosine distances (RNAcoder) and isodiscrepancy indices (IDI)
for evolutionarily aligned ribosomal base pairs, inspired by Leontis & Westhof (2010).

Cosine distance (1 - cosine similarity) is plotted rather than cosine similarity so
that both metrics are apples-to-apples with IDI: lower values mean "more similar"
on both axes.

Panel A/E – all-vs-all: cosine distance and IDI, computed on the same randomly
            sampled ec×tt base-pair combinations across the whole PDB structure.
Panel B/F – aligned pairs only (same row, both embeddings present).
Panel C/G – aligned, different nucleotides (regardless of family).
Panel D/H – aligned, different family (regardless of nucleotides).

Kolmogorov-Smirnov statistics (each panel's distribution vs the all-vs-all
reference, panel A/E) are not drawn on the figure; they are written to a
separate JSON file next to the output figure (see --ks_out / make_figure's
ks_out_path).

Usage:
    python latent_space_analysis/isostericity/plot_isostericity_evolution.py \
        --model_name rnacoder_basepair_5A_dim64 \
        --embeddings_dir embeddings/ribosome_rnacoder_basepair_5A_dim64 \
        --dataset_dir data/ribosome_alignment_base_pairs
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import MaxNLocator
from scipy.stats import ks_2samp

from RNAcoder.constants import PDB_MAPPING, ribosome_alignment_pdb_ids
from RNAcoder.utils.isodiscrepancy import compute_isodiscrepancy_index
from RNAcoder.utils import graph_tensors_to_atom37_arrays

# ── colour palette ────────────────────────────────────────────────────────────
# Muted, desaturated pair (closer to typical camera-ready ICLR/NeurIPS figures
# than saturated web colours): slate blue vs. brick/terracotta red.
COSINE_COLOR = "#4B6C8C"   # slate blue for RNAcoder cosine distance
IDI_COLOR    = "#A8543D"   # muted terracotta for isodiscrepancy index
ALPHA        = 0.85
EDGE_COLOR   = "white"
EDGE_WIDTH   = 0.4

# Axes-fraction y where each panel's title (and its letter label) starts.
# Both are top-anchored at this same y, so the letter sits level with the
# title's first line whether the title is one or two lines long.
PANEL_TITLE_Y = 1.12

PANEL_LABELS_COSINE = ["A", "B", "C", "D"]
PANEL_LABELS_IDI    = ["E", "F", "G", "H"]

PANEL_TITLES_COSINE = [
    "Cosine distance\nall base pairs (ec × tt)",
    "Cosine distance\naligned base pairs",
    "Cosine distance\naligned, different\nnucleotides",
    "Cosine distance\naligned, different\nfamily",
]
PANEL_TITLES_IDI = [
    "IDI\nall base pairs (ec × tt)",
    "IDI\naligned base pairs",
    "IDI\naligned, different\nnucleotides",
    "IDI\naligned, different\nfamily",
]

# Fixed axis ranges — identical across all panels of each metric. Chosen to
# cover the large majority of the all-vs-all reference distribution (panels A
# and G) without compressing the tightly clustered aligned-subset panels:
# COSINE_XLIM (0.0, 0.5) covers ~99.5% of all-vs-all cosine distances, and
# IDI_XLIM (0.0, 15.0) covers ~97% of all-vs-all IDI values.
COSINE_XLIM = (0.0, 0.5)
IDI_XLIM    = (0.0, 15.0)

COSINE_BINS = np.linspace(COSINE_XLIM[0], COSINE_XLIM[1], 21)
IDI_BINS    = np.linspace(IDI_XLIM[0],    IDI_XLIM[1],    21)

# Number of ec×tt base-pair combinations to sample for the all-vs-all
# reference distribution (cosine distance and IDI, panel A). Set to None to
# use the full population.
ALL_VS_ALL_MAX_SAMPLE = 500_000

# Suffix of the pre-built per-base-pair .pt bundles in the ribosome dataset dir.
DATASET_BP_SUFFIX = "_threshold_5.0.pt"

# On-disk caches, loaded on every run once computed.
#
# IDI depends only on 3D geometry, never on RNAcoder embeddings, so the
# all-vs-all IDI sample and the IDI KS statistics are model-agnostic and safe
# to share across every encoder (see load_or_compute_all_vs_all_idi and
# load_or_compute_idi_ks).
#
# Cosine distance/similarity *does* depend on the encoder, so both the
# all-vs-all cosine sample and the aligned-pairs cosine_sim column are cached
# per model_name, in their own directories (see
# load_or_compute_all_vs_all_cosine and load_or_compute_aligned_cosine_sim).
ALL_VS_ALL_IDI_CACHE_PATH = Path(__file__).resolve().with_name("all_vs_all_idi.npz")
IDI_KS_CACHE_PATH = Path(__file__).resolve().with_name("idi_ks_stats.json")
ALL_VS_ALL_COSINE_CACHE_DIR = Path(__file__).resolve().with_name("all_vs_all_cosine_cache")
ALIGNED_COSINE_CACHE_DIR = Path(__file__).resolve().with_name("aligned_cosine_cache")


# ── data loading ──────────────────────────────────────────────────────────────

def load_all_csvs(alignments_dir: Path) -> pd.DataFrame:
    """Load and concatenate all processed alignment CSV files."""
    frames = []
    for csv_path in sorted(alignments_dir.glob("*_alignment_processed.csv")):
        df = pd.read_csv(csv_path, index_col=0)
        df["ribosome"] = csv_path.stem.replace("_alignment_processed", "")
        frames.append(df)
    if not frames:
        raise FileNotFoundError(
            f"No *_alignment_processed.csv files found in {alignments_dir}"
        )
    return pd.concat(frames, ignore_index=True)


def load_all_embeddings(embeddings_dir: Path) -> dict:
    """Load base_pairs.pt for every ribosome PDB id."""
    return {
        pdb_id: torch.load(embeddings_dir / pdb_id / "base_pairs.pt")
        for pdb_id in ribosome_alignment_pdb_ids
    }


# ── aligned pairs' cosine_sim (panels B/C/D) ─────────────────────────────────
# The alignments CSVs come with a pre-baked "cosine_sim" column (written once,
# for one specific encoder, by isostericity_evolution_experiment.py). That
# column must not be trusted as-is: it goes stale the moment a dashboard is
# generated for a different encoder. The functions below recompute it live
# from *this run's* embeddings_dict, mirroring the original script's logic,
# and cache the result per model_name so re-running the same model's
# dashboard doesn't redo the work.

def _get_embedding_for_row(row, organism: str, pdb_id: str, chain: str, pdbid_embeddings_dict: dict):
    """Look up the embedding for one row's {organism} residue pair in one
    (pdb_id, chain). Returns ``None`` if the nucleotide numbers are missing or
    the base-pair name isn't in *pdbid_embeddings_dict*."""
    if pd.isna(row[f"{organism}_nt1_nb"]) or pd.isna(row[f"{organism}_nt2_nb"]):
        return None
    try:
        nt1 = int(row[f"{organism}_nt1_nb"])
    except ValueError:  # nucleotide id reported as "{number}{letter}"
        nt1 = int(row[f"{organism}_nt1_nb"][:-1])
    try:
        nt2 = int(row[f"{organism}_nt2_nb"])
    except ValueError:
        nt2 = int(row[f"{organism}_nt2_nb"][:-1])

    base_pair_name = f"{pdb_id}.{chain}.{nt1}_{pdb_id}.{chain}.{nt2}"
    return pdbid_embeddings_dict.get(base_pair_name)


def compute_aligned_cosine_sim(df: pd.DataFrame, embeddings_dict: dict) -> np.ndarray:
    """Recompute the cosine_sim column for every row of *df*, from
    *embeddings_dict* (this run's encoder). Averages cosine similarity over
    every ec/tt chain combination in PDB_MAPPING, exactly as
    isostericity_evolution_experiment.py originally did offline."""
    values = np.full(len(df), np.nan)
    for pos, (_, row) in enumerate(df.iterrows()):
        mapping = PDB_MAPPING[row["ribosome"]]
        cosine_similarities = []
        tt_to_skip: set[tuple[str, str]] = set()
        for ec_pdb_id, ec_chains in mapping["ec"].items():
            for ec_chain in ec_chains:
                ec_embedding = _get_embedding_for_row(
                    row, "ec", ec_pdb_id, ec_chain, embeddings_dict.get(ec_pdb_id, {}))
                if ec_embedding is None:
                    continue
                for tt_pdb_id, tt_chains in mapping["tt"].items():
                    for tt_chain in tt_chains:
                        if (tt_pdb_id, tt_chain) in tt_to_skip:
                            continue
                        tt_embedding = _get_embedding_for_row(
                            row, "tt", tt_pdb_id, tt_chain, embeddings_dict.get(tt_pdb_id, {}))
                        if tt_embedding is None:
                            tt_to_skip.add((tt_pdb_id, tt_chain))
                            continue
                        cosine_similarities.append(
                            float(F.cosine_similarity(ec_embedding, tt_embedding, dim=0)))
        if cosine_similarities:
            values[pos] = float(np.mean(cosine_similarities))
    return values


def load_or_compute_aligned_cosine_sim(
    df: pd.DataFrame,
    embeddings_dict: dict,
    model_name: str,
    cache_dir: Path = ALIGNED_COSINE_CACHE_DIR,
    recompute: bool = False,
) -> np.ndarray:
    """Return the aligned-pairs cosine_sim array for *model_name*, loading it
    from ``cache_dir/{model_name}.npy`` when present and matching *df* in
    length; otherwise (not computed for this model yet, or only for a
    different model) recomputes it from *embeddings_dict* and writes the cache."""
    cache_path = cache_dir / f"{model_name}.npy"
    if cache_path.exists() and not recompute:
        cached = np.load(cache_path)
        if len(cached) == len(df):
            print(f"Loading cached aligned cosine_sim for model '{model_name}' from {cache_path}")
            return cached
        print(
            f"Cached aligned cosine_sim for '{model_name}' has a different row "
            "count than the current alignment CSVs — recomputing."
        )

    print(f"Computing aligned cosine_sim for model '{model_name}' …")
    values = compute_aligned_cosine_sim(df, embeddings_dict)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, values)
    print(f"Aligned cosine_sim computed and cached -> {cache_path}")
    return values


# ── all-vs-all reference distribution (panel A) ───────────────────────────────
# Cosine distance and IDI are computed on the same sampled ec×tt base-pair
# combinations, pooling every chain of the PDB structure (not only the
# rRNA-specific chains in PDB_MAPPING), so the two distributions describe the
# same population and are directly comparable.

def _collect_ribosome_bp_records(dataset_dir: Path, pdb_ids) -> dict:
    """Load ``{base_pair_name: (coords, atom_mask)}`` for every base-pair
    ``.pt`` bundle under ``dataset_dir/pdb_id``, for each ``pdb_id`` in
    ``pdb_ids``, pooling all chains together.

    ``base_pair_name`` is the bundle's filename with ``DATASET_BP_SUFFIX``
    stripped, which is the same string used as an ``embeddings.pt`` dict key.

    Bundles that already carry ``coords``/``atom_mask`` (atom37 format) are
    read directly; bundles that only carry the flat graph tensors
    (``pos_flat``, ``x_flat``, ``residue_membership``, ``residue_types``) are
    converted to atom37 arrays via ``graph_tensors_to_atom37_arrays``.
    """
    out = {}
    for pdb_id in pdb_ids:
        pdb_dir = dataset_dir / pdb_id
        if not pdb_dir.is_dir():
            continue
        for pt_path in sorted(pdb_dir.glob(f"*{DATASET_BP_SUFFIX}")):
            name = pt_path.name[: -len(DATASET_BP_SUFFIX)]
            d = torch.load(pt_path)
            if "coords" in d and "atom_mask" in d:
                coords, atom_mask = d["coords"].numpy(), d["atom_mask"].numpy()
            else:
                coords, atom_mask, _, _ = graph_tensors_to_atom37_arrays(
                    pos_flat=d["pos_flat"],
                    x_flat=d["x_flat"],
                    residue_membership=d["residue_membership"],
                    residue_types=d["residue_types"],
                    compute_broad_atom_types=False,
                )
            out[name] = (coords, atom_mask)
    return out


def _flat_embeddings(embeddings_dict: dict, pdb_ids) -> dict:
    """Merge the ``{name: embedding}`` dicts of the given ``pdb_ids``."""
    merged = {}
    for pdb_id in pdb_ids:
        merged.update(embeddings_dict.get(pdb_id, {}))
    return merged


def _sample_all_vs_all_pairs(
    embeddings_dict: dict,
    dataset_dir: Path,
    max_sample: int | None = ALL_VS_ALL_MAX_SAMPLE,
) -> list[tuple[str, str, str]]:
    """Sample ec×tt base-pair name combinations for the all-vs-all reference
    distribution, across all ribosomes in PDB_MAPPING (pooling every chain of
    the PDB structure), restricted to base pairs that have both an embedding
    and a coordinate bundle, randomly sampled per ribosome proportionally to
    its share of all pairs (seed 42), down to ``max_sample``.

    Returns a flat list of ``(ribosome, ec_name, tt_name)`` triples. Name
    coverage (which base pairs have both an embedding and coordinates) does
    not depend on encoder *values*, only on which samples were embedded — the
    same for every encoder trained on this dataset — so this sample is
    reused as-is across models; only the resulting cosine distances differ
    per encoder (see compute_all_vs_all_cosine).
    """
    rng = np.random.default_rng(42)

    ribosomes = []
    total_pairs = 0
    for ribosome, mapping in PDB_MAPPING.items():
        ec_pdb_ids = list(mapping["ec"].keys())
        tt_pdb_ids = list(mapping["tt"].keys())

        ec_emb = _flat_embeddings(embeddings_dict, ec_pdb_ids)
        tt_emb = _flat_embeddings(embeddings_dict, tt_pdb_ids)
        ec_coords = _collect_ribosome_bp_records(dataset_dir, ec_pdb_ids)
        tt_coords = _collect_ribosome_bp_records(dataset_dir, tt_pdb_ids)

        ec_names = sorted(set(ec_emb) & set(ec_coords))
        tt_names = sorted(set(tt_emb) & set(tt_coords))

        n = len(ec_names) * len(tt_names)
        if n == 0:
            continue
        ribosomes.append((ribosome, ec_names, tt_names, n))
        total_pairs += n

    print(f"  All-vs-all: {total_pairs:,} ec×tt combinations across "
          f"{len(ribosomes)} ribosomes.")

    sampled: list[tuple[str, str, str]] = []
    for ribosome, ec_names, tt_names, n in ribosomes:
        nt = len(tt_names)
        if max_sample is not None and total_pairs > max_sample:
            quota = int(round(max_sample * n / total_pairs))
            flat = rng.choice(n, size=min(quota, n), replace=False)
            idx_pairs = [(int(f // nt), int(f % nt)) for f in flat]
        else:
            idx_pairs = [(i, j) for i in range(len(ec_names)) for j in range(nt)]
        print(f"    {ribosome}: sampled {len(idx_pairs):,} pairs …")
        sampled.extend((ribosome, ec_names[i], tt_names[j]) for i, j in idx_pairs)

    return sampled


def compute_all_vs_all_idi(
    sampled_pairs: list[tuple[str, str, str]],
    dataset_dir: Path,
) -> np.ndarray:
    """IDI for each ``(ribosome, ec_name, tt_name)`` triple in *sampled_pairs*.

    Purely geometric — does not depend on any encoder — so this array is
    identical for every model and safe to cache once and reuse.
    """
    by_ribosome: dict[str, list[tuple[str, str]]] = {}
    for ribosome, ec_name, tt_name in sampled_pairs:
        by_ribosome.setdefault(ribosome, []).append((ec_name, tt_name))

    idis: dict[tuple[str, str, str], float] = {}
    for ribosome, pairs in by_ribosome.items():
        mapping = PDB_MAPPING[ribosome]
        ec_coords = _collect_ribosome_bp_records(dataset_dir, list(mapping["ec"].keys()))
        tt_coords = _collect_ribosome_bp_records(dataset_dir, list(mapping["tt"].keys()))
        for ec_name, tt_name in pairs:
            ca, ma = ec_coords[ec_name]
            cb, mb = tt_coords[tt_name]
            idis[(ribosome, ec_name, tt_name)] = compute_isodiscrepancy_index(ca, ma, cb, mb)

    return np.array([idis[key] for key in sampled_pairs], dtype=float)


def compute_all_vs_all_cosine(
    sampled_pairs: list[tuple[str, str, str]],
    embeddings_dict: dict,
) -> np.ndarray:
    """Cosine distance for each ``(ribosome, ec_name, tt_name)`` triple in
    *sampled_pairs*, using *embeddings_dict* (this run's encoder). Must be
    recomputed whenever the encoder changes — never cached across models.
    """
    by_ribosome: dict[str, list[tuple[str, str]]] = {}
    for ribosome, ec_name, tt_name in sampled_pairs:
        by_ribosome.setdefault(ribosome, []).append((ec_name, tt_name))

    cosines: dict[tuple[str, str, str], float] = {}
    for ribosome, pairs in by_ribosome.items():
        mapping = PDB_MAPPING[ribosome]
        ec_emb = _flat_embeddings(embeddings_dict, list(mapping["ec"].keys()))
        tt_emb = _flat_embeddings(embeddings_dict, list(mapping["tt"].keys()))
        ec_vecs = torch.stack([ec_emb[ec_name] for ec_name, _ in pairs])
        tt_vecs = torch.stack([tt_emb[tt_name] for _, tt_name in pairs])
        cos_dist = (1 - F.cosine_similarity(ec_vecs, tt_vecs, dim=1)).numpy()
        for (ec_name, tt_name), c in zip(pairs, cos_dist):
            cosines[(ribosome, ec_name, tt_name)] = float(c)

    return np.array([cosines[key] for key in sampled_pairs], dtype=float)


# ── subset building (panels B–D) ─────────────────────────────────────────────

def same_nucleotides(df: pd.DataFrame) -> pd.Series:
    """True where the unordered nucleotide-type set matches across organisms."""
    ec_set = df[["ec_nt1_id", "ec_nt2_id"]].apply(
        lambda r: frozenset([r["ec_nt1_id"], r["ec_nt2_id"]]), axis=1
    )
    tt_set = df[["tt_nt1_id", "tt_nt2_id"]].apply(
        lambda r: frozenset([r["tt_nt1_id"], r["tt_nt2_id"]]), axis=1
    )
    return ec_set == tt_set


def build_aligned_subsets(df: pd.DataFrame):
    """
    Return three progressively filtered DataFrames (panels B, C, D).

    Panel B – aligned: row has valid cosine_sim and IDI
    Panel C – aligned + different nucleotide identities, regardless of
              whether the bp family is the same or different
    Panel D – aligned + different bp family, regardless of whether the
              nucleotide identities are the same or different
    """
    aligned = df.dropna(subset=["cosine_sim", "IDI"])
    different_nuc = aligned[~same_nucleotides(aligned)]
    different_family = aligned[aligned["ec_bp_family"] != aligned["tt_bp_family"]]
    return aligned, different_nuc, different_family


# ── Kolmogorov–Smirnov statistics vs the all-vs-all reference ────────────────

def _clean(values) -> np.ndarray:
    """Return a 1-D float array with NaNs dropped (accepts numpy or pandas)."""
    if hasattr(values, "dropna"):
        values = values.dropna().to_numpy()
    values = np.asarray(values, dtype=float)
    return values[np.isfinite(values)]


def ks_vs_all_vs_all(all_vs_all_cosine: np.ndarray, subset_cosine) -> tuple[float, float, int]:
    """
    Two-sample Kolmogorov–Smirnov test between an all-vs-all reference
    distribution (cosine distance or IDI) and a subset's values for that metric.

    Returns ``(D, p_value, n_subset)`` where ``D`` is the KS statistic. If either
    side has no finite values, returns ``(nan, nan, 0)``.
    """
    ref = _clean(all_vs_all_cosine)
    vals = _clean(subset_cosine)
    if len(ref) == 0 or len(vals) == 0:
        return float("nan"), float("nan"), int(len(vals))
    stat, pval = ks_2samp(ref, vals)
    return float(stat), float(pval), int(len(vals))


# ── all-vs-all caches ─────────────────────────────────────────────────────────

def load_or_compute_all_vs_all_idi(
    cache_path: Path,
    embeddings_dict: dict,
    dataset_dir: Path | None,
    recompute: bool = False,
) -> tuple[list[tuple[str, str, str]], np.ndarray]:
    """Return ``(sampled_pairs, all_vs_all_idi)``, loading them from the
    ``.npz`` cache when present; otherwise samples the ec×tt combinations and
    computes IDI with ``compute_all_vs_all_idi``, then writes the cache.

    Model-agnostic: IDI depends only on 3D geometry, so this cache is shared
    across every encoder and is never invalidated by a model change.
    """
    if cache_path.exists() and not recompute:
        print(f"Loading cached all-vs-all IDI sample from {cache_path}")
        data = np.load(cache_path)
        sampled_pairs = list(zip(
            data["ribosome"].tolist(), data["ec_name"].tolist(), data["tt_name"].tolist()))
        return sampled_pairs, data["idi"]

    if dataset_dir is None:
        raise SystemExit(
            f"All-vs-all IDI cache not found at {cache_path} and --dataset_dir "
            "was not provided. Pass --dataset_dir <ribosome base-pair dataset> "
            "to compute the all-vs-all sample once."
        )
    sampled_pairs = _sample_all_vs_all_pairs(embeddings_dict, dataset_dir)
    idi_arr = compute_all_vs_all_idi(sampled_pairs, dataset_dir)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        ribosome=np.array([p[0] for p in sampled_pairs]),
        ec_name=np.array([p[1] for p in sampled_pairs]),
        tt_name=np.array([p[2] for p in sampled_pairs]),
        idi=idi_arr,
    )
    print(f"All-vs-all IDI sample computed and cached -> {cache_path}")
    return sampled_pairs, idi_arr


def load_or_compute_all_vs_all_cosine(
    sampled_pairs: list[tuple[str, str, str]],
    embeddings_dict: dict,
    model_name: str,
    cache_dir: Path = ALL_VS_ALL_COSINE_CACHE_DIR,
    recompute: bool = False,
) -> np.ndarray:
    """Return the all-vs-all cosine distance array for *model_name*, loading
    it from ``cache_dir/{model_name}.npz`` when present and built from the
    same *sampled_pairs*; otherwise (not computed for this model yet, or only
    for a different model / an older IDI sample) recomputes it from
    *embeddings_dict* and writes the cache.
    """
    cache_path = cache_dir / f"{model_name}.npz"
    ribosome_arr = np.array([p[0] for p in sampled_pairs])
    ec_arr = np.array([p[1] for p in sampled_pairs])
    tt_arr = np.array([p[2] for p in sampled_pairs])

    if cache_path.exists() and not recompute:
        data = np.load(cache_path)
        same_sample = (
            np.array_equal(data["ribosome"], ribosome_arr)
            and np.array_equal(data["ec_name"], ec_arr)
            and np.array_equal(data["tt_name"], tt_arr)
        )
        if same_sample:
            print(f"Loading cached all-vs-all cosine distance for model '{model_name}' from {cache_path}")
            return data["cosine_dist"]
        print(
            f"Cached all-vs-all cosine distance for '{model_name}' refers to a "
            "different pair sample (IDI cache was rebuilt) — recomputing."
        )

    print(f"Computing all-vs-all cosine distance for model '{model_name}' …")
    cosine_arr = compute_all_vs_all_cosine(sampled_pairs, embeddings_dict)

    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, ribosome=ribosome_arr, ec_name=ec_arr, tt_name=tt_arr, cosine_dist=cosine_arr)
    print(f"All-vs-all cosine distance computed and cached -> {cache_path}")
    return cosine_arr


def _ks_dict(ks: tuple[float, float, int]) -> dict:
    stat, pval, n = ks
    return {"D": stat, "p_value": pval, "n": n}


def _ks_tuple(d: dict) -> tuple[float, float, int]:
    return (d["D"], d["p_value"], d["n"])


def compute_idi_ks(all_vs_all_idi: np.ndarray, df: pd.DataFrame) -> dict:
    """Compute the three IDI KS statistics: the all-vs-all IDI reference
    distribution vs each aligned subset (aligned / different nucleotides /
    different family). Returns a JSON-serialisable dict (also the cache
    format written to IDI_KS_CACHE_PATH)."""
    aligned, different_nuc, different_family = build_aligned_subsets(df)

    return {
        "reference": ("all-vs-all IDI (every ec base pair vs every tt base pair, "
                      "same sampled pairs as the all-vs-all cosine distance)"),
        "n_reference": int(len(all_vs_all_idi)),
        "aligned": _ks_dict(ks_vs_all_vs_all(all_vs_all_idi, aligned["IDI"])),
        "different_nucleotides": _ks_dict(
            ks_vs_all_vs_all(all_vs_all_idi, different_nuc["IDI"])),
        "different_family": _ks_dict(
            ks_vs_all_vs_all(all_vs_all_idi, different_family["IDI"])),
    }


# Keys the cache must carry for the current (post aligned/different_nucleotides/
# different_family) subset definitions. Older caches written under the
# previous same_family_different_nuc/different_family_different_nuc subset
# scheme are missing these and must be recomputed rather than misread.
_IDI_KS_CACHE_KEYS = ("aligned", "different_nucleotides", "different_family")


def load_or_compute_idi_ks(
    cache_path: Path,
    all_vs_all_idi: np.ndarray,
    df: pd.DataFrame,
    recompute: bool = False,
) -> tuple[tuple, tuple, tuple]:
    """Return the three IDI KS results as ``(D, p_value, n)`` tuples.

    Loads them from the JSON cache when present and in the current subset
    schema; otherwise computes them from ``all_vs_all_idi`` and writes the
    cache so later runs only load.
    """
    cache = None
    if cache_path.exists() and not recompute:
        with open(cache_path) as f:
            cache = json.load(f)
        if not all(k in cache for k in _IDI_KS_CACHE_KEYS):
            print(
                f"Cached IDI KS statistics at {cache_path} use an outdated "
                "subset schema — recomputing."
            )
            cache = None
        else:
            print(f"Loading cached IDI KS statistics from {cache_path}")

    if cache is None:
        cache = compute_idi_ks(all_vs_all_idi, df)
        with open(cache_path, "w") as f:
            json.dump(cache, f, indent=2)
        print(f"IDI KS statistics computed and cached -> {cache_path}")

    return (
        _ks_tuple(cache["aligned"]),
        _ks_tuple(cache["different_nucleotides"]),
        _ks_tuple(cache["different_family"]),
    )


# ── plotting ──────────────────────────────────────────────────────────────────

def _draw_panels(ax_row, series_list, panel_labels, titles, color,
                 x_label, bins, xlim):
    """
    Draw one row of histogram panels with a shared, fixed x-axis range.

    Parameters
    ----------
    ax_row      : list of Axes
    series_list : list of array-like (numpy or pandas)
    panel_labels: list of str letter labels
    titles      : list of str
    color       : bar colour
    x_label     : x-axis label string
    bins        : pre-computed bin edges (shared)
    xlim        : (lo, hi) tuple enforced on every axis
    """
    for ax, values, letter, title in zip(ax_row, series_list, panel_labels, titles):
        if hasattr(values, "dropna"):
            values = values.dropna().to_numpy()
        else:
            values = values[~np.isnan(values)]

        ax.set_facecolor("white")

        if len(values) == 0:
            ax.text(0.5, 0.5, "No data", ha="center", va="center",
                    transform=ax.transAxes, fontsize=9, color="grey")
            ax.set_title(title, fontsize=9, y=PANEL_TITLE_Y, va="top", loc="left")
            ax.text(-0.11, PANEL_TITLE_Y, letter, transform=ax.transAxes,
                    fontsize=12, fontweight="bold", color="black",
                    va="top", ha="right")
            continue

        ax.hist(values, bins=bins, color=color, alpha=ALPHA,
                edgecolor=EDGE_COLOR, linewidth=EDGE_WIDTH)
        ax.set_xlim(xlim)
        ax.set_title(title, fontsize=9, fontweight="normal",
                     color="#1A1A1A", y=PANEL_TITLE_Y, va="top", loc="left")
        ax.set_xlabel(x_label, fontsize=9)
        ax.set_ylabel("Count", fontsize=9)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
        ax.tick_params(labelsize=8, direction="out", length=3, color="#4D4D4D")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#4D4D4D")
        ax.spines["bottom"].set_color("#4D4D4D")
        ax.set_axisbelow(True)
        ax.annotate(f"n = {len(values):,}",
                    xy=(0.97, 0.95), xycoords="axes fraction",
                    ha="right", va="top", fontsize=7.5, color="#4D4D4D")
        # Panel letter, anchored at the same y and va as the title so both
        # start at the same height regardless of whether the title wraps.
        ax.text(-0.11, PANEL_TITLE_Y, letter, transform=ax.transAxes,
                fontsize=12, fontweight="bold", color="black",
                va="top", ha="right")


def _ks_line(label: str, ks: tuple[float, float, int]) -> str:
    stat, pval, n = ks
    if not np.isfinite(stat):
        return f"{label}:  n/a"
    pstr = "p < 0.001" if pval < 0.001 else f"p = {pval:.3f}"
    return f"{label}:  D = {stat:.3f}, {pstr}  (n = {n:,})"


def write_ks_stats(
    ks_cosine: dict,
    idi_ks: tuple[tuple, tuple, tuple],
    out_path: Path,
    model_name: str | None = None,
) -> None:
    """Write the cosine-distance and IDI Kolmogorov-Smirnov statistics (each
    aligned subset vs its all-vs-all reference distribution) to a single JSON
    file, in place of drawing them on the figure."""
    ks_idi_aligned, ks_idi_different_nuc, ks_idi_different_family = idi_ks
    payload = {
        "model_name": model_name,
        "cosine_distance": ks_cosine,
        "idi": {
            "aligned": _ks_dict(ks_idi_aligned),
            "different_nucleotides": _ks_dict(ks_idi_different_nuc),
            "different_family": _ks_dict(ks_idi_different_family),
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"KS statistics written -> {out_path}")


def make_figure(
    all_vs_all_cosine: np.ndarray,
    all_vs_all_idi: np.ndarray,
    df: pd.DataFrame,
    idi_ks: tuple[tuple, tuple, tuple],
    out_path: Path,
    ks_out_path: Path | None = None,
    model_name: str | None = None,
):
    aligned, different_nuc, different_family = build_aligned_subsets(df)

    # ── KS statistics: each aligned subset's cosine distance vs all-vs-all ──
    # Cosine distance = 1 - cosine similarity. The KS statistic (and p-value)
    # is invariant under this transform (it only reorders/reflects the same
    # values), so the numbers match what would be printed for cosine
    # similarity — only the label changes.
    ks_aligned          = ks_vs_all_vs_all(all_vs_all_cosine, 1 - aligned["cosine_sim"])
    ks_different_nuc    = ks_vs_all_vs_all(all_vs_all_cosine, 1 - different_nuc["cosine_sim"])
    ks_different_family = ks_vs_all_vs_all(all_vs_all_cosine, 1 - different_family["cosine_sim"])
    print(
        "[KS vs all-vs-all cosine distance]  "
        f"{_ks_line('aligned', ks_aligned)} | "
        f"{_ks_line('different nucleotides', ks_different_nuc)} | "
        f"{_ks_line('different family', ks_different_family)}"
    )

    # KS values are never drawn on the figure — they are written to a
    # separate JSON file (see write_ks_stats), alongside idi_ks.
    ks_cosine = {
        "reference": "all-vs-all cosine distance (panel A)",
        "n_reference": int(len(all_vs_all_cosine)),
        "aligned": _ks_dict(ks_aligned),
        "different_nucleotides": _ks_dict(ks_different_nuc),
        "different_family": _ks_dict(ks_different_family),
    }
    if ks_out_path is None:
        ks_out_path = out_path.with_name(out_path.stem + "_ks_stats.json")
    write_ks_stats(ks_cosine, idi_ks, ks_out_path, model_name=model_name)

    cosine_series = [
        all_vs_all_cosine,                    # A: any ec x any tt (already cosine distance)
        1 - aligned["cosine_sim"],             # B: aligned
        1 - different_nuc["cosine_sim"],       # C: aligned, different nucleotides
        1 - different_family["cosine_sim"],    # D: aligned, different family
    ]

    idi_series = [
        all_vs_all_idi,               # E: any ec x any tt
        aligned["IDI"],               # F: aligned
        different_nuc["IDI"],         # G: aligned, different nucleotides
        different_family["IDI"],      # H: aligned, different family
    ]

    # ── figure layout: row 0 = 4 cosine panels, row 1 = 4 IDI panels ──────────
    from matplotlib.patches import Patch

    # Serif, LaTeX-adjacent font stack and thin, restrained rules —
    # camera-ready-paper aesthetic rather than a default sans-serif chart.
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Nimbus Roman", "Times New Roman", "Times", "DejaVu Serif"],
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "text.color": "#1A1A1A",
        "axes.edgecolor": "#4D4D4D",
    })

    fig = plt.figure(figsize=(13, 7.2))
    fig.patch.set_facecolor("white")

    # Two GridSpecs with identical column geometry, so the cosine and IDI rows
    # stay pixel-aligned. No KS boxes to make room for any more, so the four
    # panels use the full figure width.
    gs_top = gridspec.GridSpec(1, 4, left=0.09, right=0.98,
                               top=0.83, bottom=0.55, wspace=0.55)
    gs_bot = gridspec.GridSpec(1, 4, left=0.09, right=0.98,
                               top=0.45, bottom=0.17, wspace=0.55)

    axes_cosine = [fig.add_subplot(gs_top[0, c]) for c in range(4)]
    axes_idi    = [fig.add_subplot(gs_bot[0, c]) for c in range(4)]

    _draw_panels(axes_cosine, cosine_series, PANEL_LABELS_COSINE,
                 PANEL_TITLES_COSINE, COSINE_COLOR,
                 "Cosine distance", COSINE_BINS, COSINE_XLIM)

    _draw_panels(axes_idi, idi_series, PANEL_LABELS_IDI,
                 PANEL_TITLES_IDI, IDI_COLOR,
                 "IDI", IDI_BINS, IDI_XLIM)

    # Row labels (vertical, centred on each GridSpec row)
    fig.text(0.012, 0.69, "RNAcoder\ncosine distance",
             va="center", ha="left", rotation=90,
             fontsize=10, fontweight="normal", color=COSINE_COLOR)
    fig.text(0.012, 0.31, "Isodiscrepancy\nindex (IDI)",
             va="center", ha="left", rotation=90,
             fontsize=10, fontweight="normal", color=IDI_COLOR)

    fig.suptitle(
        "Distributions of RNAcoder cosine distance and isodiscrepancy index (IDI)\n"
        "for evolutionarily aligned ribosomal base pairs (E. coli vs. T. thermophilus)",
        fontsize=11.5, fontweight="normal", y=0.965, x=0.53, ha="center",
        color="#1A1A1A",
    )

    fig.legend(
        handles=[
            Patch(facecolor=COSINE_COLOR, alpha=ALPHA, label="RNAcoder cosine distance"),
            Patch(facecolor=IDI_COLOR,    alpha=ALPHA, label="Isodiscrepancy index (IDI)"),
        ],
        loc="lower center", ncol=2, fontsize=9, frameon=False,
        bbox_to_anchor=(0.53, 0.00),
    )

    fig.savefig(out_path, dpi=300, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print(f"Figure saved -> {out_path}")
    plt.close(fig)


# ── entry point ───────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description=(
            "Plot cosine distance and IDI distributions for aligned "
            "ribosomal base pairs, à la Leontis & Westhof (2010)."
        )
    )
    p.add_argument(
        "--alignments_dir", type=Path,
        default=Path("alignments_processed"),
        help="Directory containing *_alignment_processed.csv files.",
    )
    p.add_argument(
        "--embeddings_dir", type=Path, required=True,
        help="Root directory for base pair RNAcoder embeddings for this run's "
             "encoder.",
    )
    p.add_argument(
        "--model_name", type=str, required=True,
        help="Identifies this run's encoder/checkpoint. Used as the cache key "
             "for the per-model cosine caches (all-vs-all cosine distance and "
             "aligned cosine_sim) — must be unique per encoder.",
    )
    p.add_argument(
        "--out", type=Path,
        default=Path("isostericity_evolution_distributions.png"),
        help="Output figure path.",
    )
    p.add_argument(
        "--ks_out", type=Path, default=None,
        help="Output JSON path for the Kolmogorov–Smirnov statistics (cosine "
             "distance and IDI, each aligned subset vs its all-vs-all "
             "reference). Defaults to '<out stem>_ks_stats.json' next to --out.",
    )
    p.add_argument(
        "--dataset_dir", type=Path, default=None,
        help="Root dir of the ribosome base-pair dataset (per-pdb sub-folders "
             "with pre-built .pt bundles holding coords/atom_mask). Required only "
             "when the all-vs-all IDI cache must be (re)built.",
    )
    p.add_argument(
        "--all_vs_all_idi_cache", type=Path, default=ALL_VS_ALL_IDI_CACHE_PATH,
        help="NPZ cache of the all-vs-all IDI sample (panel E) and the ec×tt "
             "pair sample it was drawn from. Model-agnostic — shared across "
             "every encoder. Loaded when present; otherwise computed once "
             "(needs --dataset_dir) and written.",
    )
    p.add_argument(
        "--recompute_all_vs_all", action="store_true",
        help="Force recomputation of the all-vs-all IDI sample, ignoring the "
             "cache (needs --dataset_dir). Also forces the all-vs-all cosine "
             "distance and the IDI KS statistics to be recomputed, since both "
             "depend on this sample.",
    )
    p.add_argument(
        "--idi_ks_cache", type=Path, default=IDI_KS_CACHE_PATH,
        help="JSON cache of the IDI Kolmogorov–Smirnov statistics. "
             "Model-agnostic — shared across every encoder. Loaded when "
             "present; otherwise computed once and written.",
    )
    p.add_argument(
        "--recompute_idi_ks", action="store_true",
        help="Force recomputation of the IDI KS statistics, ignoring the cache.",
    )
    p.add_argument(
        "--recompute_cosine", action="store_true",
        help="Force recomputation of this model's cosine caches (all-vs-all "
             "cosine distance and aligned cosine_sim), ignoring any existing "
             "per-model cache.",
    )
    return p.parse_args()


def main():
    args = parse_args()

    print("Loading CSV files …")
    df = load_all_csvs(args.alignments_dir)
    print(f"  {len(df):,} rows loaded.")

    print("Loading embeddings …")
    embeddings_dict = load_all_embeddings(args.embeddings_dir)

    print("Computing aligned cosine_sim for this model …")
    df["cosine_sim"] = load_or_compute_aligned_cosine_sim(
        df, embeddings_dict, args.model_name, recompute=args.recompute_cosine,
    )

    print("Loading all-vs-all IDI sample (panel E, model-agnostic) …")
    sampled_pairs, all_vs_all_idi = load_or_compute_all_vs_all_idi(
        args.all_vs_all_idi_cache, embeddings_dict, args.dataset_dir,
        args.recompute_all_vs_all,
    )

    print("Computing all-vs-all cosine distance for this model (panel A) …")
    all_vs_all_cosine = load_or_compute_all_vs_all_cosine(
        sampled_pairs, embeddings_dict, args.model_name,
        recompute=args.recompute_cosine or args.recompute_all_vs_all,
    )

    # Filtered independently (not by a joint mask): IDI stays model-agnostic,
    # so it must not be pruned based on which entries happen to have a
    # non-finite cosine distance for *this* model's embeddings.
    all_vs_all_cosine = all_vs_all_cosine[np.isfinite(all_vs_all_cosine)]
    all_vs_all_idi = all_vs_all_idi[np.isfinite(all_vs_all_idi)]
    print(f"  {len(all_vs_all_cosine):,} all-vs-all cosine pairs, "
          f"{len(all_vs_all_idi):,} all-vs-all IDI pairs available.")

    print("Loading IDI KS statistics (model-agnostic) …")
    idi_ks = load_or_compute_idi_ks(
        args.idi_ks_cache, all_vs_all_idi, df,
        args.recompute_idi_ks or args.recompute_all_vs_all,
    )

    make_figure(all_vs_all_cosine, all_vs_all_idi, df, idi_ks, args.out,
                ks_out_path=args.ks_out, model_name=args.model_name)


if __name__ == "__main__":
    main()

# Example usage:
# python latent_space_analysis/isostericity/plot_isostericity_evolution.py \
#     --model_name rnacoder_basepair_5A_dim64 \
#     --embeddings_dir embeddings/ribosome_rnacoder_basepair_5A_dim64 \
#     --dataset_dir data/ribosome_alignment_base_pairs \
#     --out isostericity_evolution_distributions.png
