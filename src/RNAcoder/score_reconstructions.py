"""Compute per-sample RMSD from reconstruction .pt files and write a CSV.

Reads the .pt files produced by reconstruct.py (which already embed both
coords_pred and coords_true), computes the masked RMSD for each sample, and
optionally annotates with metadata from sampling_index.json.

For base_pairs / backbone samples (n_residues = 2), three RMSD columns are
written: overall, residue-0-only, and residue-1-only, so you can inspect which
half of the pair drives a high error.

Output CSV columns
------------------
sample_name, rmsd, rmsd_res0, rmsd_res1, lw_class, is_modified,
left_nt_type, right_nt_type, rna_name, pt_path

Usage
-----
All pairs::

    python src/RNAcoder/score_reconstructions.py \\
        --input_dir  reconstructions/base_pairs/my_run \\
        --output_csv scores/my_run.csv \\
        --sampling_index data/base_pairs_dataset_nr_5A/sampling_index.json

Filter to a specific LW class::

    python src/RNAcoder/score_reconstructions.py \\
        --input_dir  reconstructions/base_pairs/my_run \\
        --output_csv scores/tSS.csv \\
        --sampling_index data/base_pairs_dataset_nr_5A/sampling_index.json \\
        --lw_class tSS

Top-N worst, print to stdout::

    python src/RNAcoder/score_reconstructions.py \\
        --input_dir  reconstructions/base_pairs/my_run \\
        --sampling_index data/base_pairs_dataset_nr_5A/sampling_index.json \\
        --top_n 20

After running, generate CIFs for the top-N worst to open in PyMOL::

    python src/RNAcoder/score_reconstructions.py \\
        --input_dir  reconstructions/base_pairs/my_run \\
        --sampling_index data/base_pairs_dataset_nr_5A/sampling_index.json \\
        --lw_class tSS --top_n 20 \\
        --gen_cif_dir cif_reconstructions/tSS_worst
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import torch
from tqdm import tqdm


# ---------------------------------------------------------------------------
# RMSD helpers
# ---------------------------------------------------------------------------

def _masked_rmsd_tensor(
    coords_pred: torch.Tensor,  # (n_res, 37, 3)
    coords_true: torch.Tensor,  # (n_res, 37, 3)
    atom_mask: torch.Tensor,    # (n_res, 37)  bool/float
) -> float:
    mask_exp = atom_mask.unsqueeze(-1).expand_as(coords_pred).float()
    sq_err   = ((coords_pred.float() - coords_true.float()) ** 2 * mask_exp).sum()
    n_atoms  = mask_exp.sum().clamp(min=1)
    return math.sqrt((sq_err / n_atoms).item())


def _per_residue_rmsd(
    coords_pred: torch.Tensor,  # (n_res, 37, 3)
    coords_true: torch.Tensor,
    atom_mask: torch.Tensor,    # (n_res, 37)
) -> list[float]:
    rmsds = []
    for r in range(coords_pred.shape[0]):
        rmsds.append(
            _masked_rmsd_tensor(
                coords_pred[r : r + 1],
                coords_true[r : r + 1],
                atom_mask[r : r + 1],
            )
        )
    return rmsds


# ---------------------------------------------------------------------------
# CIF generation (reused from pairs_to_cif)
# ---------------------------------------------------------------------------

def _write_cif_for_pt(pt_path: Path, out_path: Path) -> None:
    from RNAcoder.pairs_to_cif import write_pair_cif
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_pair_cif(pt_path, out_path)


# ---------------------------------------------------------------------------
# Main logic
# ---------------------------------------------------------------------------

def score(args) -> None:
    # Load sampling index (optional)
    index: dict = {}
    if args.sampling_index:
        with open(args.sampling_index) as f:
            index = json.load(f)

    pt_files = sorted(Path(args.input_dir).rglob("*.pt"))
    if not pt_files:
        print(f"No .pt files found under {args.input_dir}")
        return
    print(f"Found {len(pt_files)} reconstruction files.")

    rows: list[dict] = []

    for pt_path in tqdm(pt_files, desc="Scoring"):
        rec = torch.load(pt_path, weights_only=True)

        sample_name = rec["pair_name"]
        coords_pred = rec["coords_pred"].float()   # (R, 37, 3)
        coords_true = rec["coords_true"].float()
        atom_mask   = rec["atom_mask"].float()     # (R, 37)
        R           = coords_pred.shape[0]

        rmsd_overall = _masked_rmsd_tensor(coords_pred, coords_true, atom_mask)
        per_res      = _per_residue_rmsd(coords_pred, coords_true, atom_mask)

        meta = index.get(sample_name, {})
        lw   = meta.get("LW", "")

        # Optional class filter
        if args.lw_class and lw != args.lw_class:
            continue

        row: dict = {
            "sample_name":   sample_name,
            "rmsd":          round(rmsd_overall, 4),
            "rmsd_res0":     round(per_res[0], 4),
            "rmsd_res1":     round(per_res[1], 4) if R > 1 else "",
            "lw_class":      lw,
            "is_modified":   meta.get("is_modified", ""),
            "left_nt_type":  meta.get("left_nt_type", ""),
            "right_nt_type": meta.get("right_nt_type", ""),
            "rna_name":      sample_name.split(".")[0],
            "pt_path":       str(pt_path),
        }
        rows.append(row)

    if not rows:
        print("No samples matched the filter.")
        return

    rows.sort(key=lambda r: r["rmsd"], reverse=True)

    # ------------------------------------------------------------------
    # Print top N
    # ------------------------------------------------------------------
    if args.top_n:
        print(f"\nTop-{args.top_n} worst reconstructed samples:")
        header = f"{'rank':>4}  {'rmsd':>7}  {'res0':>7}  {'res1':>7}  {'lw':>6}  {'mod':>5}  sample"
        print(header)
        print("-" * len(header))
        for rank, row in enumerate(rows[: args.top_n], 1):
            print(
                f"{rank:>4}  {row['rmsd']:>7.4f}  {row['rmsd_res0']:>7.4f}  "
                f"{str(row['rmsd_res1']):>7}  {row['lw_class']:>6}  "
                f"{str(row['is_modified']):>5}  {row['sample_name']}"
            )

    # ------------------------------------------------------------------
    # Write CSV
    # ------------------------------------------------------------------
    if args.output_csv:
        out = Path(args.output_csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "sample_name", "rmsd", "rmsd_res0", "rmsd_res1",
            "lw_class", "is_modified", "left_nt_type", "right_nt_type",
            "rna_name", "pt_path",
        ]
        with open(out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nCSV written to {out}  ({len(rows)} rows, sorted by RMSD descending)")

    # ------------------------------------------------------------------
    # Generate CIFs for worst N
    # ------------------------------------------------------------------
    if args.gen_cif_dir:
        n = args.top_n or len(rows)
        worst = rows[:n]
        print(f"\nGenerating CIFs for {len(worst)} samples → {args.gen_cif_dir}")
        for row in tqdm(worst, desc="Writing CIFs"):
            pt_path = Path(row["pt_path"])
            rel     = pt_path.relative_to(args.input_dir)
            out_cif = Path(args.gen_cif_dir) / rel.with_suffix(".cif")
            try:
                _write_cif_for_pt(pt_path, out_cif)
            except Exception as e:
                print(f"  FAILED {pt_path.name}: {e}")
        print("\nOpen in PyMOL (red = prediction, green = ground truth):")
        print(f'  pymol {args.gen_cif_dir}/**/*.cif \\')
        print('      -d "color red, chain A+B; color green, chain C+D; show sticks; hide lines"')

    # Summary stats by LW class
    if not args.lw_class:
        from collections import defaultdict
        class_rmsds: dict[str, list[float]] = defaultdict(list)
        for row in rows:
            if row["lw_class"]:
                class_rmsds[row["lw_class"]].append(row["rmsd"])
        if class_rmsds:
            print("\nPer-class RMSD summary (mean ± std):")
            for cls in sorted(class_rmsds, key=lambda c: -sum(class_rmsds[c]) / len(class_rmsds[c])):
                vals = class_rmsds[cls]
                mean = sum(vals) / len(vals)
                std  = math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals)) if len(vals) > 1 else 0.0
                print(f"  {cls:>6}  n={len(vals):>5}  mean={mean:.3f}  std={std:.3f}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description=(
            "Score reconstructions: compute per-sample RMSD from .pt files "
            "produced by reconstruct.py, annotate with LW class, and write a CSV."
        )
    )
    p.add_argument("--input_dir",       type=Path, required=True,
                   help="Root folder containing reconstruction .pt files (searched recursively).")
    p.add_argument("--output_csv",      type=Path, default=None,
                   help="Path for the output CSV (sorted by RMSD descending). "
                        "Omit to only print to stdout.")
    p.add_argument("--sampling_index",  type=Path, default=None,
                   help="Path to sampling_index.json (e.g. data/base_pairs_dataset_nr_5A/sampling_index.json). "
                        "Required for LW class labels and modification status.")
    p.add_argument("--lw_class",        type=str,  default=None,
                   help="Filter to a single LW family (e.g. tSS, cWW). "
                        "Omit to include all classes.")
    p.add_argument("--top_n",           type=int,  default=None,
                   help="Print the N worst-reconstructed samples to stdout.")
    p.add_argument("--gen_cif_dir",     type=Path, default=None,
                   help="If set, generate .cif files for the top-N worst samples "
                        "(requires --top_n) into this directory.")
    return p.parse_args()


if __name__ == "__main__":
    score(parse_args())
