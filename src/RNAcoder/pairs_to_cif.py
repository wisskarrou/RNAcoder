"""Convert per-sample reconstruction .pt files to mmCIF format for PyMOL.

One CIF file is generated per sample. It always contains both the **predicted**
and **ground-truth** structures in separate chains so you can compare them
side-by-side in PyMOL.

Chain layout
------------
Base-pairs / backbone (n_residues = 2):
  chain A = predicted residue 0   |  chain C = ground-truth residue 0
  chain B = predicted residue 1   |  chain D = ground-truth residue 1

Single residue (residues mode, n_residues = 1):
  chain A = predicted residue     |  chain C = ground-truth residue

Coordinates are in the **local frame** of the sample — consistent within each
CIF, so PyMOL shows correct internal geometry. No global-frame back-projection
is performed.

Ground-truth data (coords_true, residue_types_true) is read directly from
the reconstruction .pt files, where reconstruct.py always embeds it.
The optional --gt_dir argument documents which dataset folder was used to
produce those reconstructions; the script does not load from it (the
embedded GT is identical).

Usage
-----
All samples in a folder (base pairs or backbone)::

    python pairs_to_cif.py \\
        --input_dir  reconstructions/base_pairs/my_run \\
        --output_dir cif_reconstructions/base_pairs/my_run

Single residues (residues mode)::

    python pairs_to_cif.py \\
        --input_dir  reconstructions/residues/my_run \\
        --output_dir cif_reconstructions/residues/my_run

With explicit reference to the source dataset (optional)::

    python pairs_to_cif.py \\
        --input_dir  reconstructions/base_pairs/my_run \\
        --output_dir cif_reconstructions/base_pairs/my_run \\
        --gt_dir     data/base_pairs_dataset_nr_5A

PyMOL — visualize reconstruction (red) vs ground truth (green)
--------------------------------------------------------------
**Single CIF, interactive session:**

    pymol 1a9n.Q.0_1a9n.Q.22.cif

    # In the PyMOL console:
    color red, chain A+B        # reconstruction (use "chain A" for single residue)
    color green, chain C+D      # ground truth   (use "chain C" for single residue)
    show sticks, all
    hide lines, all

**One-liner (no interactive session):**

    pymol -d "color red, chain A+B; color green, chain C+D; show sticks; hide lines" \\
        1a9n.Q.0_1a9n.Q.22.cif

**Load all CIFs from a folder at once:**

    pymol cif_reconstructions/base_pairs/my_run/1a9n/*.cif \\
        -d "color red, chain A+B; color green, chain C+D; show sticks; hide lines"

**Tip — align predicted to ground truth by chain:**

    align chain A, chain C
    align chain B, chain D
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from tqdm import tqdm

from RNAcoder.constants import RNATOM37, RNATOM37_ORDER

# Reverse map: integer index → residue type string
IDX_TO_RESTYPE = {v: k for k, v in RNATOM37_ORDER.items()}

# Chains for predicted residues (A, B) and ground-truth residues (C, D)
PRED_CHAIN_IDS = ["A", "B"]
GT_CHAIN_IDS   = ["C", "D"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _element_from_atom_name(atom_name: str) -> str:
    """Infer element symbol from PDB atom name.

    Handles OP1, OP2, O2', C1', P, N1, MG, FE, etc.
    """
    name = atom_name.strip().lstrip("0123456789")
    if len(name) >= 2 and name[:2].upper() in {
        "MG", "FE", "ZN", "CL", "BR", "CA", "NA", "MN", "CO", "CU", "NI"
    }:
        return name[:2].upper()
    return name[0].upper() if name else "X"


def _restype_str(idx: int) -> str:
    """Integer residue-type index → 3-letter residue name for CIF."""
    restype = IDX_TO_RESTYPE.get(int(idx), "UNK")
    return restype.ljust(3)


def _atom_names_for_residue(restype_str: str) -> list[str]:
    """Return the 37 atom-name slots for a residue type."""
    slots = RNATOM37.get(restype_str.strip(), [None] * 37)
    slots = list(slots) + [None] * (37 - len(slots))
    return slots[:37]


def _atom_mask_for_residue(restype_str: str) -> "torch.Tensor":
    """Boolean mask of which of the 37 slots are real atoms for this residue type.

    RNATOM37's slot layout is residue-type-specific (e.g. purine base atoms sit
    at different slot indices than pyrimidine ones), so a mask built for one
    residue type cannot be reused for another without silently mismatching
    atom names to slots.
    """
    return torch.tensor([name is not None for name in _atom_names_for_residue(restype_str)])


def _write_atom_site_block(
    lines: list[str],
    coords: "torch.Tensor",    # (37, 3)
    atom_mask: "torch.Tensor", # (37,) bool
    restype_idx: int,
    chain_id: str,
    seq_id: int,
    atom_serial_start: int,
    model_num: int = 1,
) -> int:
    """Append _atom_site rows for one residue. Returns next serial number."""
    restype = _restype_str(restype_idx)
    atom_names = _atom_names_for_residue(restype.strip())
    serial = atom_serial_start

    for slot_idx in range(37):
        if not atom_mask[slot_idx].item():
            continue
        atom_name = atom_names[slot_idx]
        if atom_name is None:
            continue
        element = _element_from_atom_name(atom_name)
        x, y, z = coords[slot_idx].tolist()

        lines.append(
            f"ATOM  {serial:5d}  {element:<2s}  {atom_name:<4s}  "
            f". {restype:3s} {chain_id} {seq_id}  "
            f". {x:8.3f} {y:8.3f} {z:8.3f}  1.00  0.00  "
            f"{element:<2s}  0  {model_num}"
        )
        serial += 1

    return serial


def write_pair_cif(pt_path: Path, out_path: Path) -> None:
    """Write one mmCIF file from a reconstruction .pt file.

    The output always contains both predicted chains (A, B) and ground-truth
    chains (C, D). For single-residue samples only chains A and C are written.
    Ground-truth data is read from the 'coords_true' / 'residue_types_true'
    keys embedded in the reconstruction .pt by reconstruct.py.
    """
    rec = torch.load(pt_path, weights_only=True)

    pair_name     = rec["pair_name"]
    residue_names = rec["residue_names"]
    R             = len(residue_names)

    coords_pred        = rec["coords_pred"]        # (R, 37, 3)
    # In residues mode (R = 1), residue_types_pred/_true are sometimes stored
    # as 0-dim scalar tensors instead of shape (1,); reshape(-1) normalizes
    # both cases to (R,) so indexing by residue index works uniformly.
    residue_types_pred = rec["residue_types_pred"].reshape(-1) # (R,)
    atom_mask          = rec["atom_mask"]          # (R, 37) bool

    has_gt = "coords_true" in rec and "residue_types_true" in rec
    if has_gt:
        coords_true        = rec["coords_true"]
        residue_types_true = rec["residue_types_true"].reshape(-1)

    # ---- mmCIF header ---------------------------------------------------
    lines = [
        f"data_{pair_name}",
        "#",
        "# Generated by RNAcoder pairs_to_cif.py",
        f"# Sample: {pair_name}",
        "# Coordinates are in the local frame of the sample.",
        "# Chains A-B = reconstruction (red in PyMOL),  C-D = ground truth (green).",
        "#",
        "_entry.id",
        f"{pair_name}",
        "#",
        "_struct.entry_id",
        f"{pair_name}",
        "_struct.title",
        f"'RNAcoder reconstruction of {pair_name}'",
        "#",
    ]

    # ---- _atom_site loop header -----------------------------------------
    lines += [
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.type_symbol",
        "_atom_site.pdbx_formal_charge",
        "_atom_site.pdbx_PDB_model_num",
    ]

    serial = 1

    # ---- Predicted residues (chains A, [B]) -----------------------------
    # Use a mask derived from the *predicted* residue type's own atom-name
    # table, not the ground-truth atom_mask: RNATOM37 slots mean different
    # atoms for different residue types, so reusing the GT mask here would
    # silently drop every atom whose slot doesn't line up between the two
    # types (e.g. an entire base ring) whenever the type prediction is wrong.
    for r in range(R):
        pred_restype = _restype_str(int(residue_types_pred[r]))
        pred_mask = _atom_mask_for_residue(pred_restype.strip())
        serial = _write_atom_site_block(
            lines,
            coords=coords_pred[r],
            atom_mask=pred_mask,
            restype_idx=int(residue_types_pred[r]),
            chain_id=PRED_CHAIN_IDS[r],
            seq_id=r + 1,
            atom_serial_start=serial,
            model_num=1,
        )

    # ---- Ground-truth residues (chains C, [D]) --------------------------
    if has_gt:
        for r in range(R):
            serial = _write_atom_site_block(
                lines,
                coords=coords_true[r],
                atom_mask=atom_mask[r],
                restype_idx=int(residue_types_true[r]),
                chain_id=GT_CHAIN_IDS[r],
                seq_id=r + 1,
                atom_serial_start=serial,
                model_num=1,
            )

    lines.append("#")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description=(
            "Convert RNAcoder reconstruction .pt files to mmCIF for PyMOL. "
            "Each output CIF contains both the predicted structure (chains A/B) "
            "and the ground truth (chains C/D) for direct comparison."
        )
    )
    p.add_argument(
        "--input_dir", type=Path, required=True,
        help="Folder containing .pt reconstruction files (searched recursively).",
    )
    p.add_argument(
        "--output_dir", type=Path, required=True,
        help="Root folder for output .cif files.",
    )
    p.add_argument(
        "--gt_dir", type=Path, default=None,
        help=(
            "Source dataset folder used to produce the reconstructions "
            "(e.g. data/base_pairs_dataset_nr_5A). "
            "Informational only — ground-truth coordinates are read from the "
            "reconstruction .pt files where reconstruct.py always embeds them."
        ),
    )
    p.add_argument("--skip_existing", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()

    if args.gt_dir is not None:
        print(f"Source dataset: {args.gt_dir}  (GT is read from embedded .pt data)")

    pt_files = sorted(args.input_dir.rglob("*.pt"))
    print(f"Found {len(pt_files)} reconstruction files.")

    for pt_path in tqdm(pt_files, desc="Writing CIFs"):
        rel      = pt_path.relative_to(args.input_dir)
        out_path = args.output_dir / rel.with_suffix(".cif")

        if args.skip_existing and out_path.exists():
            continue

        try:
            write_pair_cif(pt_path, out_path)
        except Exception as e:
            print(f"  FAILED {pt_path.name}: {e}")

    print(f"\nDone — CIF files written to {args.output_dir}")
    print("\nOpen in PyMOL (red = reconstruction, green = ground truth):")
    print(f'  pymol {args.output_dir}/<rna>/<sample>.cif \\')
    print('      -d "color red, chain A+B; color green, chain C+D; show sticks; hide lines"')
    print("\n  For single-residue samples use:  chain A  (pred)  and  chain C  (GT)")


if __name__ == "__main__":
    main()
