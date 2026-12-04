"""Utility to compute the Isodiscrepancy Index (IDI) between two RNA base pairs."""

from __future__ import annotations

import numpy as np

# These indices are invariant across all residue types in the RNATOM37 layout
# defined in constants/atom_types.py.
_C1P = 12  # C1' ribose carbon (glycosidic carbon)
_GLC = 13  # glycosidic base nitrogen: N9 for purines, N1 for pyrimidines
_N7  = 15  # N7 is present only in purines (distinguishes purine from pyrimidine)
_N1_PUR = 20  # N1 of purines  (WC-edge reference atom, RNATOM37-invariant)
_N3_PYR = 28  # N3 of pyrimidines (WC-edge reference atom, RNATOM37-invariant)

# Indices of the 6-membered aromatic ring atoms used for plane fitting.
# These match the atom ordering in constants/atom_types.py and mirror
# get_shared_ring_atoms() in frame_utils.py (["N1","C2","N3","C4","C5","C6"]).
_RING_PUR = (17, 18, 20, 22, 24, 25)  # C5, C6, N1, C2, N3, C4  (purines)
_RING_PYR = (13, 26, 28, 29, 31, 33)  # N1, C2, N3, C4, C5, C6  (pyrimidines)

# Atom triplets for the chirality anchor that orients the ring normal
# (mirrors the anchor in frame_utils.py lines 74–89).
# Layout: (origin_idx, v1_idx, v2_idx) → chiral_ref = (v1-origin) × (v2-origin)
_CHR_PUR = (24, 22, 25)  # N3, C2, C4  → (C2−N3) × (C4−N3)
_CHR_PYR = (13, 26, 33)  # N1, C2, C6  → (C2−N1) × (C6−N1)


def compute_isodiscrepancy_index(
    coords_a: np.ndarray,
    atom_mask_a: np.ndarray,
    coords_b: np.ndarray,
    atom_mask_b: np.ndarray,
) -> float:
    """Compute the Isodiscrepancy Index (IDI) between two RNA base pairs.

    The IDI quantifies the geometric dissimilarity between two base pairs by
    superimposing them in their local reference frames and measuring the
    root-mean-square deviation of a canonical set of atoms (Stombaugh 2009).

    Parameters
    ----------
    coords_a : np.ndarray, shape (2, 37, 3)
        All-atom coordinates (RNATOM37 layout) for the two residues of pair A,
        in angstroms. Unoccupied atom positions are ignored via ``atom_mask_a``.
    atom_mask_a : np.ndarray, shape (2, 37), dtype bool
        True where ``coords_a`` holds a valid atom position.
    coords_b : np.ndarray, shape (2, 37, 3)
        All-atom coordinates for pair B, same layout as ``coords_a``.
    atom_mask_b : np.ndarray, shape (2, 37), dtype bool
        True where ``coords_b`` holds a valid atom position.

    Returns
    -------
    float
        IDI value in angstroms. 0 means identical geometry; larger values
        indicate greater geometric dissimilarity. Returns ``float('nan')`` if
        the superimposition cannot be computed (e.g. too few shared atoms).
    """
    # C1' and the glycosidic nitrogen must be present for all four residues.
    for r in range(2):
        if not (atom_mask_a[r, _C1P] and atom_mask_a[r, _GLC]
                and atom_mask_b[r, _C1P] and atom_mask_b[r, _GLC]):
            return float("nan")

    # ── Criterion 1: difference in intra-pair C1'–C1' distances ──────────────
    delta_c = abs(
        np.linalg.norm(coords_a[0, _C1P] - coords_a[1, _C1P])
        - np.linalg.norm(coords_b[0, _C1P] - coords_b[1, _C1P])
    )

    # ── Geometry primitives ───────────────────────────────────────────────────

    def _norm(v: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(v)
        return v / n if n > 1e-8 else v

    def _perp(v: np.ndarray, ax: np.ndarray) -> np.ndarray:
        """Component of v perpendicular to unit vector ax."""
        return v - float(v @ ax) * ax

    def _rot_to_align(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Rotation matrix R such that R @ u is parallel to v (unit vectors)."""
        c = float(np.clip(u @ v, -1.0, 1.0))
        cross = np.cross(u, v)
        s = float(np.linalg.norm(cross))
        if s < 1e-10:
            if c > 0:
                return np.eye(3)
            # Anti-parallel: 180° rotation about any perpendicular axis.
            ax = np.cross(u, np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9
                          else np.array([0.0, 1.0, 0.0]))
            ax = _norm(ax)
            return 2.0 * np.outer(ax, ax) - np.eye(3)
        ax = cross / s
        K = np.array([[0.0, -ax[2], ax[1]],
                      [ax[2], 0.0, -ax[0]],
                      [-ax[1], ax[0], 0.0]])
        return np.eye(3) + s * K + (1.0 - c) * (K @ K)

    def _signed_angle(u: np.ndarray, v: np.ndarray, ax: np.ndarray) -> float:
        """Signed angle from unit vector u to unit vector v about axis ax."""
        return float(np.arctan2(float(np.dot(np.cross(u, v), ax)),
                                float(u @ v)))

    def _apply_rot(coords: np.ndarray, R: np.ndarray,
                   origin: np.ndarray) -> np.ndarray:
        """Apply rotation R about `origin` to a (2, 37, 3) coordinate array."""
        flat = (coords - origin).reshape(-1, 3)
        return (R @ flat.T).T.reshape(2, 37, 3) + origin

    def _base_normal(coords: np.ndarray, mask: np.ndarray, r: int) -> np.ndarray | None:
        """Chirality-corrected ring-plane normal for residue r.

        Uses only the 6-membered aromatic ring atoms (N1, C2, N3, C4, C5, C6)
        for the SVD fit — identical to get_shared_ring_atoms() in frame_utils.py.
        The SVD sign is then anchored with the same cross-product chirality check
        as frame_utils.py lines 74–89, so the normal always points to the same
        canonical face of the ring for all D-ribose nucleotides.
        """
        is_purine = bool(mask[r, _N7])
        ring_idx  = _RING_PUR if is_purine else _RING_PYR
        pts = np.array([coords[r, i] for i in ring_idx if mask[r, i]])
        if len(pts) < 3:
            return None
        _, _, vh = np.linalg.svd(pts - pts.mean(0), full_matrices=True)
        n = vh[2]

        # Chirality anchor: flip n if it opposes the canonical ring face.
        i_orig, i_v1, i_v2 = _CHR_PUR if is_purine else _CHR_PYR
        if mask[r, i_orig] and mask[r, i_v1] and mask[r, i_v2]:
            chiral_ref = np.cross(
                coords[r, i_v1] - coords[r, i_orig],
                coords[r, i_v2] - coords[r, i_orig],
            )
            if float(np.dot(n, chiral_ref)) < 0:
                n = -n
        return n

    # ── Local coordinate frame for a nucleobase ──────────────────────────────
    # Building a right-handed frame (x=WC direction, y=x×z, z=glycosidic bond)
    # eliminates ambiguity in the multi-step alignment and avoids spurious
    # Case-2 misclassifications caused by centroid-based WC approximations.

    def _local_frame(
        coords: np.ndarray, mask: np.ndarray, r: int, origin: np.ndarray
    ) -> np.ndarray | None:
        """Return the 3×3 frame matrix [x|y|z] for residue r's nucleobase.

        z = glycosidic bond direction (C1'−N1/N9, unit vector).
        x = WC edge direction: N1−N9 for purines, N3−N1 for pyrimidines
            (both are in the aromatic ring plane → negligible off-plane
            component, unlike the centroid of all base atoms).
        y = z × x  (completes the right-handed frame).

        Purine/pyrimidine discrimination uses _N7 (index 15): N7 is present
        only in purines.  N1 (index 20) and N3 (index 28) are invariant WC
        atom positions across all standard and modified residue types.
        """
        z = _norm(coords[r, _C1P] - origin)

        is_purine = bool(mask[r, _N7])
        wc_idx    = _N1_PUR if is_purine else _N3_PYR
        if not mask[r, wc_idx]:
            return None

        # The WC atom lies in the aromatic ring; its in-plane component is
        # stable under the glycosidic-bond alignment rotation (Step 2).
        wc_raw = _perp(coords[r, wc_idx] - origin, z)
        wc_len = float(np.linalg.norm(wc_raw))
        if wc_len < 1e-6:
            return None

        x = wc_raw / wc_len
        y = np.cross(z, x)
        return np.column_stack([x, y, z])   # orthonormal, columns = frame axes

    # ── Rigid alignment of the first residue of the moving pair onto the ──────
    # first residue of the reference pair (Stombaugh 2009, three-step protocol).
    # Steps 2 and 3 are collapsed into a single frame-to-frame rotation
    # R = F_ref @ F_mov^T to avoid multi-step error accumulation.

    def _align_first(ref_c: np.ndarray, ref_m: np.ndarray,
                     mov_c: np.ndarray, mov_m: np.ndarray) -> np.ndarray:
        origin = ref_c[0, _GLC].copy()

        # Step 1 – translate so glycosidic atoms coincide.
        c = mov_c + (origin - mov_c[0, _GLC])

        # Build local frames for both first bases (at the shared origin).
        F_ref = _local_frame(ref_c, ref_m, 0, origin)
        F_mov = _local_frame(c,     mov_m, 0, origin)

        if F_ref is not None and F_mov is not None:
            # Single rotation that simultaneously aligns glycosidic bonds (z)
            # and WC directions (x).  R maps mov's global frame to ref's global
            # frame: global_ref = R @ global_mov  ⟺  R = F_ref @ F_mov^T.
            R = F_ref @ F_mov.T
        else:
            # Fallback: align only the glycosidic bond when the WC atom is absent.
            bond_ref = _norm(ref_c[0, _C1P] - origin)
            bond_mov = _norm(c[0, _C1P]     - origin)
            R = _rot_to_align(bond_mov, bond_ref)

        return _apply_rot(c, R, origin)

    # ── In-plane distance t and rotation angle θ between second-base C1' ──────
    # positions, projected onto the first-base plane.

    def _t_and_theta(
        ref_c: np.ndarray, ref_m: np.ndarray, mov_c: np.ndarray
    ) -> tuple[float, float] | tuple[None, None]:
        n = _base_normal(ref_c, ref_m, 0)
        if n is None:
            return None, None
        origin = ref_c[0, _GLC]

        # In-plane vector from glycosidic atom to projected C1' of second base.
        p_ref = _perp(ref_c[1, _C1P] - origin, n)
        p_mov = _perp(mov_c[1, _C1P] - origin, n)

        t = float(np.linalg.norm(p_ref - p_mov))

        lr, lm = float(np.linalg.norm(p_ref)), float(np.linalg.norm(p_mov))
        if lr > 1e-6 and lm > 1e-6:
            theta = abs(_signed_angle(p_ref / lr, p_mov / lm, n))
        else:
            theta = 0.0

        return t, theta

    # ── Case 1 vs Case 2: same cis/trans character in both pairs ─────────────
    # A cis pair has its two ring-plane normals roughly parallel (dot > 0);
    # a trans pair has them anti-parallel (dot < 0) because the second base
    # is flipped 180° about an in-plane axis.  Case 1 holds when both pairs
    # share the same character; Case 2 when they differ (e.g. cWW vs tWW).
    # The check uses the chirality-corrected normals of all four residues in
    # their original (pre-alignment) frames: ring orientation is an intrinsic
    # property of the pair geometry, independent of any superimposition.

    def _is_case1(
        ref_c: np.ndarray, ref_m: np.ndarray,
        mov_c: np.ndarray, mov_m: np.ndarray,
    ) -> bool:
        n_r0 = _base_normal(ref_c, ref_m, 0)
        n_r1 = _base_normal(ref_c, ref_m, 1)
        n_m0 = _base_normal(mov_c, mov_m, 0)
        n_m1 = _base_normal(mov_c, mov_m, 1)
        if any(n is None for n in (n_r0, n_r1, n_m0, n_m1)):
            return True   # cannot determine; default to Case 1
        sign_ref = float(np.dot(n_r0, n_r1))
        sign_mov = float(np.dot(n_m0, n_m1))
        return sign_ref * sign_mov > 0

    # ── Round 1: align on first residue, measure second residue ──────────────
    b_aligned = _align_first(coords_a, atom_mask_a, coords_b, atom_mask_b)
    t1, theta1 = _t_and_theta(coords_a, atom_mask_a, b_aligned)
    if t1 is None:
        return float("nan")
    case1 = _is_case1(coords_a, atom_mask_a, coords_b, atom_mask_b)

    # ── Round 2: align on second residue, measure first residue ──────────────
    # Reversing the residue order makes the second residue the alignment target,
    # yielding the symmetric t2 / θ2 quantities required by the formula.
    a2, ma2 = coords_a[[1, 0]], atom_mask_a[[1, 0]]
    b2, mb2 = coords_b[[1, 0]], atom_mask_b[[1, 0]]
    b2_aligned = _align_first(a2, ma2, b2, mb2)
    t2, theta2 = _t_and_theta(a2, ma2, b2_aligned)
    if t2 is None:
        return float("nan")

    # ── IDI formula (Stombaugh 2009) ──────────────────────────────────────────
    # The 2θ coefficient converts radians to the arc-length (Å) that an atom
    # at 2 Å from N1/N9 would travel, giving IDI units of Ångstroms throughout.
    if case1:
        return float(np.sqrt(
            delta_c ** 2
            + (t1 ** 2 + t2 ** 2) / 2.0
            + ((2.0 * theta1) ** 2 + (2.0 * theta2) ** 2) / 2.0
        ))
    else:
        # The (3π)² penalty reflects the greater backbone disruption caused
        # by the 180° base flip required in the trans configuration.
        return float(np.sqrt(
            delta_c ** 2
            + (t1 ** 2 + t2 ** 2) / 2.0
            + (3.0 * np.pi) ** 2
        ))
