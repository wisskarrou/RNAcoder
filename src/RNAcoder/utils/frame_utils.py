import os
import numpy as np

from RNAcoder.constants import RESIDUE_TYPE, RNATOM37, ATOMS_TO_NT_TYPE

# Legacy PDB phosphate-oxygen names -> modern names (wwPDB remediation).
LEGACY_PHOSPHATE_NAMES = {"O1P": "OP1", "O2P": "OP2", "O3P": "OP3"}

current_dir = os.path.dirname(os.path.abspath(__file__))

def get_shared_ring_atoms(node):
    """
    Extracts the 6 shared atoms (N1, C2, N3, C4, C5, C6) for plane fitting.
    """
    heavy_atoms = node.get("heavy_atoms", {})
    atom_names = ["N1", "C2", "N3", "C4", "C5", "C6"]
    coords = []
    for name in atom_names:
        if name in heavy_atoms:
            coords.append(heavy_atoms[name])
    return np.array(coords)

def calculate_ls_plane_normal(coords):
    """
    Fits a plane to coordinates using SVD. 
    The normal is the eigenvector with the smallest eigenvalue.
    """
    # Center the coordinates
    centroid = np.mean(coords, axis=0)
    centered_coords = coords - centroid
    
    # SVD
    # V contains the eigenvectors; the last column is the normal
    _, _, Vt = np.linalg.svd(centered_coords)
    normal = Vt[2, :]
    return normal / np.linalg.norm(normal)

def rectify_nt_type(node_i):
    """Resolve a node's true RNATOM37 type from its label and/or atom composition.

    Returns ``None`` (instead of raising) when the residue cannot be resolved to
    any of the 23 RNATOM37 entries — either because its label isn't one and its
    atom composition doesn't match a known modification either, or because its
    labelled type's atom composition doesn't match a known modification's
    pattern. Callers that need every residue to resolve (e.g. training-time
    dataset construction with the default ``nt_types``) should skip/raise on
    ``None`` themselves; ``ResiduePairDataset(nt_types="all")`` uses ``None`` to
    route the residue to a graph-only (equivariant-encoder-only) representation.
    """
    heavy_i = node_i.get("heavy_atoms", {})
    # Normalize legacy (pre-2007 remediation) phosphate-oxygen names to the
    # modern ones used by every RNATOM37 entry, for every residue. Done in place
    # so downstream consumers of node_i["heavy_atoms"] see the same names.
    for legacy, modern in LEGACY_PHOSPHATE_NAMES.items():
        if legacy in heavy_i and modern not in heavy_i:
            heavy_i[modern] = heavy_i.pop(legacy)
    nt_type_i = node_i.get("nt_full", "UNK")
    allowed_atoms_i = RNATOM37.get(nt_type_i, ())
    unexpected = [atom for atom in heavy_i if atom not in allowed_atoms_i and atom != "OP3"]
    if unexpected:
        print(f"nt_type_i={nt_type_i}")
        print(f"unexpected={unexpected}")
        atom_set = frozenset(heavy_i.keys()) - {"OP3", "P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "O2'", "C1'", "CM'", "CM2"}
        return ATOMS_TO_NT_TYPE.get(atom_set)
    elif nt_type_i not in RNATOM37:
        return None
    return nt_type_i


def build_frame(node_i, node_j, nt_type_i, pair_type, frame_type):
    """
    Constructs the coordinate frame for residue i.
    """
    heavy_i = node_i.get("heavy_atoms", {})

    # 1. Define Origin:
    if pair_type in ("base_pairs", "nucleotide_pairs") or frame_type=="base":
        # Base frame origin: Position 14 of RNATOM37 nomenclature, corresponding to the atom attached to C1' (generally N1 for Pyrimidines or N9 for Purines)
        origin_atom = RNATOM37[nt_type_i][13]
    else:
        origin_atom = "P"
    if origin_atom not in heavy_i:
        raise ValueError(f"Missing coordinates for residue {node_i}")
        
    origin = np.array(heavy_i[origin_atom])
    
    if pair_type in ("base_pairs", "nucleotide_pairs") or frame_type=="base":
        # 2. Get z-axis (Normal to 6-ring)
        ring_coords = get_shared_ring_atoms(node_i)
        z_vec = calculate_ls_plane_normal(ring_coords)
        
        # 3. Chirality check (Anchor-based)
        # This aligns the LS normal with the 'top' face of the ring
        if RESIDUE_TYPE[nt_type_i]=="purine":
            # Purine: (N3 -> C2) x (N3 -> C4), RNATOM37 slots 24 -> 22 and 24 -> 25
            anchor = np.array(heavy_i[RNATOM37[nt_type_i][24]])
            v1 = np.array(heavy_i[RNATOM37[nt_type_i][22]]) - anchor
            v2 = np.array(heavy_i[RNATOM37[nt_type_i][25]]) - anchor
        else:
            # Pyrimidine: (N1 -> C2) x (N1 -> C6) (or equivalent if modified pyrimidine)
            v1 = np.array(heavy_i[RNATOM37[nt_type_i][26]]) - origin
            v2 = np.array(heavy_i[RNATOM37[nt_type_i][33]]) - origin
            
        chiral_ref = np.cross(v1, v2)
        
        # Align z_vec with the clockwise numbering face
        if np.dot(z_vec, chiral_ref) < 0:
            z_vec = -z_vec
                
        # 4. t: (Orthogonal to WC edge direction within base plane)
        if RESIDUE_TYPE[nt_type_i]=="purine":
            # N9 to N1 (or equivalent if modified)
            t_vec = np.array(heavy_i[RNATOM37[nt_type_i][20]]) - np.array(heavy_i[RNATOM37[nt_type_i][13]])
        else:
            # C6 to N3 (or equivalent if modified)
            t_vec = np.array(heavy_i[RNATOM37[nt_type_i][28]]) - np.array(heavy_i[RNATOM37[nt_type_i][33]])
    
    elif pair_type in ["residues", "backbone"] and frame_type=="backbone":

        heavy_j = node_j.get("heavy_atoms", {})

        # z: local backbone direction (normalized so axes form a proper rotation matrix)
        z_vec = np.array(heavy_j["P"]) - np.array(heavy_i["P"])
        z_vec /= np.linalg.norm(z_vec)

        # t: P to C1' vector
        t_vec = np.array(heavy_i["C1'"]) - np.array(heavy_i["P"])

    elif pair_type not in ["base_pairs", "residues", "backbone", "nucleotide_pairs"]:
        raise ValueError("Supported values for pair_type: backbone, base_pairs, residues, and nucleotide_pairs")
    else:
        raise ValueError(f'Supported values for frame_type: "base" and "backbone" (got {frame_type!r})')

    t_vec /= np.linalg.norm(t_vec)
    
    # 5. Orthogonalize (Gram-Schmidt style)
    # x is the cross of z and target (points towards WC edge direction within base plane)
    x_vec = np.cross(z_vec, t_vec)
    x_vec /= np.linalg.norm(x_vec)
    
    # y is the final orthogonal vector (projection of t onto the plane, therefore normal to WC edge within the base plane)
    y_vec = np.cross(z_vec, x_vec)
    
    return {
        "origin": origin,
        "axes": np.array([x_vec, y_vec, z_vec]), # Rotation Matrix
    }


def transform_coords(coords_dict, origin, axes):
    """
    Transforms all coordinates in a dictionary into the local frame.
    axes is the [x, y, z] basis set.
    """
    transformed = {}
    # axes is [x, y, z], so we use it as a rotation matrix
    # local_v = Axes_Matrix * (global_v - origin)
    for atom, pos in coords_dict.items():
        if pos is None:
            continue
        relative_pos = np.array(pos) - origin
        # Dot product with each axis to get local x, y, z components
        local_pos = np.dot(axes, relative_pos)
        transformed[atom] = local_pos.tolist()
    return transformed