# ============================================================
# RNATOM55 and RNATOM42 — Extended RNA per-residue atom type list
# Analogous to ATOM37 for proteins / ATOM29 for standard nucleic acids
# Covers standard + modified nucleotide atoms
# ============================================================
from collections.abc import Mapping


# Named RNATOM{n} where n is the count of distinct names.
RNATOM42: list[str] = [
    "C1'",
    "S4",
    "C10",
    "C2",
    "C2'",
    "C3'",
    "C4",
    "C4'",
    "C5",
    "C5'",
    "C5M",
    "C6",
    "C6'",
    "C8",
    "C9",
    "CM'",
    "CM1",
    "CM2",
    "CM5",
    "CM7",
    "CN7",
    "N1",
    "N2",
    "N3",
    "N4",
    "N6",
    "N7",
    "N9",
    "O1P",
    "O2",
    "O2'",
    "O2P",
    "O3'",
    "O3P",
    "O4",
    "O4'",
    "O5'",
    "O6",
    "OP1",
    "OP2",
    "OP3",
    "S4"
]
RNATOM55: list[str] = [
    "BR",
    "C1'",
    "C10",
    "C2",
    "C2'",
    "C3'",
    "C3U",
    "C4",
    "C4'",
    "C41",
    "C5",
    "C5'",
    "C5M",
    "C6",
    "C6'",
    "C7",
    "C8",
    "C9",
    "CM'",
    "CM1",
    "CM2",
    "CM4",
    "CM5",
    "CM7",
    "CN1",
    "CN7",
    "F",
    "F2'",
    "N1",
    "N2",
    "N3",
    "N3'",
    "N4",
    "N6",
    "N7",
    "N9",
    "O1P",
    "O2",
    "O2'",
    "O2P",
    "O3'",
    "O3P",
    "O4",
    "O4'",
    "O5'",
    "O6",
    "O7",
    "OP1",
    "OP2",
    "OP3",
    "P",
    "S",
    "S2",
    "S2P",
    "S4",
]

RNATOM55_TYPE_MAP: dict[str, str] = {
    "BR": "Br",
    "C1'": "C",
    "C10": "C",
    "C2": "C",
    "C2'": "C",
    "C3'": "C",
    "C3U": "C",
    "C4": "C",
    "C4'": "C",
    "C41": "C",
    "C5": "C",
    "C5'": "C",
    "C5M": "C",
    "C6": "C",
    "C6'": "C",
    "C7": "C",
    "C8": "C",
    "C9": "C",
    "CM'": "C",
    "CM1": "C",
    "CM2": "C",
    "CM4": "C",
    "CM5": "C",
    "CM7": "C",
    "CN1": "C",
    "CN7": "C",
    "F": "F",
    "F2'": "F",
    "N1": "N",
    "N2": "N",
    "N2'": "N",
    "N3": "N",
    "N3'": "N",
    "N4": "N",
    "N6": "N",
    "N7": "N",
    "N9": "N",
    "O1": "O",
    "O1P": "O",
    "O2": "O",
    "O2'": "O",
    "O2P": "O",
    "O3'": "O",
    "O3P": "O",
    "O4": "O",
    "O4'": "O",
    "O5'": "O",
    "O6": "O",
    "O7": "O",
    "OP1": "O",
    "OP2": "O",
    "OP3": "O",
    "P": "P",
    "S": "S",
    "S2": "S",
    "S2P": "S",
    "S4": "S",
    "S4'": "S",
    "SP1": "S",
    "SP2": "S",
}

ATOMIC_NUMBER_ENCODING: dict[str, int] = {
    "C": 6,
    "N": 7,
    "O": 8,
    "P": 15,
    "S": 16,
}

CATEGORICAL_ENCODING: dict[str, list[int]] = {
    "C":   1,
    "N":   2,
    "O":   3,
    "P":   4,
    "S":   5,
}

# Lookup dict
RNATOM55_ORDER = {atom: i for i, atom in enumerate(RNATOM55)}

RNATOM37: Mapping[str, tuple[str, ...]] = {
    "A":
        ("P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "O2'", None, "C1'", "N9", "C8", "N7", None, "C5", "C6", "N6", "N1", None, "C2", None, "N3", "C4", None, None, None, None, None, None, None, None, None, None, None),
    "C":
        ("P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "O2'", None, "C1'", "N1", None, None, None, None, None, None, None, None, None, None, None, None, "C2", "O2", "N3", "C4", "N4", "C5", None, "C6", None, None, None),
    "G":
        ("P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "O2'", None, "C1'", "N9", "C8", "N7", None, "C5", "C6", "O6", "N1", None, "C2", "N2", "N3", "C4", None, None, None, None, None, None, None, None, None, None, None),
    "U":
        ("P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "O2'", None, "C1'", "N1", None, None, None, None, None, None, None, None, None, None, None, None, "C2", "O2", "N3", "C4", "O4", "C5", None, "C6", None, None, None),
    "A2M": # 2'-O-methylation
        ("P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "O2'", "CM'", "C1'", "N9", "C8", "N7", None, "C5", "C6", "N6", "N1", None, "C2", None, "N3", "C4", None, None, None, None, None, None, None, None, None, None, None),
    "OMC": # 2'-O-methylation
        ("P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "O2'", "CM2", "C1'", "N1", None, None, None, None, None, None, None, None, None, None, None, None, "C2", "O2", "N3", "C4", "N4", "C5", None, "C6", None, None, None),
    "OMG": # 2'-O-methylation
        ("P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "O2'", "CM2", "C1'", "N9", "C8", "N7", None, "C5", "C6", "O6", "N1", None, "C2", "N2", "N3", "C4", None, None, None, None, None, None, None, None, None, None, None),
    "OMU": # 2'-O-methylation
        ("P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "O2'", "CM2", "C1'", "N1", None, None, None, None, None, None, None, None, None, None, None, None, "C2", "O2", "N3", "C4", "O4", "C5", None, "C6", None, None, None),
    "PSU": # Pseudouridine
        ("P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "O2'", None, "C1'", "C5", None, None, None, None, None, None, None, None, None,  None, None, None, "C4", "O4", "N3", "C2", "O2", "N1", None, "C6", None, None, None),
    "1MA": # 1-methyladenosine
        ("P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "O2'", None, "C1'", "N9", "C8", "N7", None, "C5", "C6", "N6", "N1", "CM1", "C2", None, "N3", "C4", None, None, None, None, None, None, None, None, None, None, None),
    "1MG": # 1-methylguanosine
        ("P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "O2'", None, "C1'", "N9", "C8", "N7", None, "C5", "C6", "O6", "N1", "CM1", "C2", "N2", "N3", "C4", None, None, None, None, None, None, None, None, None, None, None),
    "2MA": # 2-methyladenosine
        ("P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "O2'", None, "C1'", "N9", "C8", "N7", None, "C5", "C6", "N6", "N1", None, "C2", "CM2", "N3", "C4", None, None, None, None, None, None, None, None, None, None, None),
    "2MG": # 2-methylguanosine
        ("P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "O2'", None, "C1'", "N9", "C8", "N7", None, "C5", "C6", "O6", "N1", None, "C2", "N2", "N3", "C4", None, None, None, None, None, None, None, None, "CM2", None, None),
    "2MU": # 2'-O-methylribothymidine
        ("P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "O2'", "C6'", "C1'", "N1", None, None, None, None, None, None, None, None, None, None, None, None, "C2", "O2", "N3", "C4", "O4", "C5", "C5M", "C6", None, None, None),
    "5MC": # 5-methylcytidine
        ("P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "O2'", None, "C1'", "N1", None, None, None, None, None, None, None, None, None, None, None, None, "C2", "O2", "N3", "C4", "N4", "C5", "CM5", "C6", None, None, None),
    "5MU": # Ribothymidine/5-methyluridine
        ("P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "O2'", None, "C1'", "N1", None, None, None, None, None, None, None, None, None, None, None, None, "C2", "O2", "N3", "C4", "O4", "C5", "C5M", "C6", None, None, None),
    "I": # Inosine
        ("P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "O2'", None, "C1'", "N9", "C8", "N7", None, "C5", "C6", "O6", "N1", None, "C2", None, "N3", "C4", None, None, None, None, None, None, None, None, None, None, None),
    "7MG": # 7-methylguanosine
        ("P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "O2'", None, "C1'", "N9", "C8", "N7", "CM7", "C5", "C6", "O6", "N1", None, "C2", "N2", "N3", "C4", None, None, None, None, None, None, None, None, None, None, None),
    "G7M": # 7-methylguanosine
        ("P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "O2'", None, "C1'", "N9", "C8", "N7", "CN7", "C5", "C6", "O6", "N1", None, "C2", "N2", "N3", "C4", None, None, None, None, None, None, None, None, None, None, None),
    "MA6": # N6,N6-dimethyladenosine
        ("P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "O2'", None, "C1'", "N9", "C8", "N7", None, "C5", "C6", "N6", "N1", None, "C2", None, "N3", "C4", None, None, None, None, None, None, None, None, None, "C9", "C10"),
    "6MZ": # 6-methyladenosine
        ("P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "O2'", None, "C1'", "N9", "C8", "N7", None, "C5", "C6", "N6", "N1", None, "C2", None, "N3", "C4", None, None, None, None, None, None, None, None, None, None, "C9"),
    "H2U": # dihydrouridine
        ("P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "O2'", None, "C1'", "N1", None, None, None, None, None, None, None, None, None, None, None, None, "C2", "O2", "N3", "C4", "O4", "C5", None, "C6", None, None, None),
    "4SU": # Thiouridine (S4 atom instead of O4)
        ("P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "O2'", None, "C1'", "N1", None, None, None, None, None, None, None, None, None, None, None, None, "C2", "O2", "N3", "C4", "S4", "C5", None, "C6", None, None, None),
}
MODIFIED_RESIDUE_NAMES: dict[str, str] = {
    # A-family
    "1MA": "1-methyladenosine",
    "2MA": "2-methyladenosine",
    "A2M": "2'-O-methyladenosine",
    "MA6": "N6,N6-dimethyladenosine",
    "6MZ": "N6-methyladenosine (m6A)",
    # G-family
    "1MG": "1-methylguanosine",
    "2MG": "N2-methylguanosine",
    "7MG": "7-methylguanosine",
    "G7M": "7-methylguanosine (cap variant)",
    "OMG": "2'-O-methylguanosine",
    "I":   "inosine",
    # U-family
    "H2U": "dihydrouridine",
    "PSU": "pseudouridine",
    "2MU": "2'-O-methylribothymidine",
    "4SU": "4-thiouridine",
    "5MU": "5-methyluridine (ribothymidine)",
    "OMU": "2'-O-methyluridine",
    # C-family
    "5MC": "5-methylcytidine",
    "OMC": "2'-O-methylcytidine",
}

ATOMS_TO_NT_TYPE = {frozenset({'C8', 'N1', 'N7', 'C5', 'C6', 'N3', 'C2', 'C4', 'N9', 'N6'}): '2MA', frozenset({'N1', 'O2', 'N4', 'C5', 'C6', 'N3', 'C2', 'C4'}): 'OMC', frozenset({'C8', 'N1', 'O6', 'N7', 'C5', 'C6', 'N3', 'C2', 'N2', 'C4', 'N9'}): 'OMG', frozenset({'O4', 'N1', 'O2', 'C5', 'C6', 'N3', 'C2', 'C4'}): 'OMU', frozenset({'C8', 'CM1', 'N1', 'N7', 'C5', 'C6', 'N3', 'C2', 'C4', 'N9', 'N6'}): '1MA', frozenset({'C8', 'CM1', 'N1', 'O6', 'N7', 'C5', 'C6', 'N3', 'C2', 'N2', 'C4', 'N9'}): '1MG', frozenset({'O4', 'N1', "C6'", 'O2', 'C5M', 'C5', 'C6', 'N3', 'C2', 'C4'}): '2MU', frozenset({'N1', 'O2', 'N4', 'CM5', 'C5', 'C6', 'N3', 'C2', 'C4'}): '5MC', frozenset({'O4', 'N1', 'O2', 'C5M', 'C5', 'C6', 'N3', 'C2', 'C4'}): '5MU', frozenset({'C8', 'N1', 'O6', 'N7', 'C5', 'C6', 'N3', 'C2', 'C4', 'N9'}): 'I', frozenset({'C8', 'N1', 'CM7', 'O6', 'N7', 'C5', 'C6', 'N3', 'C2', 'N2', 'C4', 'N9'}): '7MG', frozenset({'C8', 'N1', 'CN7', 'O6', 'N7', 'C5', 'C6', 'N3', 'C2', 'N2', 'C4', 'N9'}): 'G7M', frozenset({'C8', 'C9', 'N1', 'C10', 'N7', 'C5', 'C6', 'N3', 'C2', 'C4', 'N9', 'N6'}): 'MA6', frozenset({'C8', 'N9', 'C9', 'N1', 'N7', 'C5', 'C6', 'N3', 'C2', 'C4', 'N6'}): '6MZ', frozenset({'S4', 'N1', 'O2', 'C5', 'C6', 'N3', 'C2', 'C4'}): '4SU'}
RNATOM37_ORDER = {nt: i for i, nt in enumerate(RNATOM37)}
NT_INDEX_TO_NT_TYPE = {v: k for k, v in RNATOM37_ORDER.items()}
NT_INDEX_TO_ATOM_TYPES = {v: RNATOM37[k] for k, v in RNATOM37_ORDER.items()}


# ---------------------------------------------------------------------------
# Global atom-name vocabulary  {atom_name -> uint8 index}, 0 reserved = empty
# ---------------------------------------------------------------------------
_all_atom_names: list[str] = []
for _slots in RNATOM37.values():
    for _name in _slots:
        if _name is not None and _name not in _all_atom_names:
            _all_atom_names.append(_name)

ATOM_VOCAB: dict[None | str, int] = {name: i + 1 for i, name in enumerate(_all_atom_names)}
ATOM_IDX_TO_NAME: dict[int, str] = {v: k for k, v in ATOM_VOCAB.items()}
ATOM_FULL_TO_BROAD = {v: CATEGORICAL_ENCODING[RNATOM55_TYPE_MAP[k]] for k, v in ATOM_VOCAB.items()}
ATOM_FULL_TO_ATOMIC_NUMBER = {v: ATOMIC_NUMBER_ENCODING[RNATOM55_TYPE_MAP[k]] for k, v in ATOM_VOCAB.items()}

# ---------------------------------------------------------------------------
# Sentinels for ResiduePairDataset(nt_types="all"): residues/atoms outside the
# RNATOM37 catalogue (novel modifications with no defined atom37 slot layout).
# Only meaningful for graph-based equivariant encoders (e.g. equiformerv3),
# which consume atoms directly and never touch the atom37 matrix.
# ---------------------------------------------------------------------------
# Distinct from 0, which is already reserved as "empty/no atom" for ATOM_VOCAB
# and the atom37 matrix.
UNKNOWN_ATOM_TYPE: int = max(ATOM_VOCAB.values()) + 1
ATOM_FULL_TO_BROAD[UNKNOWN_ATOM_TYPE] = 0
ATOM_FULL_TO_ATOMIC_NUMBER[UNKNOWN_ATOM_TYPE] = 1  # placeholder (H never otherwise appears in this heavy-atom-only vocabulary)

# Marks a residue with no RNATOM37 entry; graph_tensors_to_atom37_arrays skips
# atom37 packing for it (its atoms are only ever consumed via the flat/graph path).
UNKNOWN_RESIDUE_TYPE: int = -1

NT_INDEX_TO_ATOM_IDX_TO_RANK = {v: {ATOM_VOCAB[val]:i for i, val in enumerate(RNATOM37[k]) if val is not None} for k, v in RNATOM37_ORDER.items()}

# ---------------------------------------------------------------------------
# --backbone_only support: RNATOM37 slot indices retained when training is
# restricted to the sugar-phosphate backbone + glycosidic-bond atom. These
# indices are identical across every RNATOM37 entry (see the per-residue
# tuples above): 0=P, 3=O5', 4=C5', 5=C4', 6=O4', 7=C3', 8=O3', 9=C2',
# 10=O2', 12=C1', 13=glycosidic-bond atom (N9 for purines, N1 for
# pyrimidines; C5 for the C-glycosidic pseudouridine "PSU").
# ---------------------------------------------------------------------------
BACKBONE_ONLY_RNATOM37_RANKS: frozenset[int] = frozenset({0, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13})

# 0 = empty / None slot

RNATOM37_ATOM_NUMBERS: dict[str, int] = {
    'A': 23, 'C': 21, 'G': 24, 'U': 21, 'A2M': 24, 'OMC': 22, 'OMG': 25, 'OMU': 22, 'PSU': 21, '1MA': 24, '1MG': 25, '2MA': 24, '2MG': 25, '2MU': 23, '4OC': 23, '5MC': 22, '5MU': 22, 'I': 23, '7MG': 25, 
    'G7M': 25, '4AC': 24, 'B8H': 22, 'MA6': 25, '6MZ': 24, 'H2U': 21, 'S4U': 21
}


# Maps each residue type to the chemical element symbol for each atom position
# in the canonical RNATOM42 alignment order (None where no atom is present).
# Element symbols follow mmCIF convention (capitalised first letter, lower-case rest).
RNATOM37_chemtype: Mapping[str, tuple[str | None, ...]] = {
    nt_type: tuple([RNATOM55_TYPE_MAP[atom_name] if atom_name is not None else None for atom_name in value]) for nt_type, value in RNATOM37.items()
}

RESIDUE_TYPE = {
    key: "pyrimidine" if RNATOM37[key][15] is None else "purine" for key in RNATOM37.keys()
}

RNATOM42_HACK: Mapping[str, tuple[str, ...]] = {
    "AF2": # Adenine with F instead of O2'
        ("OP3", "P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "F", None, "C1'", "N9", "C8", "N7", None, "C5", "C6", "N6", "N1", None, "C2", None, "N3", "C4", None, None, None, None, None, None, None, None, None, None, None, None, None, None),
    "CFL":
        ("O3P", "P", "O2P", "O1P", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "F", None, "C1'", "N1", None, None, None, None, None, None, None, None, None, None, None, None, "C2", "O2", "N3", None, "C4", "N4", "C5", None, "C6", None, None, None, None, None),
    "UFT": # Uracil with F instead of O2'
        ("OP3", "P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "F", None, "C1'", "N1", None, None, None, None, None, None, None, None, None, None, None, None, "C2", "O2", "N3", None, "C4", "O4", "C5", None, "C6", None, None, None, None, None),
    "CFZ": # Cytosine with F atom  instead of O2'
        ("O3P", "P", "O2P", "O1P", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "F2'", None, "C1'", "N1", None, None, None, None, None, None, None, None, None, None, None, None, "C2", "O2", "N3", None, "C4", "N4", "C5", None, "C6", None, None, None, None, None),
    "5BU": # Uracil with Br atom attached to C5 (heavy atom for X-ray phasing)
        ("OP3", "P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "O2'", None, "C1'", "N1", None, None, None, None, None, None, None, None, None, None, None, None, "C2", "O2", "N3", None, "C4", "O4", "C5", "BR", "C6", None, None, None, None, None),
    "CBV": # Cytosine with Br atom attached to C5 (heavy atom for X-ray phasing)
        ("O3P", "P", "O2P", "O1P", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "O2'", None, "C1'", "N1", None, None, None, None, None, None, None, None, None, None, None, None, "C2", "O2", "N3", None, "C4", "N4", "C5", "BR", "C6", None, None, None, None, None),
    "8AN": # Adenine with N instead of O3' (backbone modification for crosslinking or resistance to nucleases)
        ("O1P", "P", "O3P", "O2P", "O5'", "C5'", "C4'", "O4'", "C3'", "N3'",
         "C2'", "O2'", None, "C1'", "N9", "C8", "N7", None, "C5", "C6", "N6", "N1", None, "C2", None, "N3", "C4", None, None, None, None, None, None, None, None, None, None, None, None, None, None),
    "5AA": # Adenine with dimethylation on N6 and N instead of O3'
        ("OP3", "P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "N3'",
         "C2'", "O2'", None, "C1'", "N9", "C8", "N7", None, "C5", "C6", "N6", "N1", None, "C2", None, "N3", "C4", None, None, None, None, None, None, None, None, None, None, None, None, "C9", "C10"),
    "G46": # S instead of one of the phosphate oxygen (backbone sulfur substitutions, used for nuclease resistance, metal binding studies, and NMR)
        ("O1P", "P", "O3P", "S2P", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "O2'", None, "C1'", "N9", "C8", "N7", None, "C5", "C6", "O6", "N1", None, "C2", "N2", "N3", "C4", None, None, None, None, None, None, None, None, None, None, None, None, None, None),
    "U37": # S instead of one of the phosphate oxygen
        ("O1P", "P", "O3P", "S", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "O2'", None, "C1'", "N1", None, None, None, None, None, None, None, None, None, None, None, "C2", "O2", "N3", None, "C4", "O4", "C5", None, "C6", None, None, None, None, None),
    "73W": #double sulfur on phosphate, purely experimental
        ("SP1", "P", "SP2", "O1", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "O2'", None, "C1'", "N1", None, None, None, None, None, None, None, None, None, None, None, "C2", "O2", "N3", None, "C4", "N4", "C5", None, "C6", None, None, None, None, None),
    "RSP": # C with S instead of O2
        ("OP3", "P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "O2'", None, "C1'", "N1", None, None, None, None, None, None, None, None, None, None, None, "C2", "S2", "N3", None, "C4", "N4", "C5", None, "C6", None, None, None, None, None),
    "SUR": # U with S instead of O2
        ("OP3", "P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "O2'", None, "C1'", "N1", None, None, None, None, None, None, None, None, None, None, None, "C2", "S2", "N3", None, "C4", "O4", "C5", None, "C6", None, None, None, None, None),
    "A1I9V": # U with S instead of O2 and C5 methylation
        ("OP3", "P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "O2'", None, "C1'", "N1", None, None, None, None, None, None, None, None, None, None, None, "C2", "S2", "N3", None, "C4", "O4", "C5", "C5M", "C6", None, None, None, None, None),
    "S4C":
         ("OP3", "P", "OP1", "OP2", "O5'", "C5'", "C4'", "S4'", "C3'", "O3'",
         "C2'", "O2'", None, "C1'", "N1", None, None, None, None, None, None, None, None, None, None, None, "C2", "O2", "N3", None, "C4", "N4", "C5", None, "C6", None, None, None, None, None),
    "Y5P": # Uridine without O2 and O4
        ("OP3", "P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "O2'", None, "C1'", "N1", None, None, None, None, None, None, None, None, None, None, None, "C2", None, "N3", None, "C4", None, "C5", None, "C6", None, None, None, None, None),
    "B8H": # 8-bromopurines (for X-ray phasing)
        ("OP3", "P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "O2'", None, "C1'", "C5", None, None, None, None, None, None, None, None, None, None, None, "C4", "O4", "N3", None, "C2", "O2", "N1", "CN1", "C6", None, None, None, None, None),
    "B8T": # 8-bromopurines (for X-ray phasing)
        ("OP3", "P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "O2'", None, "C1'", "N1", None, None, None, None, None, None, None, None, None, None, None, "C2", "O2", "N3", None, "C4", "N4", "C5", None, "C6", "C41", None, None, None, None),
    "3TD": # Like B8H, but with C10 attached to N3 (methylated N3) and demethylated N1
        ("OP3", "P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "O2'", None, "C1'", "C5", None, None, None, None, None, None, None, None, None, None, None, "C4", "O4", "N3", "C10", "C2", "O2", None, "CN1", "C6", None, None, None, None, None),
    "4AC": # Cytosine with cycle extension (additional C, O, C linked to the N4)
        ("OP3", "P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "O2'", None, "C1'", "N1", None, None, None, None, None, None, None, None, None, None, None, "C2", "O2", "N3", None, "C4", "N4", "C5", None, "C6", "C7", "O7", "CM7", None, None),
    "4OC":
        ("OP3", "P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "O2'", "CM2", "C1'", "N1", None, None, None, None, None, None, None, None, None, None, None, "C2", "O2", "N3", None, "C4", "N4", "C5", None, "C6", "CM4", None, None, None, None),
    "UY1":
        ("OP3", "P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "O2'", "CM2", "C1'", "C5", None, None, None, None, None, None, None, None, None, None, None, "C4", "O4", "N3", None, "C2", "O2", "N1", None, "C6", None, None, None, None, None),
    "UR3": # Uridine with methylated N3
        ("OP3", "P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "O2'", None, "C1'", "N1", None, None, None, None, None, None, None, None, None, None, None, "C2", "O2", "N3", "C3U", "C4", "O4", "C5", None, "C6", None, None, None, None, None),
    "P5P": # Adenine without N6
        ("OP3", "P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "O2'", None, "C1'", "N9", "C8", "N7", None, "C5", "C6", None, "N1", "C2", None, "N3", "C4", None, None, None, None, None, None, None, None, None, None, None, None, None, None),
    "A5M":
        ("OP3", "P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
         "C2'", "N2'", None, "C1'", "N1", None, None, None, None, None, None, None, None, None, None, None, "C2", "O2", "N3", None, "C4", "N4", "C5", None, "C6",None, None, None, None, None),

}

RNATOM42_HACK_ORDER = {nt: i for i, nt in enumerate(RNATOM42_HACK)}

RNATOM42_HACK_ATOM_NUMBERS: dict[str, int] = {
    'A': 23, 'C': 21, 'G': 24, 'U': 21, 'A2M': 24, 'OMC': 22, 'OMG': 25, 'OMU': 22, 'PSU': 21, '1MA': 24, '1MG': 25, '2MA': 24, '2MG': 25, '2MU': 23, '4OC': 23, '5MC': 22, '5MU': 22, 'I': 23, '7MG': 25, 
    'G7M': 25, '4AC': 24, 'B8H': 22, 'Y5P': 19, 'MA6': 25, '6MZ': 24, 'H2U': 21, 'UR3': 22, 'P5P': 22, 'S4U': 21, '5BU': 22, 'CBV': 22, 'CFZ': 21, '3TD': 22, 'UY1': 22, 'B8T': 22, 'RSP': 21, 'SUR': 21, 
    'A1I9V': 22, 'AF2': 23, 'CFL': 21, 'UFT': 21, '8AN': 23, '5AA': 25, 'G46': 24, 'U37': 21
}


# Maps each residue type to the chemical element symbol for each atom position
# in the canonical RNATOM42 alignment order (None where no atom is present).
# Element symbols follow mmCIF convention (capitalised first letter, lower-case rest).
RNATOM42_HACK_chemtype: Mapping[str, tuple[str | None, ...]] = {
    nt_type: tuple([RNATOM55_TYPE_MAP[atom_name] if atom_name is not None else None for atom_name in value]) for nt_type, value in RNATOM42_HACK.items()
}