"""Main class for collections of base pairs."""

from collections.abc import Iterable
import copy
import json
import os
from pathlib import Path
from typing import Literal, List
import torch
from torch.utils.data import Dataset
import time

from bidict import bidict
import networkx as nx
import numpy as np
from scipy.spatial import cKDTree

from rnaglib.transforms.featurize import FeaturesComputer
from rnaglib.transforms.represent import Representation
from rnaglib.transforms.transform import AnnotationTransform, Transform
from rnaglib.dataset import RNADataset
from rnaglib.utils import dump_json, load_graph

from RNAcoder.constants import RNATOM37, RESIDUE_TYPE, base_pair_labels
from RNAcoder.utils import rectify_nt_type, build_frame, transform_coords, pyg_from_flat, build_pt, graph_tensors_to_atom37_arrays, backbone_only_flat_filter

current_dir = os.path.dirname(os.path.abspath(__file__))


def mirror_lw(lw: str) -> str:
    """LW family of the same base pair read in the other direction: cWH <-> cHW, tSW <-> tWS, cWW -> cWW."""
    return lw[0] + lw[2] + lw[1]


def consistent_base_pair_labels(labels: dict[tuple[str, str], set[str]]) -> dict[tuple[str, str], str]:
    """One LW family per directed residue pair, such that the two directions of a pair are always mirrors.

    ``labels`` maps each directed pair ``(i, j)`` to the LW families annotated on the ``i -> j`` edges. A residue
    pair can carry several families (FR3D annotates e.g. both cWH and cHW when each base pairs its Watson-Crick
    edge with the other's Hoogsteen edge), and a dataset sample holds one label per direction. Picking the label
    of whichever edge comes last can give cWH in both directions. Here the pair's label is chosen once, on the
    orientation whose first residue name sorts first: the smallest family annotated in that direction whose
    mirror is annotated in the other direction (else the smallest candidate from either direction); the other
    direction gets its mirror. Deterministic and independent of edge order.
    """
    chosen: dict[tuple[str, str], str] = {}
    for u, v in labels:
        a, b = (u, v) if str(u) <= str(v) else (v, u)
        if (a, b) not in chosen:
            fwd, rev = labels.get((a, b), set()), labels.get((b, a), set())
            candidates = fwd | {mirror_lw(lw) for lw in rev}
            matched = {lw for lw in fwd if mirror_lw(lw) in rev}
            chosen[(a, b)] = min(matched or candidates)
    return {(u, v): (chosen[(u, v)] if (u, v) in chosen else mirror_lw(chosen[(v, u)])) for u, v in labels}


def _base_pair_edges(rna_graph) -> list[tuple[str, str, dict]]:
    """Base-pair edges of an rnaglib (multi)graph, one per directed residue pair, with mirror-consistent LW
    (see :func:`consistent_base_pair_labels`). Keeps the graph's edge order."""
    labels: dict[tuple[str, str], set[str]] = {}
    for u, v, d in rna_graph.edges(data=True):
        if u != v and d.get("LW") in base_pair_labels:
            labels.setdefault((u, v), set()).add(d["LW"])
    lw_of = consistent_base_pair_labels(labels)
    return [(u, v, {"LW": lw}) for (u, v), lw in lw_of.items()]


def _residue_candidates(rna_graph) -> list[tuple[str, str | None, dict]]:
    """Candidate samples of the ``residues`` dataset, as ``(residue, downstream_neighbour, data)`` tuples.

    Residues with an outgoing B35 edge (to their 3' neighbour) come first, in the graph's edge order
    -- exactly the samples, and the order, of the former B35-edge enumeration -- with that edge's data
    and the neighbour as second element (the "backbone" residue frame takes its z-axis from the
    neighbour's P). Every other residue of the graph (a chain's 3'-terminal residue, the residue
    before a chain break, an isolated residue) follows, in the graph's node order, with ``None`` as
    neighbour (so every residue is a candidate at least once): a residue sample only holds the residue's own atoms, so the neighbour is needed only
    when the canonicalization frame needs it, and these residues are no longer dropped otherwise.
    """
    candidates = []
    covered = set()
    for u, v, d in rna_graph.edges(data=True):
        if d.get("LW") == "B35":
            candidates.append((u, v, d))
            covered.add(u)
    for n in rna_graph.nodes():
        if n not in covered:
            candidates.append((n, None, {}))
    return candidates


class ResiduePairDataset(Dataset):
    """This class is the main object to hold base pair data, and is compatible with Pytorch Dataset.

    A key feature is a bidict that holds a mapping between RNA names and their index in the dataset.
    This allows for constant time access to an RNA with a given name.

    The RNAs contained in a ResiduePairDataset can either live in the memory, or be specified as files.
    In the latter case, a ResiduePairDataset can be seen as an ordered list of file in a given directory.
    One can put a dataset in memory by calling to_memory()

    Once a dataset is built, you can save it, subset it and access its elements by name or by index.

    :param rnas: For use in memory, list of RNA objects represented as networkx graphs.
    :param dataset_path: If using filenames, this is the path to the folder containing the graphs to load.
    :param version: If using filenames, and no dataset_path is provided, this is the version of the RNA dataset
     download that will be used, and set as dataset_path
    :param redundancy: same as version, sets the redundancy mode to use if neither rnas nor dataset_path is provided.
    :param rna_id_subset: List of graphs filenames to grab in the dataset_path to keep instead of using all available.
    :param recompute_mapping: When loading a dataset, you can choose to use an existing bidict_mapping
    (for instance if some graphs are irrelevant)
    :param in_memory: When loading a dataset from files, you can choose to load the data in memory by setting
    in memory to true
    :param debug: if True, will only report 50 items
    :param get_pdbs: if True, will also fetch the corresponding structures.
    :param multigraph: Whether to load RNAs as multi-graphs or simple graphs. Multigraphs can have
                      backbone and base pairs between the same two residues.
    :param transforms: An optional list of transforms to apply to rnas before calling the features computer and
    the representations in get_item
    :param features_computer: A FeaturesComputer object, useful to transform raw RNA data into tensors.
    :param representations: List of :class:`~rnaglib.representations.Representation` objects to
                          apply to each item.
    :param pair_type: string that can be equal to base_pairs, backbone, residues or nucleotide_pairs. Precises
    whether to encode base pairs, dinucleotides, individual residues, or geometric nucleotide pairs,
    default base_pairs. Unlike base_pairs (which only keeps FR3D-annotated Leontis-Westhof edges),
    nucleotide_pairs enumerates every pair of residues that (a) are NOT sequence-consecutive (no B35/B53 edge
    between them) and (b) have a C1'-C1' distance below ``nucleotide_pair_threshold``, regardless of whether
    rnaglib/FR3D annotated an interaction between them. This is a superset of base pairs that also captures
    stacking, base-sugar, and base-phosphate interactions, and does not depend on FR3D annotation quality.
    :param nucleotide_pair_threshold: for pair_type="nucleotide_pairs", the C1'-C1' distance (in Angstrom)
    below which two non-consecutive residues are considered a candidate pair. Default 12.0, chosen to be
    generous enough to include every Leontis-Westhof base-pair family (canonical WC C1'-C1' is ~10.4 A;
    non-canonical families range up to ~12 A) plus some margin for geometric distortion in predicted
    structures, while still bounding the combinatorial blow-up on large RNAs. Ignored for other pair_type
    values.
    :param nucleotide_pair_min_distance: for pair_type="nucleotide_pairs", the C1'-C1' distance (in
    Angstrom) below which a candidate pair is dropped as a data artifact rather than a real interaction.
    Default 4.0. Real, distinct nucleotide pairs never get this close (even the tightest documented LW
    base-pair families bottom out around 8 A C1'-C1'; two genuinely distinct sugar rings sterically clash
    well before 4 A) -- values found this close are duplicate/near-duplicate residue positions, chiefly
    from crystallographic/NCS symmetry copies or multi-copy biological assemblies (verified: 0.0-3.0 A is
    a small, sharply-separated cluster including many exact-0.0 A duplicates; 4.0+ A is broadly distributed
    across most RNAs in the corpus and matches expected stacking/base-sugar/base-phosphate geometry). Left
    unfiltered, these near-zero-distance pairs produce a near-zero atom-atom edge vector when the pair's
    atoms are later fed through an equivariant encoder (equiformerv3), which crashes
    RNAcoder.utils.equiformerv3.edge_rot_mat.init_edge_rot_mat's degeneracy assertion. Applied via C1'-C1'
    distance regardless of ``nucleotide_pair_criterion`` -- it is a residue-duplication check, not a
    statement about which criterion selects genuine interactions. Ignored for other pair_type values.
    :param nucleotide_pair_criterion: for pair_type="nucleotide_pairs", how a candidate pair is selected.
    ``"c1_distance"`` (default): C1'-C1' distance below ``nucleotide_pair_threshold`` (see above).
    ``"atom_contact"``: at least one heavy atom in residue i is within ``nucleotide_pair_contact_distance``
    Angstrom of some heavy atom in residue j -- a direct, all-atom contact criterion independent of any
    single representative atom, at the cost of an O(atoms_i * atoms_j) distance computation per candidate
    (still cheap: ~20-25 heavy atoms per residue).
    :param nucleotide_pair_contact_distance: for ``nucleotide_pair_criterion="atom_contact"``, the
    inter-atom distance (Angstrom) below which two residues are considered in contact. Default 4.0.
    :param nucleotide_pair_coarse_radius: for ``nucleotide_pair_criterion="atom_contact"``, the C1'-C1'
    radius (Angstrom) used to build the candidate set via KD-tree *before* the precise all-atom check, to
    keep it tractable on large RNAs. Must generously bound the worst case: two residues can have atoms
    within ``nucleotide_pair_contact_distance`` of each other while their C1' atoms are much further apart
    (each residue's own farthest heavy atom can sit ~6-8 A from its C1'). Default 20.0 (~8 + 4 + 8, rounded
    up). Purely a performance bound -- raising it only costs compute, never changes which pairs are
    selected; lowering it below the true worst case can silently miss genuine contacts.
    :param frame_type: for pair_type in {"residues", "backbone"}, which local reference frame to canonicalize
    coordinates into: "backbone" (origin/z-axis derived from the phosphate backbone, the default) or "base"
    (origin/z-axis derived from the nucleobase ring, same convention as base_pairs). Ignored when
    pair_type in {"base_pairs", "nucleotide_pairs"}, which always use the base-centric frame.
    :param nt_types: nucleotide types (``nt_full`` values) allowed to enter the dataset. Defaults to the 23
    RNATOM37-catalogued types (required for any encoder that needs the atom37 matrix — the default
    "transformer"/"painn"/"egnn" encoders and/or training). Pass ``"all"`` to additionally include residues
    with no RNATOM37 entry (novel/uncatalogued modifications): these get a graph-only representation (raw,
    un-canonicalized coordinates; atoms are still typed via ATOM_VOCAB where possible, else tagged as an
    "unknown atom") and are usable only for inference with a graph-based *equivariant* encoder
    (currently ``equiformerv3``) — they have no atom37 slot layout, so ``coords``/``atom_mask``/``atom_types``
    are all-empty placeholders for them. Under ``"all"``, local-frame canonicalization is skipped entirely
    for *every* residue (not just novel ones), since it's just a rigid rotation/translation and the target
    equivariant encoder's pooled output is provably invariant to both — this also lets residues that are
    missing an atom the frame would need (e.g. a chain's 5'-terminal residue, which has no phosphate for the
    backbone frame's origin) get embedded instead of being silently dropped.

    Examples:
    ---------
    Create a default dataset::
    >>> from rnaglib.dataset import RNADataset
    >>> dataset = BasePairDataset()

    Access the first item in the dataset::
    >>> dataset[0]

    Each item is a dictionary with the key 'rna' holding annotations as a networkx Graph.
    >>> dataset['rna'].nodes()
    >>> dataset['rna'].edges()

    Access an RNA by its PDBID::
    >>> dataset.get_pdbid('4nlf')

    .. Hint::
        Pass ``debug=True`` to ``RNADataset`` to quickly load a small dataset for testing.
    """

    def __init__(
        self,
        pair_type: str = "base_pairs",
        residue_pairs: list[nx.Graph] = None,
        residue_pair_dataset_path: str | os.PathLike = None,
        rna_dataset_path: str | os.PathLike = None,
        version="2.0.2",
        redundancy="all",
        rna_id_subset: list[str] = None,
        recompute_mapping: bool = True,
        in_memory: bool = None,
        features_computer: FeaturesComputer = None,
        representations: list[Representation] | Representation = None,
        debug: bool = False,
        get_pdbs: bool = True,
        multigraph: bool = False,
        transforms: list[Transform] | Transform = None, 
        nt_types: List[str] | Literal["all"] = list(RNATOM37.keys()),
        extension: str = ".json",
        graph_construction: str = "threshold",
        top_k: int = 16,
        threshold: float = 5.0,
        nucleotide_pair_threshold: float = 12.0,
        nucleotide_pair_min_distance: float = 4.0,
        nucleotide_pair_criterion: Literal["c1_distance", "atom_contact"] = "atom_contact",
        nucleotide_pair_contact_distance: float = 4.0,
        nucleotide_pair_coarse_radius: float = 20.0,
        use_pt_cache: bool = False,
        build_graph: bool = True,
        recompute: bool = False,
        complete_dataset: bool = False,
        compute_broad_atom_types: bool = False,
        frame_type: Literal["base", "backbone"] = "backbone",
        full_atom_type: bool = False,
        backbone_only: bool = False,
    ):
        self.transforms = [transforms] if transforms is not None and not isinstance(transforms, Iterable) else []
        self.multigraph = multigraph
        self.version = version

        if residue_pair_dataset_path is not None:
            self.residue_pair_dataset_path = residue_pair_dataset_path

        self.bidict_path = Path(residue_pair_dataset_path) / "bidict.json" if residue_pair_dataset_path is not None else None
        self.pair_type = pair_type
        self.redundancy = redundancy
        self.nt_types = nt_types
        self.extension = extension
        self.graph_construction = graph_construction
        self.top_k = top_k
        self.threshold = threshold
        self.nucleotide_pair_threshold = nucleotide_pair_threshold
        self.nucleotide_pair_min_distance = nucleotide_pair_min_distance
        self.nucleotide_pair_criterion = nucleotide_pair_criterion
        self.nucleotide_pair_contact_distance = nucleotide_pair_contact_distance
        self.nucleotide_pair_coarse_radius = nucleotide_pair_coarse_radius
        self.graph_details = self.top_k if self.graph_construction == "knn" else self.threshold
        self.timing_queue = None
        self.use_pt_cache = use_pt_cache
        self._pt_cache: dict[int, dict] = {}
        self.build_graph = build_graph
        self.recompute = recompute
        self.complete_dataset = complete_dataset
        self.compute_broad_atom_types = compute_broad_atom_types
        self.frame_type = frame_type
        self.full_atom_type = full_atom_type
        self.backbone_only = backbone_only
        
        if in_memory is not None and in_memory:
            self.in_memory = True
        else:
            self.in_memory = False

        if residue_pairs is None:

            retrieve_all_residue_pairs = True

            if residue_pair_dataset_path is None or not os.path.exists(residue_pair_dataset_path) or self.recompute or self.complete_dataset:

                self.rna_dataset = RNADataset(dataset_path=rna_dataset_path, redundancy=redundancy, rna_id_subset=rna_id_subset, recompute_mapping=recompute_mapping, in_memory=in_memory, features_computer=features_computer, representations=representations, debug=debug, get_pdbs=get_pdbs, multigraph=multigraph, transforms=transforms)
                existing_all_rna_names = self.rna_dataset.all_rnas.keys()

                if residue_pair_dataset_path is None:
                    self.residue_pair_dataset_path = Path(current_dir) / f"../../../data/{self.pair_type}_dataset_{self.redundancy}"
                    self.bidict_path = self.residue_pair_dataset_path / "bidict.json"

                if not os.path.exists(self.residue_pair_dataset_path) or self.recompute or self.complete_dataset:
                    Path(self.residue_pair_dataset_path).mkdir(parents=True, exist_ok=True)
                    retrieve_all_residue_pairs = False
                    self.all_residue_pairs = self.get_residue_pairs_and_save(existing_all_rna_names, dump_path=self.residue_pair_dataset_path, pair_type=self.pair_type, complete_dataset=self.complete_dataset)

            if retrieve_all_residue_pairs:
                with self.bidict_path.open() as f:
                    simple_dict = json.load(f)
                self.all_residue_pairs = bidict(simple_dict)

            # If debugging, only keep the first few
            if debug:
                nb_items_to_keep = min(50, len(self.all_residue_pairs))
                self.all_residue_pairs = bidict(
                    {rna: i for idx, (rna, i) in enumerate(self.all_residue_pairs.items()) if idx < nb_items_to_keep}
                )

            if in_memory is not None and in_memory:
                self.to_memory()
            else:
                self.residue_pairs = None
                self.in_memory = False
        else:
            # handle default choice
            self.in_memory = in_memory if in_memory is not None else True
            assert self.in_memory, (
                "Conflicting arguments: if an RNADataset is instantiated with a list of graphs, "
                "it must use 'in_memory=True'"
            )
            self.residue_pairs = residue_pairs
            self.structures_path = None

            # Here we assume that rna lists contain a relevant rna.name field, which is the case for defaults
            all_residue_pair_names = [residue_pair.name for residue_pair in residue_pairs]
            assert "" not in all_residue_pair_names, "Empty RNA name found"
            assert len(all_residue_pair_names) == len(
                residue_pairs,
            ), "When creating a ResiduePairDataset from residue pairs, please use uniquely named networkx graphs"
            self.all_residue_pairs = bidict({residue_pair.name: i for i, residue_pair in enumerate(residue_pairs)})

        # Now that we have the raw data setup, let us set up the features we want to be using:
        self.features_computer = FeaturesComputer() if features_computer is None else features_computer

        # Finally, let us set up the list of representations that we will be using
        if representations is None:
            self.representations = []
        elif not isinstance(representations, list):
            self.representations = [representations]
        else:
            self.representations = representations

    def __len__(self):
        """Return the length of the current dataset."""
        return len(self.all_residue_pairs)

    def __getitem__(self, idx):
        t_total = time.perf_counter()
        timings = {}
    
        if idx >= len(self):
            raise IndexError
    
        residue_pair_name = self.all_residue_pairs.inv[idx]
        residue_list = residue_pair_name.split("_") if self.pair_type != "residues" else [residue_pair_name]
        rna_name = residue_pair_name.split(".")[0]
        nx_path = npz_path = pt_path = None
    
        if getattr(self, "residue_pair_dataset_path", None) is not None:
            base    = Path(self.residue_pair_dataset_path) / rna_name / residue_pair_name
            nx_path  = Path(f"{base}{self.extension}")
            pt_path  = Path(f"{base}_{self.graph_construction}_{self.graph_details}.pt")
        else:
            raise ValueError("residue_pair_dataset_path must be provided")
    
        if pt_path.exists():   

            # Cache hit
            if self.use_pt_cache and idx in self._pt_cache:
                bundle = self._pt_cache[idx]
            else:
                bundle = torch.load(pt_path, weights_only=True)
                if self.use_pt_cache:
                    self._pt_cache[idx] = bundle   # store for subsequent epochs
    
            pos_flat, x_flat, residue_membership, edge_index = (
                bundle["pos_flat"], bundle["x_flat"], bundle["residue_membership"], bundle["edge_index"]
            )
            if self.backbone_only:
                # Restrict both the PyG graph and the dense atom37 view to the sugar-phosphate
                # backbone + glycosidic-bond atom (see BACKBONE_ONLY_RNATOM37_RANKS). Filtering the
                # shared flat tensors once keeps both representations consistent.
                pos_flat, x_flat, residue_membership, edge_index = backbone_only_flat_filter(
                    pos_flat=pos_flat,
                    x_flat=x_flat,
                    residue_membership=residue_membership,
                    edge_index=edge_index,
                    residue_types=bundle["residue_types"],
                )

            pyg_graph = pyg_from_flat(
                pos_flat=pos_flat,
                x_flat=x_flat,
                residue_membership=residue_membership,
                edge_index=edge_index,
                full_atom_type=self.full_atom_type,
            ) if self.build_graph else None

            atom37_coords_np, atom_mask_np, atom_types_np, broad_atom_types_np = graph_tensors_to_atom37_arrays(
                pos_flat=pos_flat,
                x_flat=x_flat,
                residue_membership=residue_membership,
                residue_types=bundle["residue_types"],
                compute_broad_atom_types=self.compute_broad_atom_types,
            )

            atom37_coords     = torch.from_numpy(atom37_coords_np)
            atom_mask  = torch.from_numpy(atom_mask_np)
            atom_types = torch.from_numpy(atom_types_np)
            broad_atom_types = torch.from_numpy(broad_atom_types_np) if broad_atom_types_np is not None else None

            result = {
                "graph_path":       nx_path,
                "coords":           atom37_coords,
                "atom_mask":        atom_mask,
                "atom_types":       atom_types,
                "broad_atom_types": broad_atom_types,
                "residue_types":    bundle["residue_types"],
                "graph":            pyg_graph,
            }
        
        else:
            raise ValueError(f"{pt_path} does not exist")
    
        return result
    
    def _get_nucleotide_pair_candidates(self, rna_graph):
        """Enumerate residue-pair candidates for pair_type="nucleotide_pairs".

        Returns an iterable of ``(residue_i, residue_j, data)`` tuples (same shape as
        ``rna_graph.edges(data=True)``) for every pair of residues that (a) have a
        C1'-C1' distance below ``self.nucleotide_pair_threshold`` and (b) are not
        sequence-consecutive (no B35/B53 edge between them). ``data`` carries the
        underlying FR3D annotation if one happens to exist between the pair (e.g. the
        pair is also a genuine base pair), plus the computed "c1_distance", so that
        base pairs, stacking, base-sugar and base-phosphate interactions all end up in
        the same broader, FR3D-annotation-independent dataset.

        Uses a KD-tree (rather than a dense pairwise distance matrix) so this stays
        tractable on the largest RNAs (e.g. ribosomal subunits with thousands of
        residues) in the dataset.

        Nodes are visited in canonical (chain, resnum) order -- the same order
        RNAcoder.GNN.rnacoder_graph.RNAcoderGraphRepresentation's node_map uses --
        so that ``scipy.spatial.cKDTree.query_pairs``' ``i < j`` index convention
        yields the same ``residue_i_residue_j`` pair name here (used as the token
        dict key when this encoder's GNN-tasks embeddings are computed) as that
        class reconstructs at downstream-task eval time. Iterating the graph's own
        (arbitrary) node order would let the two sides disagree on which residue
        comes first for a given pair, turning half of all lookups into silent
        "missing embedding" misses.
        """
        node_ids = []
        c1_coords = []
        for node_id, ndata in sorted(
            rna_graph.nodes(data=True), key=lambda item: (item[0].split('.')[1], item[0].split('.')[2])
        ):
            c1 = ndata.get("heavy_atoms", {}).get("C1'")
            if c1 is not None:
                node_ids.append(node_id)
                c1_coords.append(c1)

        if len(node_ids) < 2:
            return []

        c1_coords = np.asarray(c1_coords, dtype=float)
        tree = cKDTree(c1_coords)
        candidate_idx_pairs = tree.query_pairs(r=self.nucleotide_pair_threshold)

        backbone_pairs = {
            frozenset((u, v)) for u, v, d in rna_graph.edges(data=True) if d.get("LW") in ("B35", "B53")
        }

        candidates = []
        for i, j in candidate_idx_pairs:
            residue_i, residue_j = node_ids[i], node_ids[j]
            if frozenset((residue_i, residue_j)) in backbone_pairs:
                continue
            dist = float(np.linalg.norm(c1_coords[i] - c1_coords[j]))
            if dist < self.nucleotide_pair_min_distance:
                # Duplicate/near-duplicate residue position (crystallographic/NCS symmetry
                # copy), not a real interaction -- see nucleotide_pair_min_distance docstring.
                continue
            edge_data = dict(rna_graph.get_edge_data(residue_i, residue_j) or {})
            edge_data["c1_distance"] = dist
            candidates.append((residue_i, residue_j, edge_data))
        return candidates

    def _get_nucleotide_pair_candidates_atom_contact(self, rna_graph):
        """Enumerate residue-pair candidates for pair_type="nucleotide_pairs" with
        nucleotide_pair_criterion="atom_contact": every pair of non-consecutive residues with at
        least one heavy atom in residue i within nucleotide_pair_contact_distance Angstrom of some
        heavy atom in residue j -- a direct all-atom contact test, independent of any single
        representative atom (unlike the C1'-C1' criterion above).

        Uses the same C1'-C1' KD-tree as the c1_distance criterion purely to bound the candidate
        set (radius nucleotide_pair_coarse_radius, generous enough that no genuine atom-contact
        pair is excluded -- see that parameter's docstring), then does the precise O(atoms_i *
        atoms_j) distance check per candidate. Still applies the same C1'-C1' nucleotide_pair_min_distance
        de-duplication guard as the c1_distance criterion: it flags residue-position duplicates
        (crystallographic/NCS symmetry copies), not genuine interactions, independent of which
        selection criterion is used downstream of it.
        """
        node_ids = []
        c1_coords = []
        heavy_atom_coords: dict[str, np.ndarray] = {}
        for node_id, ndata in sorted(
            rna_graph.nodes(data=True), key=lambda item: (item[0].split('.')[1], item[0].split('.')[2])
        ):
            heavy = ndata.get("heavy_atoms", {})
            c1 = heavy.get("C1'")
            if c1 is None:
                continue
            node_ids.append(node_id)
            c1_coords.append(c1)
            heavy_atom_coords[node_id] = np.asarray(
                [xyz for xyz in heavy.values() if xyz is not None], dtype=float
            )

        if len(node_ids) < 2:
            return []

        c1_coords = np.asarray(c1_coords, dtype=float)
        tree = cKDTree(c1_coords)
        candidate_idx_pairs = tree.query_pairs(r=self.nucleotide_pair_coarse_radius)

        backbone_pairs = {
            frozenset((u, v)) for u, v, d in rna_graph.edges(data=True) if d.get("LW") in ("B35", "B53")
        }

        candidates = []
        for i, j in candidate_idx_pairs:
            residue_i, residue_j = node_ids[i], node_ids[j]
            if frozenset((residue_i, residue_j)) in backbone_pairs:
                continue
            dist = float(np.linalg.norm(c1_coords[i] - c1_coords[j]))
            if dist < self.nucleotide_pair_min_distance:
                # Duplicate/near-duplicate residue position (crystallographic/NCS symmetry
                # copy) -- see nucleotide_pair_min_distance docstring. This check is on C1'-C1'
                # distance regardless of nucleotide_pair_criterion, since it flags residue-level
                # duplication, not the atom-contact criterion itself.
                continue
            atoms_i, atoms_j = heavy_atom_coords[residue_i], heavy_atom_coords[residue_j]
            if len(atoms_i) == 0 or len(atoms_j) == 0:
                continue
            dmat = np.linalg.norm(atoms_i[:, None, :] - atoms_j[None, :, :], axis=-1)
            min_atom_dist = float(dmat.min())
            if min_atom_dist >= self.nucleotide_pair_contact_distance:
                continue
            edge_data = dict(rna_graph.get_edge_data(residue_i, residue_j) or {})
            edge_data["c1_distance"] = dist
            edge_data["min_atom_distance"] = min_atom_dist
            candidates.append((residue_i, residue_j, edge_data))
        return candidates

    def get_residue_pairs_and_save(self, all_rna_names, dump_path, pair_type="base_pairs", verbose=False, recompute=True, complete_dataset=False):
        """Extract lists of base pairs from a list of RNAs

        :param List[str] rnas: list of the names of the RNAs whose base pairs should be included in the dataset
        returns: list[tuple(str)]
        """
        assert pair_type in ["base_pairs","residues","backbone","nucleotide_pairs"], f"Unsupported value for pair_type:{pair_type}. Supported values for pair_type: backbone, base_pairs, residues, and nucleotide_pairs"
        all_residue_pairs = []
        missing_residue_pairs = []
        sampling_index = {}

        if self.in_memory:
            return self.all_residue_pairs

        dump_bidict = Path(dump_path) / "bidict.json"
        dump_missing_residues_list = Path(dump_path) / "missing_residues.json"
        previously_seen_rna_names = set()
        if complete_dataset:
            with open(dump_bidict, "r") as js:
                previous_residue_pair_dict = json.load(js)
            with open(dump_missing_residues_list, "r") as js:
                previous_missing_residues_list = json.load(js)
            # RNAs already fully processed and flushed to disk by a previous run don't need their
            # graph reloaded or their edges re-walked (only the per-pair pt-file write is skipped
            # below): every pair they produced is already in bidict.json, and every RNA that failed
            # to load is already recorded in missing_residues.json.
            previously_seen_rna_names = {name.split(".")[0] for name in previous_residue_pair_dict} | set(
                previous_missing_residues_list
            )

        for rna_name in all_rna_names:
            if complete_dataset and rna_name in previously_seen_rna_names:
                continue
            try:
                rna = self.rna_dataset.get_pdbid(rna_name)
            except:
                missing_residue_pairs.append(rna_name)
                continue
            rna_graph = rna["rna"]
            rna_graph.name = rna_name
            dump_folder = Path(dump_path) / f"{rna_name}"

            if pair_type == "nucleotide_pairs":
                edge_iterable = (
                    self._get_nucleotide_pair_candidates_atom_contact(rna_graph)
                    if self.nucleotide_pair_criterion == "atom_contact"
                    else self._get_nucleotide_pair_candidates(rna_graph)
                )
            elif pair_type == "base_pairs":
                # one sample per directed pair, both directions labelled with mirror LW families
                edge_iterable = _base_pair_edges(rna_graph)
            elif pair_type == "residues":
                # one candidate per residue, not per B35 edge: residues with no downstream
                # B35 neighbour (3'-terminal, before a chain break) are kept too
                edge_iterable = _residue_candidates(rna_graph)
            else:
                edge_iterable = rna_graph.edges(data=True)

            for edge in edge_iterable:

                lw = edge[2].get("LW", "")
                is_backbone = lw in ("B35", "B53")
                is_base_pair = lw in base_pair_labels

                if pair_type == "backbone" and lw != "B35":
                    continue

                elif pair_type == "base_pairs" and not is_base_pair:
                    continue

                # nucleotide_pairs candidates are already filtered (non-consecutive,
                # within nucleotide_pair_threshold) by _get_nucleotide_pair_candidates
                # above -- keep every one of them, annotated or not.

                # residue_j is None for a "residues" candidate with no downstream B35 neighbour
                residue_i, residue_j = edge[0], edge[1]

                # discard self-pairs (if any)
                if residue_i == residue_j:
                    continue

                # Under nt_types="all" this whole dataset is graph-only (see skip_frame below).
                skip_frame = self.nt_types == "all"
                # Whether residue_j takes part in the sample: always for a pair, and for a
                # "residues" sample (which holds residue_i's atoms only) just when its backbone
                # frame needs residue_j's P for the z-axis. A residue whose sample doesn't need
                # residue_j is thus neither dropped for lacking a downstream neighbour nor for
                # that neighbour's type/atoms.
                needs_j = pair_type != "residues" or (not skip_frame and self.frame_type == "backbone")
                if needs_j and residue_j is None:
                    continue

                nt_i = rna_graph.nodes[residue_i].get("nt_full", None)
                nt_j = rna_graph.nodes[residue_j].get("nt_full", None) if needs_j else None

                if self.nt_types != "all" and (nt_i not in self.nt_types or (needs_j and nt_j not in self.nt_types)):
                    continue

                # The sample's subgraph holds residue_j only when the sample needs it, so that a
                # residue sample's metadata (is_modified below) describes residue_i alone instead of
                # also flagging a residue next to a modified neighbour.
                pair_nodes = [residue_i, residue_j] if needs_j else [residue_i]
                residue_pair_graph = rna_graph.subgraph(pair_nodes).copy()
                node_i = residue_pair_graph.nodes[residue_i]
                node_j = residue_pair_graph.nodes[residue_j] if needs_j else {}

                heavy_i = node_i.get("heavy_atoms", {})
                heavy_j = node_j.get("heavy_atoms", {})


                nt_type_i = rectify_nt_type(node_i)
                nt_type_j = rectify_nt_type(node_j) if needs_j else None

                # nt_types="all" lets residues with no RNATOM37 entry through the filter above;
                # rectify_nt_type returns None for these (and, defensively, for the rare known-type
                # residue whose atom composition doesn't match any catalogued pattern either).
                # Outside "all" mode this should not happen — skip rather than crash downstream.
                if self.nt_types != "all" and (nt_type_i is None or (needs_j and nt_type_j is None)):
                    continue

                # Under nt_types="all" this whole dataset is graph-only and usable only for
                # inference with a graph-based *equivariant* encoder (see the nt_types docstring
                # above). Building a local reference frame is just a rigid rotation+translation
                # of the residue (or pair), and that encoder's pooled output is provably
                # invariant to both, so the frame is unneeded overhead here — skip it for every
                # residue, not only ones whose type is unresolved. This also means a frame's
                # atom requirements (e.g. "P" for the backbone frame's origin, missing at a
                # chain's 5'-terminal residue) are no longer needed, so those residues can be
                # embedded too instead of being silently dropped. (skip_frame is set above.)

                if skip_frame:
                    required_atoms_i = set()
                    required_atoms_j = set()
                elif pair_type in ("base_pairs", "nucleotide_pairs") or self.frame_type == "base":
                    required_atoms_i = {RNATOM37[nt_type_i][13]}
                    required_atoms_j = set()

                    if RESIDUE_TYPE[nt_type_i]=="purine":
                        required_atoms_i.update(["C2", "N3", "C4", RNATOM37[nt_type_i][20], RNATOM37[nt_type_i][13]])

                    else:
                        required_atoms_i.update([RNATOM37[nt_type_i][26], RNATOM37[nt_type_i][33], RNATOM37[nt_type_i][28]])

                else:
                    required_atoms_i = {"P", "C1'"}
                    required_atoms_j = {"P"}

                if not all(k in heavy_i for k in required_atoms_i) or not all(k in heavy_j for k in required_atoms_j):
                    continue

                # A skipped frame has no atom-name requirement above (no frame to build), but
                # still needs at least one atom per residue to produce a non-empty representation.
                if skip_frame and (not heavy_i or (pair_type in ("base_pairs", "backbone", "nucleotide_pairs") and not heavy_j)):
                    continue

                data_in_i = copy.deepcopy(residue_pair_graph)

                if skip_frame:
                    # No canonical frame available: pass raw (global-frame) coordinates through
                    # unmodified for both residues, rather than transforming only one side.
                    data_in_i.nodes[residue_i]['heavy_atoms_local'] = dict(node_i['heavy_atoms'])
                    data_in_i.nodes[residue_i]['rectified_nt_full'] = nt_type_i

                    if pair_type in ["base_pairs", "backbone", "nucleotide_pairs"]:
                        data_in_i.nodes[residue_j]['heavy_atoms_local'] = dict(node_j['heavy_atoms'])
                        data_in_i.nodes[residue_j]['rectified_nt_full'] = nt_type_j
                else:
                    frame_i = build_frame(node_i, node_j, nt_type_i, pair_type, self.frame_type)

                    # Transform both residues using Frame i's origin and axes
                    data_in_i.nodes[residue_i]['heavy_atoms_local'] = transform_coords(
                        node_i['heavy_atoms'], frame_i['origin'], frame_i['axes']
                    )
                    data_in_i.nodes[residue_i]['rectified_nt_full'] = nt_type_i

                    if pair_type in ["base_pairs", "backbone", "nucleotide_pairs"]:
                        data_in_i.nodes[residue_j]['heavy_atoms_local'] = transform_coords(
                            node_j['heavy_atoms'], frame_i['origin'], frame_i['axes']
                        )
                        data_in_i.nodes[residue_j]['rectified_nt_full'] = nt_type_j

                residue_pair_name = f'{residue_i}_{residue_j}' if pair_type in ["base_pairs", "backbone", "nucleotide_pairs"] else residue_i

                pt_path = dump_folder / f"{residue_pair_name}_{self.graph_construction}_{self.graph_details}.pt"

                # In complete_dataset (resume) mode, skip only this pair if it was already
                # built by a previous run, instead of skipping the whole RNA folder: a run
                # can be interrupted partway through an RNA's edges, and checking folder
                # existence alone would then leave it permanently incomplete.
                if complete_dataset and pt_path.exists():
                    continue

                # Create the folder where to dump pt, json, and npz files
                dump_folder.mkdir(exist_ok=True)

                # Save the .pt file for this reisude/residue pair
                torch.save(
                    build_pt(
                        data_in_i, residue_pair_name, self.pair_type, self.graph_construction, self.top_k, self.threshold
                    ),
                    pt_path,
                )

                # Add the residue/pair to the dictionary
                all_residue_pairs.append(residue_pair_name)
                sampling_index[residue_pair_name] = {"is_modified":any(data.get("is_modified", False) for _, data in residue_pair_graph.nodes(data=True))}
                # if base pair or nucleotide pair, add the Leontis-Westhof family (empty
                # string for nucleotide_pairs candidates with no FR3D-annotated interaction)
                if self.pair_type in ("base_pairs", "nucleotide_pairs"):
                    sampling_index[residue_pair_name]['LW'] = lw
                    if self.pair_type == "nucleotide_pairs":
                        sampling_index[residue_pair_name]['c1_distance'] = edge[2].get("c1_distance")
                        if self.nucleotide_pair_criterion == "atom_contact":
                            sampling_index[residue_pair_name]['min_atom_distance'] = edge[2].get("min_atom_distance")

                # if residue or backbone, add the secondary element (stem, loop, or tertiary contact point)
                else:
                    sampling_index[residue_pair_name]['secondary_element'] = node_i['secondary_element']


                # Store the nucleotide type(s)
                if self.pair_type in ["base_pairs", "backbone", "nucleotide_pairs"]:
                    sampling_index[residue_pair_name]['left_nt_type'] = nt_type_i
                    sampling_index[residue_pair_name]['right_nt_type'] = nt_type_j
                else:
                    sampling_index[residue_pair_name]["nt_type"] = nt_type_i
                    
        residue_pair_dict = {base_pair: i for i, base_pair in enumerate(all_residue_pairs)}
        if complete_dataset:
            offset = len(previous_residue_pair_dict)
            residue_pair_dict = previous_residue_pair_dict | {k: v + offset for k, v in residue_pair_dict.items()}
        with open(dump_bidict, "w") as js:
            json.dump(residue_pair_dict, js)

        dump_sampling_index = Path(dump_path) / "sampling_index.json"
        if complete_dataset:
            with open(dump_sampling_index, "r") as js:
                previous_sampling_index = json.load(js)
            sampling_index = previous_sampling_index | sampling_index
        with open(dump_sampling_index, "w") as js:
            json.dump(sampling_index, js)

        if complete_dataset:
            # Union, not intersection: an RNA missing in this run but not the previous one (or
            # vice versa) must still end up recorded as missing, since it's not being retried.
            missing_residue_pairs = list(set(missing_residue_pairs) | set(previous_missing_residues_list))
        with open(dump_missing_residues_list, "w") as f:
            json.dump(missing_residue_pairs, f)

        dump_metadata = Path(dump_path) / "metadata.json"
        metadata = {"threshold": self.threshold}
        if self.pair_type == "nucleotide_pairs":
            metadata["nucleotide_pair_criterion"] = self.nucleotide_pair_criterion
            metadata["nucleotide_pair_min_distance"] = self.nucleotide_pair_min_distance
            if self.nucleotide_pair_criterion == "atom_contact":
                metadata["nucleotide_pair_contact_distance"] = self.nucleotide_pair_contact_distance
                metadata["nucleotide_pair_coarse_radius"] = self.nucleotide_pair_coarse_radius
            else:
                metadata["nucleotide_pair_threshold"] = self.nucleotide_pair_threshold
        with open(dump_metadata, "w") as f:
            json.dump(metadata, f, indent=2)

        return bidict(residue_pair_dict)

    def get_by_name(self, rna_name):
        """Grab an RNA by its name."""
        rna_idx = self.all_rnas[rna_name]
        return self.__getitem__(rna_idx)

    def get_pdbid(self, pdbid):
        """Grab an RNA by its pdbid. Just a shortcut that includes a lower() call"""
        return self.get_by_name(pdbid.lower())

    def to_memory(self):
        """Make in_memory=True from a dataset not in memory."""

        if not hasattr(self, "residue_pairs"):

            self.residue_pairs = [load_graph(Path(self.residue_pair_dataset_path) / residue_names.split(".")[0] / f"""{residue_names.split("_")[0]}_{residue_names.split("_")[1]}.json""") for residue_names in self.all_residue_pairs]
            
            for residue_pair, residue_names in zip(self.residue_pairs, self.all_residue_pairs, strict=False):

                residue_pair.name = f"{residue_names[0]}_{residue_names[1]}"

            self.in_memory = True

    def check_consistency(self):
        """Make sure all RNAs actually present when in_memory is true."""
        if self.in_memory:
            assert list(self.all_residue_pairs) == [residue_pair.name for residue_pair in self.residue_pairs]
        else:
            print("Check consistency only works if in_memory is true.")

    def add_representation(self, representations: list[Representation] | Representation):
        """Add a representation object to dataset.

        Provided representations are added on the fly to the dataset.

        :param representations: List of ``Representation`` objects to add.

        """
        representations = [representations] if not isinstance(representations, list) else representations
        to_print = [repre.name for repre in representations] if len(representations) > 1 else representations[0].name
        print(f">>> Adding {to_print} to dataset representations.")

        # Remove old representations with the same name
        new_representations = set([repre.name for repre in representations])
        to_remove = {repr.name for repr in self.representations if repr.name in new_representations}
        if len(to_remove) > 0:
            print(f"Removing old representations of {to_remove} from existing representation to avoid clash")
            self.representations = [repr for repr in self.representations if not repr.name in to_remove]
        self.representations.extend(representations)

    def remove_representation(self, names):
        """Removes specified representation."""
        names = [names] if not isinstance(names, Iterable) else names
        for name in names:
            self.representations = [
                representation for representation in self.representations if representation.name != name
            ]

    def add_feature(
        self,
        feature: str | AnnotationTransform,
        feature_level: Literal["residue", "rna"] = "residue",
        *,  # enforce keyword only arguments
        is_input: bool = True,
        custom_encoders=None
    ):
        """Add a feature to the dataset for model training.

        If you pass a string,
        we use it to pull the feature from the RNA dictionary. If you pass an AnnotationTransform,
        we check if it has been applied already , if not apply it to store the annotation in the
        dataset and then use it as a feature.

        :param feature: Can be a string representing a key in the RNA dict or an AnnotationTransform.
        :param feature_level: Residue-level (`residue`), or RNA-level (`rna`) feature.
        :param is_input: Are you using the feature on the input side (`True`) or as a prediction target (`False`)?
        """
        feature_name = feature
        custom_encoders = {} if custom_encoders is None else custom_encoders
        # using an existing key in the RNA dictionary as feature
        if isinstance(feature, Transform):
            # check if transform has already been applied
            g = self[0]["rna"]
            node = next(iter(g.nodes))
            feature_exists = False

            if feature_level == "residue" and g.nodes[node].get(feature.name) is not None:
                feature_exists = True

            if feature_level == "rna" and g.graph.get(feature.name) is not None:
                feature_exists = True

            # Only apply transform if it hasn't been applied yet
            if not feature_exists:
                feature(self)

            feature_name = feature.name
            custom_encoders[feature_name]= feature.encoder

        self.features_computer.add_feature(
            feature_names=feature_name,
            feature_level=feature_level,
            input_feature=is_input,
            custom_encoders=custom_encoders,
        )

    def subset(self, list_of_ids=None, list_of_names=None):
        """Create another dataset with only the specified graphs.

        :param list_of_names: a list of rna residue or residue pair names (no extension is expected)
        :param list_of_ids: a list of rna residue or residue pair ids
        :return: An ResiduePairDataset with only the specified graphs/ids
        """
        # You can't subset on both simultaneously
        assert list_of_ids is None or list_of_names is None

        if list_of_names is not None:
            existing_names = set(self.all_residue_pairs.keys())
            list_of_ids = [self.all_residue_pairs[name] for name in list_of_names if name in existing_names]
        else:
            existing_ids = set(self.all_residue_pairs.values())
            list_of_ids = [id_rna for id_rna in list_of_ids if id_rna in existing_ids]

        # Copy existing dataset, avoid expensive deep copy of rna residues/pairs if in memory
        temp = self.residue_pairs
        self.residue_pairs = None
        subset = copy.deepcopy(self)
        self.residue_pairs = temp

        # Subset the bidict of names and the rna residues/pairs  if in_memory
        if self.in_memory:
            subset.residue_pairs = [self.residue_pairs[i] for i in list_of_ids]
        subset_names = [self.all_residue_pairs.inv[i] for i in list_of_ids]
        subset.all_residue_pairs = bidict({residue_pair: i for i, residue_pair in enumerate(subset_names)})

        return subset

    def save(self, dump_path, *, recompute=False, verbose=True):
        """Save a local copy of the dataset."""
        print(f"dumping {len(self.all_residue_pairs)} RNA residue pairs")
        Path(dump_path).mkdir(parents=True, exist_ok=True)

        dump_bidict = Path(dump_path) / "bidict.json"

        with open(dump_bidict, "w") as js:
            json.dump(dict(self.all_residue_pairs), js)

        # Check if all files are already there
        existing_files = set(os.listdir(dump_path))
        to_dump = set([f"{residue_pair}.json" for residue_pair in self.all_residue_pairs.keys()])
        if to_dump.issubset(existing_files) and not recompute:
            if verbose:
                print('files already exist, set "recompute=True" to overwrite')
        for residue_pair_name, i in self.all_residue_pairs.items():

            if self.in_memory:
                residue_pair_graph = self.residue_pairs[i]
            else:
                raise ValueError(f"Only use save if in_memory=True")

            dump_json(Path(dump_path) / f"{residue_pair_name}.json", residue_pair_graph)
    def clear_pt_cache(self):
        """Release all cached .pt bundles from RAM."""
        self._pt_cache.clear()
