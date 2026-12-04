"""RNAcoder GVP graph representation.

Converts an RNA networkx graph into a PyG ``Data`` object with GVP-style
(scalar, vector) node and edge features, for consumption by rnaglib's
``GVPModel`` (``rnaglib.learning.gvp.GVPModel``).

Why not rnaglib's own ``GVPGraphRepresentation``
-------------------------------------------------
rnaglib's stock ``GVPGraphRepresentation`` reads backbone bead coordinates
off per-atom ``xyz_<atom>`` node attributes (via
``rnaglib.algorithms.get_backbone_coords``). This project's all-atom RNA
graphs (e.g. ``data/all_atom_graphs_all_rnaglib/``) only carry a single
``heavy_atoms`` dict per node (``atom_name -> [x, y, z]``) plus
``xyz_centroid`` — there is no ``xyz_P``/``xyz_C4'``/etc. — so the stock
representation raises a ``KeyError`` on this repo's graphs. This class reads
coordinates from ``heavy_atoms`` instead, exactly like
``RNAcoder.GNN.rnacoder_graph.RNAcoderGraphRepresentation`` and
``RNAcoder.utils.frame_utils.build_frame`` already do.

Graph construction
-------------------
Nodes are residues; edges are exactly the base-pair + backbone (B35/B53) edges
used by the 2D/2.5D/2.75D RNAcoder GNN path. Which LW families count as
distinct edge *types* is controlled by ``edge_map``, exactly like that path's
own ``edge_map`` choice: the default ``RNACODER_EDGE_MAP`` ("2.75D" scheme)
collapses all 18 detailed Leontis-Westhof families into a single
``base_pair`` type, giving 3 edge types (``B53``, ``B35``, ``base_pair`` —
matching ``NUM_UNIQUE_EDGE_ATTRS["2.75D"]``); passing
``GRAPH_KEYS["edge_map"][TOOL]`` / ``EDGE_MAP_RGLIB`` instead (the "2.5D"
scheme) keeps all 20 classes distinct. Since GVP has no per-relation weight
matrices, this only changes the width of the optional one-hot edge-type
feature (see ``onehot_edge_attr``) — everything else about the graph is
identical either way. Both directions of every backbone bond and base pair
are kept as separate directed edges (as already stored on the underlying
networkx graph), so no explicit ``to_undirected``/coalescing is needed.

Node coordinate
-----------------
Each residue's position is the coordinate of ``RNATOM37[nt_type][13]`` —
the atom attached to C1', generally N1 for pyrimidines / N9 for purines
(the same atom used as the local frame origin in
``RNAcoder.utils.frame_utils.build_frame``).

Missing coordinates
---------------------
A residue's origin atom can be unavailable either because its ``nt_type``
isn't in the RNATOM37 catalogue at all, or because that specific atom is
absent from ``heavy_atoms`` (e.g. unresolved in the crystal structure).
Such residues are *not* dropped from the graph: their coordinate is their
C4' or else P atom (``MISSING_COORD_FALLBACK_ATOMS``), or a placeholder
(``MISSING_COORD_FILL_VALUE`` on every axis) from which their vector features
(their own forward/reverse vectors, and the unit vector and RBF distance of
any incident edge) are computed like any other, and a dedicated
``missing_coord`` binary flag is appended to their node (and incident
edges') scalar features so the model can tell the placeholder apart. Zeroing
those vectors instead leaves whole clusters of missing residues with
all-zero vector channels through every layer, which makes the GVP vector
LayerNorm blow gradients up to inf/NaN.

RNAcoder token features
--------------------------
``use_residue_tokens`` swaps the node scalar features from an ``nt_code``
one-hot to the RNAcoder residue-autoencoder embedding (looked up the same
way ``RNAcoderGraphRepresentation`` does, keyed by node id under
``residue_tokens_path/<pdbid>/residues.pt``). ``use_base_pair_tokens`` /
``use_backbone_tokens`` add the RNAcoder base-pair/backbone embeddings as
edge scalar features on the corresponding edges only (zero-token elsewhere,
same convention as ``RNAcoderGraphRepresentation``). ``onehot_edge_attr`` adds the 3-way
one-hot of the edge type (B53/B35/base_pair) to the edge scalar features.

Relational GVP (RGVP)
------------------------
The ``Data`` object returned by ``to_pyg`` always carries an ``edge_type``
tensor (the same integer relation id computed from ``edge_map`` that backs
``onehot_edge_attr``, e.g. B53/B35/base_pair under the default 2.75D scheme),
regardless of ``onehot_edge_attr``. ``num_relations`` (an attribute of this
Representation, ``len(set(edge_map.values()))``) is how many distinct values
it takes. Together, ``edge_index``/``edge_type``/``h_E`` are enough to drive
either a plain ``rnaglib.learning.gvp.GVPModel`` (which ignores ``edge_type``
and uses a single shared weight matrix for every relation, as before) or the
``RelationalGVPConv`` / ``RelationalGVPConvLayer`` layers defined below, which
give each relation its own weight matrices, RGCN-style (see their
docstrings). Swapping in the relational layers is opt-in and happens entirely
in the model that consumes this representation's output; nothing here forces
either choice.
"""

import functools
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GraphNorm

from rnaglib.config.feature_encoders import NODE_FEATURE_MAP
from rnaglib.algorithms import fix_buggy_edges, rbf_expansion, normed_vec, tuple_cat, tuple_sum
from rnaglib.learning.gvp import GVPModel, scatter_mean
from rnaglib.learning.gvp_utils import GVP, LayerNorm, Dropout
from rnaglib.transforms import Representation

from RNAcoder.constants import base_pair_labels, RNACODER_EDGE_MAP, RNATOM37
from RNAcoder.GNN.consolidate_gnn_tokens import consolidated_path_for
from RNAcoder.utils.frame_utils import rectify_nt_type

# Small epsilon value added to distances to avoid division by zero (matches
# rnaglib.transforms.represent.GVPgraph.DISTANCE_EPS).
DISTANCE_EPS = 0.001

# Placeholder coordinate of a residue whose origin atom is missing. Vectors to/from it are computed like any other, so they
# are non-zero: all-zero vector channels that stay zero through every layer make the GVP
# vector LayerNorm (norm clamped at 1e-8) amplify gradients ~1e4x per layer, up to inf/NaN.
MISSING_COORD_FILL_VALUE = 1e-5
# Atoms tried, in order, before the fill value, so that runs of base-less residues get distinct positions.
MISSING_COORD_FALLBACK_ATOMS = ("C4'", "P")


class RNAcoderGVPGraphRepresentation(Representation):
    """RNA graph with GVP (scalar, vector) node/edge features on the 2.75D edge scheme.

    :param clean_edges: Drop edges whose label isn't in ``edge_map`` (fuzzy LW
        codes, non-standard backbone edges) before building the graph.
    :param edge_map: Maps an edge's ``etype_key`` label to an integer type —
        default ``RNACODER_EDGE_MAP`` collapses all 18 LW base-pair families
        to a single "base_pair" class, giving exactly 3 edge types.
    :param etype_key: Node/edge dict key holding the edge's LW/backbone label.
    :param num_rbf: Number of Gaussian RBF centers used to expand the
        (origin-atom to origin-atom) distance into an edge scalar feature.
    :param use_residue_tokens: Use the RNAcoder residue-autoencoder embedding
        as node scalar features instead of the ``nt_code`` one-hot.
    :param residue_tokens_path: Root dir of per-RNA residue token ``.pt``
        bundles (``<residue_tokens_path>/<pdbid>/residues.pt``), required
        when ``use_residue_tokens=True``.
    :param residue_tokens_dim: Width of the residue tokens.
    :param use_base_pair_tokens: Use the RNAcoder base-pair embedding as edge
        scalar features on base-pair edges (zero token on backbone edges).
    :param use_backbone_tokens: Use the RNAcoder backbone embedding as edge
        scalar features on B35/B53 edges (zero token on base-pair edges).
    :param base_pairs_tokens_path: Root dir of per-RNA base-pair token
        bundles, required when ``use_base_pair_tokens=True``.
    :param backbone_tokens_path: Root dir of per-RNA backbone token bundles,
        required when ``use_backbone_tokens=True``.
    :param base_pairs_tokens_dim: Width of the base-pair tokens.
    :param backbone_tokens_dim: Width of the backbone tokens.
    :param onehot_edge_attr: Append a 3-way one-hot of the edge type
        (B53/B35/base_pair) to the edge scalar features.
    :param extension: Extension of the per-RNA token bundle files.
    :param graph_construction: "base_pair" (default): edges are the graph's own
        FR3D base pairs + backbone. "nucleotide_pairs": backbone edges stay
        FR3D-derived, but the "paired" edges are every non-consecutive residue
        pair selected by the nucleotide_pair_* criterion below (one edge per
        direction, both with the token of the pair in residue order i < j), with their tokens read from
        ``<base_pairs_tokens_path>/<pdbid>/nucleotide_pairs.pt`` -- the same
        edges and tokens as ``RNAcoderGraphRepresentation``'s
        ``graph_construction="nucleotide_pairs"``.
    :param nucleotide_pair_threshold: C1'-C1' bound (Angstrom) under
        ``nucleotide_pair_criterion="c1_distance"``.
    :param nucleotide_pair_min_distance: C1'-C1' distance below which a pair is
        dropped as a duplicate residue position.
    :param nucleotide_pair_criterion: "atom_contact" or "c1_distance".
    :param nucleotide_pair_contact_distance: Heavy-atom contact distance under
        "atom_contact".
    :param nucleotide_pair_coarse_radius: C1'-C1' radius bounding the candidates
        under "atom_contact".
    :param knn_k: When > 0, also connect every residue to its knn_k nearest residues (on the
        node coordinate, N1/N9), made undirected, as an extra relation "KNN" (id
        ``knn_relation_id``, counted in ``num_relations``) with zero RNAcoder edge tokens.
        Residue pairs already joined by a backbone/paired edge keep only that edge.
    """

    def __init__(
        self,
        clean_edges=True,
        edge_map=RNACODER_EDGE_MAP,
        etype_key="LW",
        num_rbf=32,
        distance_eps=DISTANCE_EPS,
        use_residue_tokens=False,
        residue_tokens_path=None,
        residue_tokens_dim=32,
        use_base_pair_tokens=False,
        use_backbone_tokens=False,
        base_pairs_tokens_path=None,
        backbone_tokens_path=None,
        base_pairs_tokens_dim=32,
        backbone_tokens_dim=32,
        onehot_edge_attr=False,
        extension=".pt",
        graph_construction="base_pair",
        nucleotide_pair_threshold=12.0,
        nucleotide_pair_min_distance=4.0,
        nucleotide_pair_criterion="atom_contact",
        nucleotide_pair_contact_distance=4.0,
        nucleotide_pair_coarse_radius=20.0,
        knn_k=0,
        **kwargs,
    ):
        self.clean_edges = clean_edges
        self.graph_construction = graph_construction
        self.nucleotide_pair_threshold = nucleotide_pair_threshold
        self.nucleotide_pair_min_distance = nucleotide_pair_min_distance
        self.nucleotide_pair_criterion = nucleotide_pair_criterion
        self.nucleotide_pair_contact_distance = nucleotide_pair_contact_distance
        self.nucleotide_pair_coarse_radius = nucleotide_pair_coarse_radius
        if graph_construction == "nucleotide_pairs" and len({edge_map[lw] for lw in base_pair_labels}) != 1:
            raise ValueError(
                "graph_construction='nucleotide_pairs' requires an edge_map that collapses every "
                "base-pair LW family to a single relation id (e.g. RNACODER_EDGE_MAP)."
            )
        self.edge_map = edge_map
        self.etype_key = etype_key
        self.num_rbf = num_rbf
        self.distance_eps = distance_eps
        # Number of distinct edge types under edge_map (e.g. 3 for the default
        # 2.75D RNACODER_EDGE_MAP: B53/B35/base_pair). Consumed by an optional
        # downstream RelationalGVPConv, not used internally by this class.
        self.num_relations = len(set(edge_map.values()))
        self.knn_k = knn_k
        if knn_k > 0:
            self.knn_relation_id = self.num_relations
            self.num_relations += 1

        self.use_residue_tokens = use_residue_tokens
        self.residue_tokens_path = residue_tokens_path
        self.residue_tokens_dim = residue_tokens_dim

        self.use_base_pair_tokens = use_base_pair_tokens
        self.use_backbone_tokens = use_backbone_tokens
        self.base_pairs_tokens_path = base_pairs_tokens_path
        self.backbone_tokens_path = backbone_tokens_path
        self.base_pairs_tokens_dim = base_pairs_tokens_dim
        self.backbone_tokens_dim = backbone_tokens_dim
        # Base-pair and backbone tokens can come from encoders with different
        # latent widths; pad both to this common transport width so a single
        # edge_s tensor can be built (see RNAcoderGraphRepresentation).
        self._edge_transport_dim = max(base_pairs_tokens_dim, backbone_tokens_dim)

        # {pdbid: token_dict} from consolidate_gnn_tokens.py's consolidated_<stem>.pt, when
        # present (some embeddings dirs, e.g. the nucleotide-pair ones, only hold that file);
        # None falls back to the per-PDB <pdbid>/<stem>.pt files. Same attribute names as
        # RNAcoderGraphRepresentation, so run_one_exp.py prunes them to the task's PDBs.
        paired_tokens_stem = "nucleotide_pairs" if graph_construction == "nucleotide_pairs" else "base_pairs"
        self._residue_tokens_cache = (
            self._load_consolidated_tokens(residue_tokens_path, "residues") if use_residue_tokens else None
        )
        self._backbone_tokens_cache = (
            self._load_consolidated_tokens(backbone_tokens_path, "backbone") if use_backbone_tokens else None
        )
        self._base_pairs_tokens_cache = (
            self._load_consolidated_tokens(base_pairs_tokens_path, paired_tokens_stem) if use_base_pair_tokens else None
        )

        self.onehot_edge_attr = onehot_edge_attr
        self.extension = extension

        super().__init__(**kwargs)

    @staticmethod
    def _load_consolidated_tokens(tokens_path, stem):
        """<tokens_path>/consolidated_<stem>.pt ({pdbid: token_dict}) if present, else None
        (same as RNAcoderGraphRepresentation._load_consolidated_tokens)."""
        if tokens_path is None:
            return None
        consolidated_path = consolidated_path_for(tokens_path, stem)
        if consolidated_path.exists():
            return torch.load(consolidated_path, weights_only=True, mmap=True)
        return None

    def _pdb_tokens(self, cache, tokens_path, stem, pdbid):
        """Token dict of one PDB: from the consolidated cache when loaded, else from
        <tokens_path>/<pdbid>/<stem><extension>. None when neither has it."""
        if cache is not None:
            return cache.get(pdbid)
        path = Path(tokens_path) / pdbid / f"{stem}{self.extension}"
        return torch.load(path, weights_only=True) if path.exists() else None

    def _pad_edge_token(self, tok: torch.Tensor) -> torch.Tensor:
        """Zero-pad *tok* on the right to the common transport width, if needed."""
        if tok.shape[-1] == self._edge_transport_dim:
            return tok
        return F.pad(tok, (0, self._edge_transport_dim - tok.shape[-1]))

    def _nucleotide_pair_edges(self, graph, node_map, backbone_edges):
        """Distance-based "paired" edges, labelled "NUCLEOTIDE_PAIR" -- same
        selection as RNAcoderGraphRepresentation.to_pyg's
        graph_construction="nucleotide_pairs" branch (cKDTree.query_pairs over
        C1' in node_map order, so each pair is (i, j) with i < j and keyed
        "u_v" like the nucleotide-pair encoder's tokens), plus the reverse (j, i) edge
        carrying the same token key.
        """
        backbone_pairs = {frozenset((u, v)) for u, v, _ in backbone_edges}
        valid_nodes = [n for n in node_map if graph.nodes[n].get("heavy_atoms", {}).get("C1'") is not None]
        pairing_edges = []
        if len(valid_nodes) < 2:
            return pairing_edges
        coords_np = np.asarray([graph.nodes[n]["heavy_atoms"]["C1'"] for n in valid_nodes], dtype=float)
        atom_contact = self.nucleotide_pair_criterion == "atom_contact"
        if atom_contact:
            query_radius = self.nucleotide_pair_coarse_radius
            heavy_atom_coords = {
                n: np.asarray(
                    [xyz for xyz in graph.nodes[n]["heavy_atoms"].values() if xyz is not None], dtype=float,
                )
                for n in valid_nodes
            }
        else:
            query_radius = self.nucleotide_pair_threshold
        tree = cKDTree(coords_np)
        for a, b in tree.query_pairs(r=query_radius):
            u, v = valid_nodes[a], valid_nodes[b]
            if frozenset((u, v)) in backbone_pairs:
                continue
            if float(np.linalg.norm(coords_np[a] - coords_np[b])) < self.nucleotide_pair_min_distance:
                continue
            if atom_contact:
                atoms_u, atoms_v = heavy_atom_coords[u], heavy_atom_coords[v]
                if len(atoms_u) == 0 or len(atoms_v) == 0:
                    continue
                dmat = np.linalg.norm(atoms_u[:, None, :] - atoms_v[None, :, :], axis=-1)
                if dmat.min() >= self.nucleotide_pair_contact_distance:
                    continue
            # Both directions (target-side aggregation); the reverse edge reuses the (u, v),
            # u < v, token of the pair (token_key), as RNAcoderGraphRepresentation does.
            pair_data = {self.etype_key: "NUCLEOTIDE_PAIR", "token_key": f"{u}_{v}"}
            pairing_edges.append((u, v, pair_data))
            pairing_edges.append((v, u, pair_data))
        return pairing_edges

    def _knn_edges(self, coords, inv_node_map, edges):
        """knn_k-nearest-neighbour edges on *coords*, both directions, labelled "KNN", skipping
        residue pairs already joined by one of *edges*."""
        n = coords.shape[0]
        k = min(self.knn_k, n - 1)
        if k < 1:
            return []
        _, nbrs = cKDTree(coords.numpy()).query(coords.numpy(), k=k + 1)
        linked = {frozenset((u, v)) for u, v, _ in edges}
        pairs = set()
        for i in range(n):
            for j in nbrs[i][1:]:
                j = int(j)
                if j != i:
                    pairs.add((min(i, j), max(i, j)))
        knn_edges = []
        for i, j in sorted(pairs):
            u, v = inv_node_map[i], inv_node_map[j]
            if frozenset((u, v)) in linked:
                continue
            knn_edges.append((u, v, {self.etype_key: "KNN"}))
            knn_edges.append((v, u, {self.etype_key: "KNN"}))
        return knn_edges

    def __call__(self, rna_graph, features_dict):
        if self.clean_edges:
            graph = fix_buggy_edges(graph=rna_graph, label=self.etype_key, edge_map=self.edge_map)
        else:
            graph = rna_graph
        return self.to_pyg(graph, features_dict)

    def _origin_coords(self, graph, node_map):
        """Per-node representative coordinate (RNATOM37[nt_type][13]) and missing-coord mask.

        A residue without its origin atom is flagged missing and placed on the first
        present atom of ``MISSING_COORD_FALLBACK_ATOMS``, else at
        ``MISSING_COORD_FILL_VALUE`` on every axis.

        :returns: (coords (N,3) float, missing (N,) bool)
        """
        N = len(node_map)
        coords = torch.full((N, 3), MISSING_COORD_FILL_VALUE)
        missing = torch.zeros(N, dtype=torch.bool)
        for node, i in node_map.items():
            # Shallow copy, as RNAcoderGraphRepresentation._build_frames_for_graph
            # does — rectify_nt_type may rename OP1/OP2 keys in-place on the
            # (shared) heavy_atoms dict.
            node_data = dict(graph.nodes[node])
            nt_type = rectify_nt_type(node_data)
            heavy = node_data.get("heavy_atoms", {})
            origin_atom = RNATOM37[nt_type][13] if nt_type is not None else None
            if origin_atom is not None and origin_atom in heavy:
                coords[i] = torch.tensor(heavy[origin_atom], dtype=torch.float32)
            else:
                missing[i] = True
                # Fallback atoms (C4', P): a run of base-less residues
                # would otherwise share the fill coordinate, giving zero vectors.
                for fallback_atom in MISSING_COORD_FALLBACK_ATOMS:
                    if heavy.get(fallback_atom) is not None:
                        coords[i] = torch.tensor(heavy[fallback_atom], dtype=torch.float32)
                        break
        return coords, missing

    def to_pyg(self, graph, features_dict):
        node_map = {
            n: i for i, n in enumerate(
                sorted(graph.nodes(), key=lambda x: (x.split('.')[1], x.split('.')[2]))
            )
        }
        N = len(node_map)
        inv_node_map = {i: n for n, i in node_map.items()}

        coords, missing_coord = self._origin_coords(graph, node_map)

        # ---- Node scalar features -------------------------------------------
        # Per-node flag: True where the residue has no RNAcoder token (its row of
        # node_s is a zero fallback); RGVPModel swaps those rows for a learnable
        # token, like PygModel does with RNAcoderGraphRepresentation's mask.
        x_token_missing = None
        if self.use_residue_tokens:
            if self.residue_tokens_path is None:
                raise ValueError("residue_tokens_path must be specified when use_residue_tokens=True")
            residue_tokens = self._pdb_tokens(
                self._residue_tokens_cache, self.residue_tokens_path, "residues", graph.graph["pdbid"],
            )
            if residue_tokens is None:
                print(f"Missing residue tokens: {graph.graph['pdbid']}")
                residue_tokens = {}
            node_s = torch.stack([
                residue_tokens.get(inv_node_map[i], torch.zeros(self.residue_tokens_dim))
                for i in range(N)
            ])
            x_token_missing = torch.tensor(
                [inv_node_map[i] not in residue_tokens for i in range(N)], dtype=torch.bool
            )
        else:
            node_s = torch.stack([
                NODE_FEATURE_MAP["nt_code"].encode(graph.nodes()[inv_node_map[i]]["nt_code"])
                for i in range(N)
            ])
        node_s = torch.cat([node_s, missing_coord.float().unsqueeze(-1)], dim=-1)

        # ---- Node targets -----------------------------------------------------
        y = None
        if "nt_targets" in features_dict:
            list_y = [features_dict["nt_targets"][inv_node_map[i]] for i in range(N)]
            y = torch.cat(list_y) if len(list_y[0]) == 1 else torch.stack(list_y)
        if "rna_targets" in features_dict:
            y = features_dict["rna_targets"].clone().detach()

        # ---- Edges: base pairs + backbone (2.75D scheme) -----------------------
        sorted_edges = sorted(
            graph.edges(data=True),
            key=lambda x: (x[0].split('.')[1], x[0].split('.')[2], x[1].split('.')[1], x[1].split('.')[2]),
        )
        paired_tokens_stem = "base_pairs"
        if self.graph_construction == "nucleotide_pairs":
            backbone_edges = [(u, v, d) for u, v, d in sorted_edges if d.get(self.etype_key) in ("B35", "B53")]
            sorted_edges = sorted(
                backbone_edges + self._nucleotide_pair_edges(graph, node_map, backbone_edges),
                key=lambda x: (x[0].split('.')[1], x[0].split('.')[2], x[1].split('.')[1], x[1].split('.')[2]),
            )
            paired_tokens_stem = "nucleotide_pairs"
        if self.knn_k > 0:
            sorted_edges = sorted_edges + self._knn_edges(coords, inv_node_map, sorted_edges)
        edge_index = torch.tensor(
            [[node_map[u], node_map[v]] for u, v, _ in sorted_edges], dtype=torch.long,
        ).T
        edge_labels = [d[self.etype_key] for _, _, d in sorted_edges]
        paired_relation_id = self.edge_map[next(iter(base_pair_labels))]
        edge_type_idx = torch.tensor(
            [
                paired_relation_id if lbl == "NUCLEOTIDE_PAIR"
                else self.knn_relation_id if lbl == "KNN"
                else self.edge_map[lbl]
                for lbl in edge_labels
            ],
            dtype=torch.long,
        )

        # ---- Node vector features: forward/reverse backbone unit vectors ------
        # Per node, the unit vector towards its 3' (B35) neighbour and its 5'
        # (B53) neighbour, derived directly from the backbone edges (rather
        # than assumed chain adjacency). Zero at chain termini; a missing
        # endpoint uses its MISSING_COORD_FILL_VALUE placeholder coordinate.
        forward = torch.zeros(N, 3)
        backward = torch.zeros(N, 3)
        for u, v, d in sorted_edges:
            label = d[self.etype_key]
            if label not in ("B35", "B53"):
                continue
            ui, vi = node_map[u], node_map[v]
            vec = coords[vi] - coords[ui]
            if label == "B35":
                forward[ui] = vec
            else:
                backward[ui] = vec
        forward = normed_vec(forward, distance_eps=self.distance_eps)
        backward = normed_vec(backward, distance_eps=self.distance_eps)
        node_v = torch.stack([forward, backward], dim=1)  # (N, 2, 3)

        # ---- Edge vector + distance: unit vector / length i -> j ---------------
        edge_missing = missing_coord[edge_index[0]] | missing_coord[edge_index[1]]
        edge_vec = coords[edge_index[1]] - coords[edge_index[0]]
        edge_v = normed_vec(edge_vec, distance_eps=self.distance_eps).unsqueeze(1)  # (E, 1, 3)

        # ---- Edge scalar features -----------------------------------------------
        edge_s_list = [
            rbf_expansion(edge_vec.norm(dim=-1), num_rbf=self.num_rbf),
            edge_missing.float().unsqueeze(-1),
        ]

        if self.onehot_edge_attr:
            edge_s_list.append(F.one_hot(edge_type_idx, num_classes=self.num_relations).float())

        if self.use_base_pair_tokens or self.use_backbone_tokens:
            backbone_tokens = {}
            if self.use_backbone_tokens:
                if self.backbone_tokens_path is None:
                    raise ValueError("backbone_tokens_path must be specified when use_backbone_tokens=True")
                backbone_tokens = self._pdb_tokens(
                    self._backbone_tokens_cache, self.backbone_tokens_path, "backbone", graph.graph["pdbid"],
                )
                if backbone_tokens is None:
                    backbone_tokens = {}
                    print(f"Missing backbone embeddings for RNA {graph.graph['pdbid']}")

            base_pair_tokens = {}
            if self.use_base_pair_tokens:
                if self.base_pairs_tokens_path is None:
                    raise ValueError("base_pairs_tokens_path must be specified when use_base_pair_tokens=True")
                has_bp = any(lbl in base_pair_labels or lbl == "NUCLEOTIDE_PAIR" for lbl in edge_labels)
                if has_bp:
                    base_pair_tokens = self._pdb_tokens(
                        self._base_pairs_tokens_cache, self.base_pairs_tokens_path, paired_tokens_stem,
                        graph.graph["pdbid"],
                    )
                    if base_pair_tokens is None:
                        base_pair_tokens = {}
                        print(f"Missing base pair embeddings for RNA {graph.graph['pdbid']}")

            tok_list = []
            for u, v, d in sorted_edges:
                key = f"{u}_{v}"
                label = d[self.etype_key]
                if label == "KNN":
                    tok = torch.zeros(self._edge_transport_dim)
                elif label in base_pair_labels or label == "NUCLEOTIDE_PAIR":
                    if not self.use_base_pair_tokens:
                        tok = torch.zeros(self._edge_transport_dim)
                    else:
                        # A NUCLEOTIDE_PAIR edge's token is the one of its (u, v), u < v, pair.
                        key = d.get("token_key", key)
                        try:
                            tok = self._pad_edge_token(base_pair_tokens[key])
                        except Exception:
                            print(f"Embedding not found for base pair {key}")
                            tok = torch.zeros(self._edge_transport_dim)
                elif label == "B35":
                    if not self.use_backbone_tokens:
                        tok = torch.zeros(self._edge_transport_dim)
                    else:
                        try:
                            tok = self._pad_edge_token(backbone_tokens[key])
                        except Exception:
                            print(f"Embedding not found for dinucleotide {key}")
                            tok = torch.zeros(self._edge_transport_dim)
                else:  # B53
                    if not self.use_backbone_tokens:
                        tok = torch.zeros(self._edge_transport_dim)
                    else:
                        try:
                            tok = self._pad_edge_token(backbone_tokens[f"{v}_{u}"])
                        except Exception:
                            print(f"Embedding not found for dinucleotide {v}_{u}")
                            tok = torch.zeros(self._edge_transport_dim)
                tok_list.append(tok)
            edge_s_list.append(torch.stack(tok_list))

        edge_s = torch.cat(edge_s_list, dim=-1)

        node_s, node_v, edge_s, edge_v = map(torch.nan_to_num, (node_s, node_v, edge_s, edge_v))

        data = Data(
            h_V=(node_s, node_v),
            y=y,
            edge_index=edge_index,
            edge_type=edge_type_idx,
            h_E=(edge_s, edge_v),
            num_nodes=N,
        )
        if x_token_missing is not None:
            data.x_token_missing = x_token_missing
        return data

    @property
    def name(self):
        return "gvp_graph"

    def batch(self, samples):
        """Batch a list of graph samples.

        :param samples: A list of the output from this representation
        :return: a batched version of it.
        """
        batch = Batch.from_data_list(samples)
        # sometimes batching changes dtype from int to float32?
        batch.edge_index = batch.edge_index.to(torch.int64)
        batch.edge_type = batch.edge_type.to(torch.int64)
        return batch


class RelationalGVPConv(nn.Module):
    """RGCN-style relational graph convolution for GVP (scalar, vector) node/edge tuples.

    The relational analogue of ``rnaglib.learning.gvp_utils.GVPConv``, built to
    behave like ``RNAcoder.GNN.task_models.RelationalGraphConv`` (see that
    class's docstring): the message function itself is shared across
    relations, but messages are aggregated separately per (target node,
    relation) via ``edge_type`` and only combined afterwards through one GVP
    (``rel_combine``) whose input is the concatenation of all ``num_relation``
    per-relation aggregates. Each relation therefore lands in its own
    column-block of ``rel_combine``'s weights -- a distinct weight matrix per
    relation, exactly like ``RelationalGraphConv.linear``'s per-relation
    blocks -- while everything stays equivariant, since GVP's internal linear
    maps never add a bias to the vector channels.

        m_{j->i}  = GVP_msg(s_j, v_j, e_{ij}, s_i, v_i)          (shared across relations)
        u_{i,r}   = mean_{j in N_r(i)} m_{j->i}                  (per relation r)
        h_i'      = GVP_self(x_i) + GVP_rel([u_{i,0}; ...; u_{i,R-1}])

    This does NOT do residual updates or a pointwise feedforward -- see
    ``RelationalGVPConvLayer``.

    :param in_dims: input node embedding dims (n_scalar, n_vector).
    :param out_dims: output node embedding dims (n_scalar, n_vector).
    :param edge_dims: edge embedding dims (n_scalar, n_vector).
    :param num_relation: number of discrete edge types (relations), e.g.
        ``RNAcoderGVPGraphRepresentation.num_relations``.
    :param n_layers: number of GVPs in the shared message function.
    :param activations: tuple of functions (scalar_act, vector_act) used in GVPs.
    :param vector_gate: whether to use vector gating (see ``GVP``).
    """

    eps = 1e-10

    def __init__(
        self,
        in_dims,
        out_dims,
        edge_dims,
        num_relation,
        n_layers=3,
        activations=(F.relu, torch.sigmoid),
        vector_gate=False,
    ):
        super().__init__()
        self.si, self.vi = in_dims
        self.so, self.vo = out_dims
        self.se, self.ve = edge_dims
        self.num_relation = num_relation

        GVP_ = functools.partial(GVP, activations=activations, vector_gate=vector_gate)

        msg_in_dims = (2 * self.si + self.se, 2 * self.vi + self.ve)
        module_list = []
        if n_layers == 1:
            module_list.append(GVP_(msg_in_dims, out_dims, activations=(None, None)))
        else:
            module_list.append(GVP_(msg_in_dims, out_dims))
            for _ in range(n_layers - 2):
                module_list.append(GVP_(out_dims, out_dims))
            module_list.append(GVP_(out_dims, out_dims, activations=(None, None)))
        self.message_func = nn.Sequential(*module_list)

        self.rel_combine = GVP_(
            (num_relation * self.so, num_relation * self.vo),
            out_dims,
            activations=(None, None),
        )
        self.self_loop = GVP_(in_dims, out_dims, activations=(None, None))

    def forward(self, x, edge_index, edge_type, edge_attr):
        """
        :param x: tuple (s, V) of node features.
        :param edge_index: array of shape [2, n_edges].
        :param edge_type: long tensor of shape [n_edges], relation id per edge.
        :param edge_attr: tuple (s, V) of edge features.
        """
        x_s, x_v = x
        node_in, node_out = edge_index[0], edge_index[1]

        message = tuple_cat(
            (x_s[node_in], x_v[node_in]),
            edge_attr,
            (x_s[node_out], x_v[node_out]),
        )
        msg_s, msg_v = self.message_func(message)

        # ---- aggregate per (target node, relation) ---------------------------
        # Mirrors RelationalGraphConv.forward: the flattened index
        # node_out * R + edge_type routes each message into its
        # relation-specific slot before averaging within that slot.
        N, R = x_s.size(0), self.num_relation
        index = node_out * R + edge_type.long()
        dim_size = N * R

        num_s = torch.zeros(dim_size, self.so, dtype=msg_s.dtype, device=x_s.device)
        num_s.index_add_(0, index, msg_s)
        num_v = torch.zeros(dim_size, self.vo, 3, dtype=msg_v.dtype, device=x_v.device)
        num_v.index_add_(0, index, msg_v)
        den = torch.zeros(dim_size, 1, dtype=msg_s.dtype, device=x_s.device)
        den.index_add_(0, index, torch.ones(index.size(0), 1, dtype=msg_s.dtype, device=x_s.device))

        agg_s = (num_s / (den + self.eps)).view(N, R * self.so)
        agg_v = (num_v / (den + self.eps).unsqueeze(-1)).view(N, R * self.vo, 3)

        rel_s, rel_v = self.rel_combine((agg_s, agg_v))
        self_s, self_v = self.self_loop((x_s, x_v))
        return rel_s + self_s, rel_v + self_v


class RelationalGVPConvLayer(nn.Module):
    """Full RGVP conv + residual update + pointwise feedforward layer.

    The relational analogue of ``rnaglib.learning.gvp_utils.GVPConvLayer``:
    residual update, ``LayerNorm``, dropout and the feedforward network are
    all unchanged from ``GVPConvLayer``; only the conv itself
    (``RelationalGVPConv``) is relational, i.e. gives each edge type its own
    weight matrices instead of sharing one set across all of them.

    :param node_dims: node embedding dims (n_scalar, n_vector).
    :param edge_dims: edge embedding dims (n_scalar, n_vector).
    :param num_relation: number of discrete edge types (relations).
    :param n_message: number of GVPs in the message function.
    :param n_feedforward: number of GVPs in the feedforward function.
    :param drop_rate: drop probability in all dropout layers.
    :param activations: tuple of functions (scalar_act, vector_act) used in GVPs.
    :param vector_gate: whether to use vector gating (see ``GVP``).
    """

    def __init__(
        self,
        node_dims,
        edge_dims,
        num_relation,
        n_message=3,
        n_feedforward=2,
        drop_rate=0.1,
        activations=(F.relu, torch.sigmoid),
        vector_gate=False,
    ):
        super().__init__()
        self.conv = RelationalGVPConv(
            node_dims, node_dims, edge_dims, num_relation,
            n_layers=n_message, activations=activations, vector_gate=vector_gate,
        )
        GVP_ = functools.partial(GVP, activations=activations, vector_gate=vector_gate)
        self.norm = nn.ModuleList([LayerNorm(node_dims) for _ in range(2)])
        self.dropout = nn.ModuleList([Dropout(drop_rate) for _ in range(2)])

        ff_func = []
        if n_feedforward == 1:
            ff_func.append(GVP_(node_dims, node_dims, activations=(None, None)))
        else:
            hid_dims = 4 * node_dims[0], 2 * node_dims[1]
            ff_func.append(GVP_(node_dims, hid_dims))
            for _ in range(n_feedforward - 2):
                ff_func.append(GVP_(hid_dims, hid_dims))
            ff_func.append(GVP_(hid_dims, node_dims, activations=(None, None)))
        self.ff_func = nn.Sequential(*ff_func)

    def forward(self, x, edge_index, edge_type, edge_attr):
        """
        :param x: tuple (s, V) of node features.
        :param edge_index: array of shape [2, n_edges].
        :param edge_type: long tensor of shape [n_edges], relation id per edge.
        :param edge_attr: tuple (s, V) of edge features.
        """
        dh = self.conv(x, edge_index, edge_type, edge_attr)
        x = self.norm[0](tuple_sum(x, self.dropout[0](dh)))
        dh = self.ff_func(x)
        x = self.norm[1](tuple_sum(x, self.dropout[1](dh)))
        return x


class GVPGraphNorm(nn.Module):
    """Per-graph normalization of GVP (scalar, vector) node tuples.

    Scalars go through PyG's ``GraphNorm`` (the same op ``PygModel`` applies
    after each conv when ``use_graph_norm``). Vectors are divided by their
    root-mean-square norm over the graph's nodes and channels, then scaled by a
    learnable per-channel gain: a rotation-invariant rescaling, so the layer
    stays equivariant (no mean shift on vectors).

    :param dims: node embedding dims (n_scalar, n_vector).
    """

    eps = 1e-5

    def __init__(self, dims):
        super().__init__()
        self.s, self.v = dims
        self.scalar_norm = GraphNorm(self.s)
        self.vector_gain = nn.Parameter(torch.ones(self.v)) if self.v else None

    def forward(self, x, batch=None):
        s, v = x
        if batch is None:
            batch = torch.zeros(s.size(0), dtype=torch.long, device=s.device)
        s = self.scalar_norm(s, batch)
        if self.v:
            sq = (v ** 2).sum(-1).mean(-1, keepdim=True)  # (N, 1): mean squared norm over channels
            rms = torch.sqrt(scatter_mean(sq, batch, dim=0)[batch] + self.eps)  # (N, 1), per graph
            v = v / rms.unsqueeze(-1) * self.vector_gain.view(1, -1, 1)
        return s, v


class RGVPModel(GVPModel):
    """Relational GVP model: same as ``rnaglib.learning.gvp.GVPModel`` except
    every conv layer is a ``RelationalGVPConvLayer`` instead of a plain
    ``GVPConvLayer``, so each edge type (``data.edge_type``, as produced by
    ``RNAcoderGVPGraphRepresentation``) gets its own weight matrices in the
    message-passing step rather than all edges sharing one -- see
    ``RelationalGVPConv``'s docstring. Everything else (input/output GVPs,
    ``configure_training``, ``compute_loss``, ``train_model``, ``inference``,
    ``evaluate``) is inherited unchanged from ``GVPModel``.

    :param num_relations: number of discrete edge types (relations), e.g.
        ``RNAcoderGVPGraphRepresentation.num_relations``.
    :param use_graph_norm: after each conv layer, normalize node embeddings per
        graph (per RNA), like ``PygModel``'s GraphNorm -- see ``GVPGraphNorm``.
    :param residue_tokens_dim: width of the RNAcoder residue tokens at the start
        of the node scalar features. When set, nodes flagged by ``data.x_token_missing``
        get a learnable token in place of their zero fallback, initialized like
        ``PygModel.missing_residue_token``. None (no residue tokens) disables it.
    :param head: "linear" (default): ``GVPModel``'s readout, LayerNorm + GVP to
        ``node_h_dim[0]`` scalars + one Linear. "mlp": a vector-gated GVP
        to ``MLP_HEAD_OUT_DIM`` without activations, a GVP to its scalars, then an MLP
        over ``MLP_HEAD_HIDDEN_DIMS`` (Linear, LayerNorm, GELU, Dropout(``dropout_rate``)
        per layer) and a final Linear.
    :param kwargs: forwarded to ``GVPModel.__init__`` (same signature
        otherwise). ``multi_state=True`` is not supported (no relational
        ``MultiGVPConvLayer``).
    """

    # "mlp" head: GVP output dims and MLP hidden widths.
    MLP_HEAD_OUT_DIM = (32, 1)
    MLP_HEAD_HIDDEN_DIMS = (64, 32)

    def __init__(self, num_relations, use_graph_norm=False, residue_tokens_dim=None, head="linear", **kwargs):
        if kwargs.get("multi_state", False):
            raise NotImplementedError(
                "RGVPModel does not support multi_state (no relational MultiGVPConvLayer)"
            )
        super().__init__(**kwargs)
        self.num_relations = num_relations
        # Overrides the GVPConvLayer stack GVPModel.__init__ just built.
        self.layers = nn.ModuleList(
            RelationalGVPConvLayer(
                self.node_h_dim, self.edge_h_dim, num_relations, drop_rate=self.dropout_rate,
            )
            for _ in range(self.num_layers)
        )
        self.use_graph_norm = use_graph_norm
        self.graph_norms = (
            nn.ModuleList(GVPGraphNorm(self.node_h_dim) for _ in range(self.num_layers))
            if use_graph_norm else None
        )
        self.missing_residue_token = None
        if residue_tokens_dim is not None:
            self.missing_residue_token = nn.Parameter(torch.empty(residue_tokens_dim))
            nn.init.normal_(self.missing_residue_token, std=0.02)
        self.head = head
        if head == "mlp":
            # Overrides GVPModel's W_out / final_linear; forward() is unchanged (W_out -> optional
            # graph pooling -> final_linear).
            out_s = self.MLP_HEAD_OUT_DIM[0]
            self.W_out = nn.Sequential(
                GVP(self.node_h_dim, self.MLP_HEAD_OUT_DIM, activations=(None, None), vector_gate=True),
                GVP(self.MLP_HEAD_OUT_DIM, (out_s, 0)),
            )
            mlp, in_dim = [], out_s
            for h_dim in self.MLP_HEAD_HIDDEN_DIMS:
                mlp += [nn.Linear(in_dim, h_dim), nn.LayerNorm(h_dim), nn.GELU(), nn.Dropout(self.dropout_rate)]
                in_dim = h_dim
            mlp.append(nn.Linear(in_dim, self.final_linear.out_features))
            self.final_linear = nn.Sequential(*mlp)
        elif head != "linear":
            raise ValueError(f"head={head!r}, expected 'linear' or 'mlp'")

    def forward(self, data):
        h_V, edge_index, h_E, edge_type, batch = (
            data.h_V, data.edge_index, data.h_E, data.edge_type, data.batch,
        )
        x_token_missing = getattr(data, "x_token_missing", None)
        if self.missing_residue_token is not None and x_token_missing is not None and x_token_missing.any():
            # torch.where rather than boolean-mask assignment (same CUDA indexing
            # issue as in PygModel.forward). Only the leading token columns are
            # swapped; the trailing missing_coord flag is kept.
            s, v = h_V
            d = self.missing_residue_token.numel()
            tok = torch.where(x_token_missing.unsqueeze(-1), self.missing_residue_token.unsqueeze(0), s[:, :d])
            h_V = (torch.cat([tok, s[:, d:]], dim=-1), v)
        h_V = self.W_v(h_V)
        h_E = self.W_e(h_E)
        for i, layer in enumerate(self.layers):
            h_V = layer(h_V, edge_index, edge_type, h_E)
            if self.graph_norms is not None:
                h_V = self.graph_norms[i](h_V, batch)
        out = self.W_out(h_V)
        if self.graph_level:
            if batch is None:
                out = out.mean(dim=0, keepdims=True)
            else:
                out = scatter_mean(out, batch, dim=0)
        out = self.final_linear(out)
        # Raw logits, as PygModel.forward: compute_loss feeds them to BCEWithLogitsLoss /
        # CrossEntropyLoss, which apply their own activation. (GVPModel.forward applies
        # final_activation -- a sigmoid for multi-class tasks -- before CrossEntropyLoss.)
        # Probabilities for the metrics are computed in inference().
        return out.squeeze(-1)

    def inference(self, loader) -> tuple:
        """``GVPModel.inference``, with multi-class scores turned into probabilities.

        ``GVPModel.inference`` returns ``forward``'s output as the scores. Binary and
        multi-label scores stay logits (unchanged, as in ``PygModel``); multi-class scores
        get a softmax so each row sums to 1, as ``task.compute_metrics``'s
        ``roc_auc_score(multi_class="ovo")`` requires.
        """
        mean_loss, all_preds, all_probs, all_labels = super().inference(loader)
        if not self.multi_label and self.num_classes > 2:
            def softmax(a):
                e = np.exp(a - a.max(axis=-1, keepdims=True))
                return e / e.sum(axis=-1, keepdims=True)
            all_probs = softmax(all_probs) if self.graph_level else [softmax(p) for p in all_probs]
        return mean_loss, all_preds, all_probs, all_labels
