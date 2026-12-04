"""RNAcoder graph representation.

Converts an RNA networkx graph into a PyG Data object with:
- Node features: RNAcoder residue embeddings
- Edge features: RNAcoder base-pair/backbone embeddings
                 + optional geometric edge features

Geometric edge features
-----------------------
relative_orientation
    The 3×3 rotation matrix R_ij = axes_i @ axes_j.T, where axes_i is the
    rotation matrix returned by build_frame() for residue i (rows = x,y,z axes).
    R_ij maps frame j's axes into frame i's coordinate system. Flattened to 9
    scalars. Captures stacking, face-to-face base-pairing, antiparallel geometry.

spherical_harmonics_degree  (L ≥ 1)
    Real spherical harmonics Y_l^m, l=0..L, of the unit vector from origin_i
    to origin_j expressed in frame i's local coordinate system.
    Equivariant to global rotation by construction.
    Dims: (L+1)^2.  L=1→4, L=2→9, L=3→16.

Both features use exactly the frames computed by build_frame() in base_pairs mode
(ring-plane normal as z, WC-edge direction as x, their cross product as y),
ensuring consistency with the RNAcoder autoencoder's local frame convention.
"""

import copy
from pathlib import Path

import torch
import torch.nn.functional as F
import networkx as nx
import numpy as np
from scipy.spatial import cKDTree

from rnaglib.algorithms import fix_buggy_edges
from rnaglib.transforms import Representation

from RNAcoder.constants import base_pair_labels, RNACODER_EDGE_MAP
from RNAcoder.utils.frame_utils import build_frame, rectify_nt_type
from RNAcoder.GNN.consolidate_gnn_tokens import consolidated_path_for

# distance_edge_features: Gaussian RBF of each edge's minimum heavy-atom distance (Angstrom), centers
# linspace(0, DISTANCE_RBF_MAX, DISTANCE_NUM_RBF), width = center spacing (rnaglib rbf_expansion convention).
# 0-5 A because both backbone (~1.6 A, O3'-P) and nucleotide-pair (atom contact < 4 A) edges fall in ~1.3-4 A.
DISTANCE_NUM_RBF = 16
DISTANCE_RBF_MAX = 5.0


# ---------------------------------------------------------------------------
# Frame construction
# ---------------------------------------------------------------------------

def _build_frames_for_graph(graph, node_map: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build one local frame per residue using build_frame() (base_pairs mode).

    :returns:
        origins   (N, 3)    — frame origin in global coords (N1 / N9 atom)
        axes      (N, 3, 3) — rotation matrix per residue; rows are [x, y, z]
                              i.e. axes[i] @ v_global gives v in local frame i.
                              Falls back to identity / zero-origin on failure.
        has_frame (N,) bool — False wherever the fallback above was used.
    """
    N = len(node_map)
    origins   = np.zeros((N, 3), dtype=np.float32)
    axes      = np.stack([np.eye(3, dtype=np.float32)] * N)  # identity fallback
    has_frame = np.zeros(N, dtype=bool)

    for node, i in node_map.items():
        node_data = dict(graph.nodes[node])
        try:
            nt_type = rectify_nt_type(node_data)
            # build_frame for base_pairs only uses node_i; node_j is unused
            frame = build_frame(node_data, node_data, nt_type, pair_type="base_pairs")
            origins[i]   = frame["origin"].astype(np.float32)
            axes[i]      = frame["axes"].astype(np.float32)   # (3, 3), rows = x,y,z
            has_frame[i] = True
        except Exception:
            pass  # keep identity frame / zero origin

    return origins, axes, has_frame  # (N,3), (N,3,3), (N,)


# ---------------------------------------------------------------------------
# Spherical harmonics
# ---------------------------------------------------------------------------

def _real_sph_harm(l_max: int, directions: torch.Tensor) -> torch.Tensor:
    """Real spherical harmonics Y_l^m up to degree l_max.

    :param directions: (E, 3) unit vectors (expressed in any consistent frame).
    :returns: (E, (l_max+1)^2) features, ordered l=0, l=1, l=2, ...
    """
    x, y, z = directions[:, 0], directions[:, 1], directions[:, 2]
    parts = [torch.ones(len(directions), 1, dtype=directions.dtype)]   # l=0

    if l_max >= 1:
        parts.append(torch.stack([y, z, x], dim=1))                    # l=1: y, z, x

    if l_max >= 2:
        parts.append(torch.stack([                                      # l=2: 5 terms
            x * y,
            y * z,
            2 * z**2 - x**2 - y**2,
            x * z,
            x**2 - y**2,
        ], dim=1))

    if l_max >= 3:
        parts.append(torch.stack([                                      # l=3: 7 terms
            y * (3 * x**2 - y**2),
            x * y * z,
            y * (4 * z**2 - x**2 - y**2),
            z * (2 * z**2 - 3 * x**2 - 3 * y**2),
            x * (4 * z**2 - x**2 - y**2),
            z * (x**2 - y**2),
            x * (x**2 - 3 * y**2),
        ], dim=1))

    return torch.cat(parts, dim=1)  # (E, (l_max+1)^2)


# ---------------------------------------------------------------------------
# Main representation class
# ---------------------------------------------------------------------------

class RNAcoderGraphRepresentation(Representation):
    """RNA graph with RNAcoder token features + optional geometric edge features.

    Geometric features use the same local frames as the RNAcoder base-pair
    autoencoder (ring-plane normal z, WC-edge direction x, cross-product y),
    defined in ``frame_utils.build_frame``.

    :param relative_orientation: Add flattened 3×3 relative rotation matrix
        R_ij = axes_i @ axes_j.T as edge feature → +9 dims.
    :param spherical_harmonics_degree: Degree L ≥ 1 for real spherical harmonics
        of the inter-origin direction expressed in frame i → +(L+1)^2 dims.
        Set to 0 to disable.
    :param distance_edge_features: Add a Gaussian RBF of the minimum heavy-atom
        distance between the edge's two residues → +DISTANCE_NUM_RBF dims (zeros
        when either residue has no heavy-atom coordinates).
    :param node_normal_sph_degree: Degree L ≥ 1 for real spherical harmonics of
        the base-plane normal (z-axis of the RNAcoder frame) as a node feature
        → +(L+1)^2 dims. The normal is expressed in global coordinates, making
        this feature equivariant (not invariant) to global rotation. Appropriate
        for equivariant GNNs; for non-equivariant GNNs use with awareness that
        the feature changes under global rotation. Set to 0 to disable.
    :param graph_construction: One of "base_pair" (default; anything other than "knn"/
        "threshold"/"nucleotide_pairs" also falls here) -- graph topology is the FR3D/rnaglib-
        annotated residue graph as-is (sequence + Leontis-Westhof base-pair edges); "knn"/
        "threshold" -- geometry-only ablation baselines with no RNAcoder tokens; or
        "nucleotide_pairs" -- sequence (backbone) edges stay FR3D-derived, but "paired" edges
        become every non-consecutive residue pair within ``nucleotide_pair_threshold``
        (C1'-C1'), bypassing FR3D/LW annotation entirely. Lets a nucleotide-pair-trained
        encoder (``ResiduePairDataset(pair_type="nucleotide_pairs")``) stand in for the FR3D
        base-pair encoder via the same ``base_pairs_tokens_path``/``use_base_pair_tokens``
        machinery, without depending on FR3D's annotation quality (notably weak for
        noncanonical pairs in predicted structures).
    :param nucleotide_pair_threshold: C1'-C1' distance (Angstrom) below which two
        non-consecutive residues become a "paired" edge under ``graph_construction=
        "nucleotide_pairs"``. Should match the threshold the nucleotide-pair encoder was
        pretrained with (see ``ResiduePairDataset``'s own ``nucleotide_pair_threshold``
        docstring). Ignored for every other ``graph_construction`` value.
    :param nucleotide_pair_min_distance: C1'-C1' distance (Angstrom) below which a
        candidate "paired" edge under ``graph_construction="nucleotide_pairs"`` is dropped
        as a duplicate/near-duplicate residue position (crystallographic/NCS symmetry copy)
        rather than a real interaction, matching ``ResiduePairDataset``'s own
        ``nucleotide_pair_min_distance`` (see its docstring for the evidence/rationale) --
        must match what the nucleotide-pair encoder was pretrained with, and prevents the
        same near-zero-distance-edge equiformerv3 crash at eval time. Applied under both
        ``nucleotide_pair_criterion`` values (it is a residue-duplication check, not part
        of the selection criterion itself).
    :param nucleotide_pair_criterion: how a "paired" edge is selected under
        ``graph_construction="nucleotide_pairs"``, mirroring ``ResiduePairDataset``'s
        parameter of the same name -- and it MUST match what the nucleotide-pair encoder
        was pretrained with, or the pairs looked up here won't be the pairs the encoder
        has embeddings for. ``"c1_distance"``: C1'-C1' distance below
        ``nucleotide_pair_threshold``. ``"atom_contact"`` (what
        data/nucleotide_pairs_dataset_atomcontact4A_* were built with): at least one heavy
        atom of residue i within ``nucleotide_pair_contact_distance`` of some heavy atom of
        residue j.
    :param nucleotide_pair_contact_distance: inter-atom distance (Angstrom) defining
        contact under ``nucleotide_pair_criterion="atom_contact"``. Default 4.0.
    :param nucleotide_pair_coarse_radius: C1'-C1' KD-tree radius used to bound the
        candidate set before the precise all-atom check under
        ``nucleotide_pair_criterion="atom_contact"``. Must generously bound the worst case
        (a residue's farthest heavy atom sits ~6-8 A from its own C1'), so raising it only
        costs compute while lowering it can silently drop genuine contacts. Default 20.0.

    Missing tokens
    --------------
    Whenever a residue/base-pair/backbone RNAcoder embedding is genuinely
    unavailable (not present in the token file, or a lookup failure) the
    corresponding row of ``x`` /
    ``edge_feats`` is still filled with zeros here (to keep every sample's
    tensor width uniform for batching), but the returned ``Data`` also
    carries a boolean mask -- ``x_token_missing`` (N,) and
    ``edge_token_missing`` (E,) -- flagging exactly those rows. ``PygModel``
    (task_models.py) uses this mask to substitute a learnable "missing
    token" embedding for the zero vector before the tokens reach the GNN,
    since a zero vector sits inside the real embedding distribution and is
    otherwise indistinguishable from a genuine near-zero embedding. Edges
    whose token type is simply disabled (``use_base_pair_tokens`` /
    ``use_backbone_tokens`` False) are deliberate ablations, not missing
    data, and are left as plain zeros (``edge_token_missing`` False there).
    """

    def __init__(
        self,
        clean_edges=True,
        edge_map=RNACODER_EDGE_MAP,
        etype_key="LW",
        graph_construction="base_pairs",
        top_k=16,
        threshold=10,
        nucleotide_pair_threshold=12.0,
        nucleotide_pair_min_distance=4.0,
        nucleotide_pair_criterion="atom_contact",
        nucleotide_pair_contact_distance=4.0,
        nucleotide_pair_coarse_radius=20.0,
        representative="P",
        purine_representative="P",
        pyrimidine_representative="P",
        distance_edge_features=False,
        residue_tokens_path=None,
        base_pairs_tokens_path=None,
        backbone_tokens_path=None,
        use_residue_tokens=True,
        residue_tokens_dim=32,
        use_base_pair_tokens=True,
        use_backbone_tokens=True,
        base_pairs_tokens_dim=32,
        backbone_tokens_dim=32,
        extension=".pt",
        # ---- geometric features ----------------------------------------
        relative_orientation: bool = False,
        spherical_harmonics_degree: int = 0,
        node_normal_sph_degree: int = 0,
        **kwargs,
    ):
        self.clean_edges = clean_edges
        self.etype_key = etype_key
        self.edge_map = edge_map
        self.graph_construction = graph_construction
        self.top_k = top_k
        self.threshold = threshold
        self.nucleotide_pair_threshold = nucleotide_pair_threshold
        self.nucleotide_pair_min_distance = nucleotide_pair_min_distance
        self.nucleotide_pair_criterion = nucleotide_pair_criterion
        self.nucleotide_pair_contact_distance = nucleotide_pair_contact_distance
        self.nucleotide_pair_coarse_radius = nucleotide_pair_coarse_radius
        self.distance_edge_features = distance_edge_features
        self.representative = representative
        self.purine_representative = purine_representative
        self.pyrimidine_representative = pyrimidine_representative
        self.residue_tokens_path = residue_tokens_path
        self.backbone_tokens_path = backbone_tokens_path
        self.base_pairs_tokens_path = base_pairs_tokens_path
        # Load each encoder's whole token set once here (if it has been
        # consolidated by consolidate_gnn_tokens.py) instead of doing one
        # torch.load() per PDB per epoch in to_pyg() -- see that script's
        # docstring for why the per-PDB layout was slow. None means "not
        # consolidated yet", in which case to_pyg() falls back to the
        # original per-PDB torch.load() behaviour.
        self._residue_tokens_cache = self._load_consolidated_tokens(residue_tokens_path, "residues")
        self._backbone_tokens_cache = self._load_consolidated_tokens(backbone_tokens_path, "backbone")
        # Under "nucleotide_pairs", the "paired" edge tokens come from a nucleotide-pair encoder,
        # whose GNN-tasks embeddings are written under the "nucleotide_pairs" stem (see
        # run_one_exp.py's _encode_gnn_tasks_if_missing pair_type), not "base_pairs".
        self._paired_tokens_stem = "nucleotide_pairs" if graph_construction == "nucleotide_pairs" else "base_pairs"
        self._base_pairs_tokens_cache = self._load_consolidated_tokens(base_pairs_tokens_path, self._paired_tokens_stem)
        self.use_residue_tokens = use_residue_tokens
        self.residue_tokens_dim = residue_tokens_dim
        self.use_base_pair_tokens = use_base_pair_tokens
        self.use_backbone_tokens = use_backbone_tokens
        self.base_pairs_tokens_dim = base_pairs_tokens_dim
        self.backbone_tokens_dim = backbone_tokens_dim
        # Base-pair and backbone tokens can come from encoders with different
        # latent widths (this run's own aspect vs. a fixed default "companion"
        # encoder). PyG requires a single uniform-width edge_feats tensor per
        # graph (and across the whole batch), so real per-edge tokens below are
        # zero-padded on the right up to this common transport width.
        # PygModel slices each relation back down to its own native width
        # before projecting it (see edge_proj_by_relation / edge_adapter_by_relation
        # in task_models.py), so the padding is never seen as real input.
        self._edge_transport_dim = max(base_pairs_tokens_dim, backbone_tokens_dim)
        self.extension = extension
        self.relative_orientation = relative_orientation
        self.spherical_harmonics_degree = spherical_harmonics_degree
        self.node_normal_sph_degree = node_normal_sph_degree

        super().__init__(**kwargs)

    @staticmethod
    def _load_consolidated_tokens(tokens_path, stem):
        """Load <tokens_path>/consolidated_<stem>.pt ({pdbid: token_dict}), if present.

        *stem* is "residues", "backbone", or "base_pairs" -- a single
        tokens_path can hold more than one of these at once (the "unified
        encoder" case, where the same encoder is used as residue_encoder,
        base_pairs_encoder, and backbone_encoder simultaneously), each
        consolidated separately by consolidate_gnn_tokens.py.

        Returns None when tokens_path is None or this stem hasn't been
        consolidated yet, in which case callers fall back to per-PDB
        torch.load().
        """
        if tokens_path is None:
            return None
        consolidated_path = consolidated_path_for(tokens_path, stem)
        if consolidated_path.exists():
            # mmap: storages stay file-backed (shared page cache across concurrent seeds on
            # one node) instead of each process copying the whole file into its own RAM.
            return torch.load(consolidated_path, weights_only=True, mmap=True)
        return None

    def _pad_edge_token(self, tok: torch.Tensor) -> torch.Tensor:
        """Zero-pad *tok* on the right to the common transport width, if needed."""
        if tok.shape[-1] == self._edge_transport_dim:
            return tok
        return F.pad(tok, (0, self._edge_transport_dim - tok.shape[-1]))

    def __call__(self, rna_graph, features_dict):
        if self.clean_edges:
            base_graph = fix_buggy_edges(
                graph=rna_graph, label=self.etype_key, edge_map=self.edge_map
            )
        else:
            base_graph = rna_graph
        return self.to_pyg(base_graph, features_dict)

    def to_pyg(self, graph, features_dict):
        from torch_geometric.data import Data

        node_map = {
            n: i for i, n in enumerate(
                sorted(graph.nodes(),
                       key=lambda x: (x.split('.')[1], x.split('.')[2]))
            )
        }
        N = len(node_map)

        # ---- Build RNAcoder frames (needed for geometric features) ----------
        needs_frames = (self.relative_orientation
                        or self.spherical_harmonics_degree > 0
                        or self.node_normal_sph_degree > 0)
        if needs_frames:
            origins_np, axes_np, _ = _build_frames_for_graph(graph, node_map)
            # (N, 3), (N, 3, 3) — numpy
            origins   = torch.from_numpy(origins_np)  # (N, 3)
            axes      = torch.from_numpy(axes_np)      # (N, 3, 3)  rows = [x,y,z]

        # ---- Node features: RNAcoder residue tokens -------------------------
        x = None
        # Per-node flag: True where this residue has no entry in
        # residue_tokens (row of x is a zero fallback). See "Missing tokens"
        # in the class docstring.
        x_token_missing = None
        if self.use_residue_tokens:
            if self.residue_tokens_path is None:
                raise ValueError("residue_tokens_path must be specified when use_residue_tokens=True")
            pdbid = graph.graph["pdbid"]
            if self._residue_tokens_cache is not None:
                residue_tokens = self._residue_tokens_cache.get(pdbid)
            else:
                residue_tokens_path = Path(self.residue_tokens_path) / pdbid / f"residues{self.extension}"
                residue_tokens = (
                    torch.load(residue_tokens_path, weights_only=True) if residue_tokens_path.exists() else None
                )
            if residue_tokens is not None:
                x = torch.stack([
                    residue_tokens.get(n, torch.zeros(self.residue_tokens_dim))
                    for n in node_map.keys()
                ])
                x_token_missing = torch.tensor(
                    [n not in residue_tokens for n in node_map.keys()], dtype=torch.bool
                )
            else:
                # No residue-token file at all for this RNA (e.g. its pdbid isn't covered
                # by residue_tokens_path yet) -- same zero/missing-flag fallback as the
                # per-node case above, generalized to every node, rather than leaving x
                # unset: a Data(x=None, ...) sample crashes Batch.from_data_list with
                # KeyError: 'x' the moment it's batched alongside samples that do have x.
                print(f"Missing residue tokens: {pdbid}")
                x = torch.zeros(N, self.residue_tokens_dim)
                x_token_missing = torch.ones(N, dtype=torch.bool)
        elif "nt_features" in features_dict:
            x = torch.stack([features_dict["nt_features"][n] for n in node_map.keys()])

        # ---- Node features: base-plane normal spherical harmonics -----------
        if self.node_normal_sph_degree > 0:
            # z-axis of each frame = base-plane normal = third row of axes matrix
            # axes[i] has rows [x_vec, y_vec, z_vec], so axes[:, 2, :] is z in
            # global coordinates — the normal to the base plane.
            normals = axes[:, 2, :]                    # (N, 3) global unit vectors
            node_sph = _real_sph_harm(self.node_normal_sph_degree, normals)  # (N, (L+1)^2)
            x = torch.cat([x, node_sph], dim=1) if x is not None else node_sph

        # ---- Node targets ---------------------------------------------------
        y = None
        if "nt_targets" in features_dict:
            list_y = [features_dict["nt_targets"][n] for n in node_map.keys()]
            y = torch.cat(list_y) if len(list_y[0]) == 1 else torch.stack(list_y)
        if "rna_targets" in features_dict:
            y = features_dict["rna_targets"].clone().detach()

        # ---- Coordinates for knn/threshold/distance -------------------------
        needs_coords = self.graph_construction in ("knn", "threshold")
        if needs_coords:
            if self.purine_representative != self.pyrimidine_representative:
                all_py  = nx.get_node_attributes(graph, f'xyz_{self.pyrimidine_representative}')
                all_pu  = nx.get_node_attributes(graph, f'xyz_{self.purine_representative}')
                nt_id   = nx.get_node_attributes(graph, 'nt')
                pu_mask = torch.tensor(
                    [1 if nt_id.get(n, "") in ("A", "G") else 0 for n in node_map.keys()]
                )
                py_coords = torch.tensor(
                    [all_py.get(n) or [0., 0., 0.] for n in node_map.keys()]
                )
                pu_coords = torch.tensor(
                    [all_pu.get(n) or [0., 0., 0.] for n in node_map.keys()]
                )
                nucleotide_coords = (pu_coords * pu_mask.view(-1, 1)
                                     + py_coords * (1 - pu_mask).view(-1, 1))
            else:
                all_attrs = nx.get_node_attributes(graph, f'xyz_{self.representative}')
                nucleotide_coords = torch.tensor(
                    [all_attrs.get(n) or [float('nan')] * 3 for n in node_map.keys()]
                )
            dist_matrix = torch.cdist(nucleotide_coords, nucleotide_coords)

        # ---- Build edge_index -----------------------------------------------
        sorted_edges = sorted(
            graph.edges(data=True),
            key=lambda x: (x[0].split('.')[1], x[0].split('.')[2],
                           x[1].split('.')[1], x[1].split('.')[2])
        )
        # Edges the token-routing block below iterates to attach RNAcoder
        # embeddings. Equal to sorted_edges for every graph_construction except
        # "nucleotide_pairs", where the "paired" edges are themselves distance-
        # based rather than FR3D-derived (see that branch) -- token routing
        # must walk that same distance-based edge list, not the FR3D graph's.
        token_routing_edges = sorted_edges

        if self.graph_construction == "knn":
            dm = copy.deepcopy(dist_matrix)
            dm.fill_diagonal_(float('inf'))
            _, indices = dm.topk(self.top_k, largest=False)
            src = torch.arange(N).repeat_interleave(self.top_k)
            edge_index = torch.stack([src, indices.flatten()], dim=0)
            edge_attrs = torch.zeros(edge_index.shape[1], dtype=torch.long)

        elif self.graph_construction == "threshold":
            dm = copy.deepcopy(dist_matrix)
            dm.fill_diagonal_(float('inf'))
            edges = torch.nonzero(dm < self.threshold, as_tuple=False)
            edge_index = edges.t().contiguous()
            edge_attrs = torch.zeros(edge_index.shape[1], dtype=torch.long)

        elif self.graph_construction == "nucleotide_pairs":
            # Sequence (backbone) edges stay FR3D/rnaglib-derived; "paired" edges
            # become every non-consecutive residue pair within
            # self.nucleotide_pair_threshold (C1'-C1'), bypassing FR3D/LW
            # annotation entirely. All base-pair LW families must collapse to the
            # same relation id under self.edge_map (true for RNACODER_EDGE_MAP /
            # representation "2.75D") so a distance-based pairing edge can share
            # that one "paired" id regardless of whether it happens to also be a
            # genuine (FR3D-annotated) base pair.
            paired_relation_ids = {self.edge_map[lw] for lw in base_pair_labels}
            if len(paired_relation_ids) != 1:
                raise ValueError(
                    "graph_construction='nucleotide_pairs' requires an edge_map that collapses "
                    "every base-pair LW family to a single relation id (e.g. RNACODER_EDGE_MAP / "
                    "representation '2.75D'), so distance-based pairing edges can share that id."
                )
            paired_relation_id = next(iter(paired_relation_ids))

            backbone_edges = [(u, v, d) for u, v, d in sorted_edges if d.get(self.etype_key) in ("B35", "B53")]
            backbone_pairs = {frozenset((u, v)) for u, v, _ in backbone_edges}

            # node_map iterates nodes in canonical (chain, resnum) order (see its
            # construction above), matching the order ResiduePairDataset's
            # _get_nucleotide_pair_candidates uses when this encoder's GNN-tasks
            # embeddings were computed -- so cKDTree.query_pairs' i<j convention
            # yields the same "residue_i_residue_j" key on both sides.
            valid_nodes = [n for n in node_map if graph.nodes[n].get("heavy_atoms", {}).get("C1'") is not None]
            pairing_edges = []
            if len(valid_nodes) >= 2:
                coords_np = np.asarray(
                    [graph.nodes[n]["heavy_atoms"]["C1'"] for n in valid_nodes], dtype=float
                )
                atom_contact = self.nucleotide_pair_criterion == "atom_contact"
                if atom_contact:
                    # Only bounds the candidate set; the precise test below is all-atom.
                    # Two residues can be in contact while their C1' atoms sit much
                    # further apart than the contact distance itself.
                    query_radius = self.nucleotide_pair_coarse_radius
                    heavy_atom_coords = {
                        n: np.asarray(
                            [xyz for xyz in graph.nodes[n]["heavy_atoms"].values() if xyz is not None],
                            dtype=float,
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
                    dist = float(np.linalg.norm(coords_np[a] - coords_np[b]))
                    if dist < self.nucleotide_pair_min_distance:
                        # Duplicate/near-duplicate residue position, not a real
                        # interaction -- see nucleotide_pair_min_distance docstring.
                        # Checked on C1'-C1' under both criteria: it flags residue-level
                        # duplication, not the atom-contact criterion itself.
                        continue
                    if atom_contact:
                        atoms_u, atoms_v = heavy_atom_coords[u], heavy_atom_coords[v]
                        if len(atoms_u) == 0 or len(atoms_v) == 0:
                            continue
                        dmat = np.linalg.norm(atoms_u[:, None, :] - atoms_v[None, :, :], axis=-1)
                        if dmat.min() >= self.nucleotide_pair_contact_distance:
                            continue
                    # Both directions, so that each residue receives its contact partner's
                    # messages (target-side aggregation). The nucleotide-pair encoder only has
                    # the (u, v) token, u < v: the reverse edge reuses it (token_key).
                    pair_data = {self.etype_key: "NUCLEOTIDE_PAIR", "token_key": f"{u}_{v}"}
                    pairing_edges.append((u, v, pair_data))
                    pairing_edges.append((v, u, pair_data))

            token_routing_edges = sorted(
                backbone_edges + pairing_edges,
                key=lambda x: (x[0].split('.')[1], x[0].split('.')[2],
                               x[1].split('.')[1], x[1].split('.')[2])
            )
            edge_index = torch.tensor(
                [[node_map[u], node_map[v]] for u, v, _ in token_routing_edges],
                dtype=torch.long
            ).T
            edge_attrs = torch.tensor([
                self.edge_map[d[self.etype_key]] if d[self.etype_key] in ("B35", "B53") else paired_relation_id
                for _, _, d in token_routing_edges
            ])

        else:
            edge_index = torch.tensor(
                [[node_map[u], node_map[v]] for u, v, _ in sorted_edges],
                dtype=torch.long
            ).T
            edge_attrs = torch.tensor(
                [self.edge_map[d[self.etype_key]] for _, _, d in sorted_edges]
            )

        E = edge_index.shape[1]

        # ---- Edge features --------------------------------------------------
        edge_feats_list = []

        # RNAcoder edge tokens — base-pair and backbone tokens are independent:
        # either can be enabled without the other, in which case edges of the
        # disabled relation type get a zero token instead of a real embedding
        # (e.g. to evaluate one encoder's added value in isolation, without a
        # companion encoder's embeddings on the other edge type).
        # Per-edge flag: True exactly where the token is a zero fallback for a
        # genuinely missing embedding (lookup failure) rather than for a
        # deliberately disabled
        # token type. See "Missing tokens" in the class docstring.
        edge_token_missing = None
        if self.use_base_pair_tokens or self.use_backbone_tokens:
            pdbid = graph.graph["pdbid"]
            backbone_tokens = {}
            if self.use_backbone_tokens:
                if self.backbone_tokens_path is None:
                    raise ValueError("backbone_tokens_path must be specified when use_backbone_tokens=True")
                if self._backbone_tokens_cache is not None:
                    backbone_tokens = self._backbone_tokens_cache.get(pdbid) or {}
                    if not backbone_tokens:
                        print(f"Missing backbone embeddings for RNA {pdbid}")
                else:
                    backbone_tokens_path = Path(self.backbone_tokens_path) / pdbid / f"backbone{self.extension}"
                    if backbone_tokens_path.exists():
                        backbone_tokens = torch.load(backbone_tokens_path, weights_only=True)
                    else:
                        # No embeddings were computed for this RNA at all (e.g. none of
                        # its dinucleotides had the atoms needed to build one):
                        # fall back to the empty dict so every edge below hits the
                        # per-pair "missing embedding" branch and gets a zero token.
                        print(f"Missing backbone embeddings for RNA {pdbid}")

            base_pair_tokens = {}
            if self.use_base_pair_tokens:
                if self.base_pairs_tokens_path is None:
                    raise ValueError("base_pairs_tokens_path must be specified when use_base_pair_tokens=True")
                # Filter out RNAs with no "paired" edges at all -- FR3D base pairs in the
                # default graph_construction, or distance-based nucleotide pairs under
                # "nucleotide_pairs" (where NUCLEOTIDE_PAIR is not itself in base_pair_labels).
                has_bp = any(
                    d[self.etype_key] in base_pair_labels or d[self.etype_key] == "NUCLEOTIDE_PAIR"
                    for _, _, d in token_routing_edges
                )
                if self._base_pairs_tokens_cache is not None:
                    base_pair_tokens = self._base_pairs_tokens_cache.get(pdbid) or {}
                    if has_bp and not base_pair_tokens:
                        print(f"Missing base pair embeddings for RNA {pdbid}")
                else:
                    base_pairs_tokens_path = Path(self.base_pairs_tokens_path) / pdbid / f"{self._paired_tokens_stem}{self.extension}"
                    if has_bp and base_pairs_tokens_path.exists():
                        base_pair_tokens = torch.load(base_pairs_tokens_path, weights_only=True)
                    elif has_bp:
                        print(f"Missing base pair embeddings for RNA {pdbid}")

            tok_list = []
            missing_list = []
            for u, v, data in token_routing_edges:
                key = f"{u}_{v}"
                edge_label = data[self.etype_key]
                # NUCLEOTIDE_PAIR (graph_construction="nucleotide_pairs" distance-based
                # pairing edges) reuses the exact same base_pair_tokens lookup as a
                # genuine FR3D base pair -- it is the "paired" relation's alternative
                # edge source, not a separate token type.
                if edge_label in base_pair_labels or edge_label == "NUCLEOTIDE_PAIR":
                    if not self.use_base_pair_tokens:
                        tok, missing = torch.zeros(self._edge_transport_dim), False
                    else:
                        # A NUCLEOTIDE_PAIR edge's token is the one of its (u, v), u < v, pair.
                        key = data.get("token_key", key)
                        try:
                            tok, missing = self._pad_edge_token(base_pair_tokens[key]), False
                        except:
                            print(f"Embedding not found for base pair {key}")
                            tok, missing = torch.zeros(self._edge_transport_dim), True
                # If 5'-3' backbone edge, take the RNAcoder embedding of the dinucleotide
                elif edge_label=="B35":
                    if not self.use_backbone_tokens:
                        tok, missing = torch.zeros(self._edge_transport_dim), False
                    else:
                        try:
                            tok, missing = self._pad_edge_token(backbone_tokens[key]), False
                        except:
                            print(f"Embedding not found for dinucleotide {key}")
                            tok, missing = torch.zeros(self._edge_transport_dim), True
                # If 3'-5' backbone edge, take the RNAcoder embedding of the reverse dinucleotide
                else:
                    if not self.use_backbone_tokens:
                        tok, missing = torch.zeros(self._edge_transport_dim), False
                    else:
                        try:
                            tok, missing = self._pad_edge_token(backbone_tokens[f"{v}_{u}"]), False
                        except:
                            print(f"Embedding not found for dinucleotide {v}_{u}")
                            tok, missing = torch.zeros(self._edge_transport_dim), True
                tok_list.append(tok)
                missing_list.append(missing)
            edge_feats_list.append(torch.stack(tok_list))
            edge_token_missing = torch.tensor(missing_list, dtype=torch.bool)

        # ---- Geometric features using RNAcoder frames -----------------------

        if self.relative_orientation:
            # R_ij = axes_i @ axes_j.T
            # axes rows are [x,y,z], so axes_i @ axes_j.T gives the rotation
            # that expresses frame j's axes in frame i's coordinate system.
            Ai = axes[edge_index[0]]                    # (E, 3, 3)
            Aj = axes[edge_index[1]]                    # (E, 3, 3)
            R_ij = torch.bmm(Ai, Aj.transpose(1, 2))   # (E, 3, 3)
            edge_feats_list.append(R_ij.reshape(E, 9))  # (E, 9)

        if self.spherical_harmonics_degree > 0:
            # Direction from origin_i to origin_j, expressed in frame i
            # d_global = origin_j - origin_i
            # d_local  = axes_i @ d_global  (since axes rows are basis vectors)
            oi = origins[edge_index[0]]                 # (E, 3)
            oj = origins[edge_index[1]]                 # (E, 3)
            d_global = oj - oi                          # (E, 3)
            norms = d_global.norm(dim=1, keepdim=True).clamp(min=1e-6)
            d_unit_global = d_global / norms            # (E, 3) unit vector, global frame

            Ai = axes[edge_index[0]]                    # (E, 3, 3)
            # axes_i @ d: matrix-vector per edge
            d_local = torch.bmm(Ai, d_unit_global.unsqueeze(-1)).squeeze(-1)  # (E, 3)

            sph = _real_sph_harm(self.spherical_harmonics_degree, d_local)  # (E, (L+1)^2)
            edge_feats_list.append(sph)

        if self.distance_edge_features:
            # edge_index rows follow token_routing_edges in every construction but knn/threshold
            if self.graph_construction in ("knn", "threshold"):
                raise ValueError(f"distance_edge_features is not supported with graph_construction={self.graph_construction!r}")
            heavy = {}
            for n in node_map:
                xyz = [c for c in graph.nodes[n].get("heavy_atoms", {}).values() if c is not None]
                heavy[n] = np.asarray(xyz, dtype=float) if xyz else None
            d_min = torch.full((E,), float("nan"))
            for e, (u, v, _) in enumerate(token_routing_edges):
                if heavy[u] is not None and heavy[v] is not None:
                    d_min[e] = float(np.linalg.norm(heavy[u][:, None, :] - heavy[v][None, :, :], axis=-1).min())
            centers = torch.linspace(0.0, DISTANCE_RBF_MAX, DISTANCE_NUM_RBF)
            width = (centers[1] - centers[0]).item()
            rbf = torch.exp(-(((d_min.unsqueeze(-1) - centers) / width) ** 2))
            edge_feats_list.append(torch.nan_to_num(rbf, nan=0.0))  # (E, DISTANCE_NUM_RBF)

        # ---- Assemble -------------------------------------------------------
        edge_feats = (
            torch.cat(edge_feats_list, dim=1).float() if edge_feats_list else None
        )

        return Data(x=x, y=y,
                    edge_attr=edge_attrs,
                    edge_index=edge_index,
                    edge_feats=edge_feats,
                    x_token_missing=x_token_missing,
                    edge_token_missing=edge_token_missing)

    @property
    def name(self):
        return "graph"

    def batch(self, samples):
        from torch_geometric.data import Batch
        batch = Batch.from_data_list(samples)
        batch.edge_index = batch.edge_index.to(torch.int64)
        batch.edge_attr  = batch.edge_attr.to(torch.int64)
        try:
            batch.edge_feats = batch.edge_feats.to(torch.float32)
            batch.has_edge_feats_mask = torch.tensor(
                [~torch.isnan(s.edge_feats).any() for s in samples]
            )
        except Exception:
            pass
        return batch