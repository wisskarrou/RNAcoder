import numpy as np
import torch
import torch.nn.functional as F
from torch.nn import BatchNorm1d, Dropout
from torch_geometric.nn import RGCNConv, GCNConv, NNConv, GATConv, RGATConv, TransformerConv, GraphNorm, global_mean_pool
from torch_geometric.utils import softmax as pyg_softmax

from rnaglib.utils.misc import tonumpy
from RNAcoder.constants import RNACODER_EDGE_MAP

_REL_B53 = RNACODER_EDGE_MAP["B53"]
_REL_B35 = RNACODER_EDGE_MAP["B35"]
_REL_BASE_PAIR = RNACODER_EDGE_MAP["cWW"]


def _build_edge_mp_relation_reduction_map(num_relation, b53_idx, b35_idx, base_pair_indices):
    """Collapse the ``num_relation**2`` raw (rel_a, rel_b) line-graph relations
    down to a smaller set, for a linear (B53/B35) backbone with base-pair
    relations ``base_pair_indices``:

    - (B53, B53) and (B35, B35) both mean "chain continues one more residue",
      just seen from opposite traversal directions, and are merged into one id.
    - (B53, B35) and (B35, B53) can never occur (a residue has at most one 5'
      and one 3' neighbor, so b would always be a's own excluded reverse edge)
      and are mapped onto that same (never populated) id.
    - every (backbone, base-pair) / (base-pair, backbone) / (base-pair,
      base-pair) combination keeps its own distinct id.

    :returns: (mapping (num_relation, num_relation) long tensor, num_line_relations)
    """
    bp_indices = sorted(base_pair_indices)
    mapping = torch.zeros(num_relation, num_relation, dtype=torch.long)
    next_id = 0

    continue_id = next_id
    next_id += 1
    mapping[b53_idx, b53_idx] = continue_id
    mapping[b35_idx, b35_idx] = continue_id
    mapping[b53_idx, b35_idx] = continue_id  # dead combination, never populated
    mapping[b35_idx, b53_idx] = continue_id  # dead combination, never populated

    for p in bp_indices:
        mapping[b53_idx, p] = next_id; next_id += 1
        mapping[b35_idx, p] = next_id; next_id += 1
        mapping[p, b53_idx] = next_id; next_id += 1
        mapping[p, b35_idx] = next_id; next_id += 1
    for p in bp_indices:
        for q in bp_indices:
            mapping[p, q] = next_id; next_id += 1

    return mapping, next_id


def _build_edge_line_graph(edge_index, edge_type, num_relation, relation_reduction_map=None):
    """Line graph for GearNet-style edge message passing, WITHOUT geometry.

    Each ORIGINAL edge becomes a node; a directed line-graph edge a -> b exists
    whenever original edge a's head is edge b's tail (they are chained through a
    shared nucleotide), excluding a's own reverse edge. Because RNA nodes carry a
    global index, this head==tail join never crosses graphs inside a batch, so no
    batch vector is needed.

    The line-graph relation type is the ORDERED PAIR of the two original edge
    types, (rel_a, rel_b) -> rel_a * R + rel_b (R = num_relation), unless
    ``relation_reduction_map`` is given, in which case (rel_a, rel_b) is looked
    up in it instead (see ``_build_edge_mp_relation_reduction_map``). E.g. a
    backbone edge feeding a base-pair edge is a distinct relation from a
    base-pair feeding a backbone edge. This replaces GearNet's angle-bin
    relation (which needs coordinates we deliberately do not use) with the
    base-pair / backbone topology that already defines the graph.

    Also returns, for every line-graph edge a -> b, the index (into the
    ORIGINAL RNA graph's nodes) of the shared nucleotide that joins them
    (``dst[a] == src[b]`` by construction) -- the physical node whose original
    feature can be used as that line-graph edge's own edge feature.

    Returns (line_edge_index (2, L), line_edge_type (L,), line_edge_shared_node
    (L,)); the line graph has R * R relations, or however many
    ``relation_reduction_map`` maps onto.
    """
    src, dst = edge_index[0], edge_index[1]
    E = src.size(0)
    device = src.device
    empty = (torch.zeros(2, 0, dtype=torch.long, device=device),
             torch.zeros(0, dtype=torch.long, device=device),
             torch.zeros(0, dtype=torch.long, device=device))
    if E == 0:
        return empty
    # For each edge a with head dst[a], find every edge b whose tail src[b] == dst[a].
    order = torch.argsort(src)
    src_sorted = src[order]
    left = torch.searchsorted(src_sorted, dst, right=False)
    right = torch.searchsorted(src_sorted, dst, right=True)
    counts = right - left                                  # (E,) successors per edge a
    total = int(counts.sum().item())
    if total == 0:
        return empty
    a_idx = torch.repeat_interleave(torch.arange(E, device=device), counts)
    block_start = torch.repeat_interleave(left, counts)
    within = torch.arange(total, device=device) - torch.repeat_interleave(
        torch.cumsum(counts, 0) - counts, counts
    )
    b_idx = order[block_start + within]
    keep = dst[b_idx] != src[a_idx]                        # drop a's own reverse edge
    a_idx, b_idx = a_idx[keep], b_idx[keep]
    line_edge_index = torch.stack([a_idx, b_idx], dim=0)
    line_edge_shared_node = dst[a_idx]                      # == src[b_idx]
    rel_a, rel_b = edge_type[a_idx].long(), edge_type[b_idx].long()
    if relation_reduction_map is not None:
        line_edge_type = relation_reduction_map[rel_a, rel_b]
    else:
        line_edge_type = rel_a * num_relation + rel_b
    return line_edge_index, line_edge_type, line_edge_shared_node


class RelationalGraphConv(torch.nn.Module):
    """RGCN (Schlichtkrull et al., 2018) with optional continuous edge features,
    ported from ``torchdrug.layers.RelationalGraphConv``.

    The layer stays as close as possible to the original RGCN and only adds the
    ability to consume a per-edge feature *inside the message*. Two fusion
    schemes are supported (``edge_fusion``):

        "additive":        m_{j->i} = x_j + MLP_e(e_{ij})
        "additive_linear": m_{j->i} = x_j + Linear_e(e_{ij})
        "film":            m_{j->i} = (1 + gamma(e_{ij})) * x_j + beta(e_{ij})
        "film_gate":       m_{j->i} = (1 + gamma(e_{ij})) * x_j
        "nnconv":          m_{j->i} = reshape(MLP_e(e_{ij}), (d, d)) @ x_j

    ``"additive"`` is the original scheme: a (now non-linear, 2-layer MLP)
    projection of the edge embedding is added to the source-node message.
    ``"additive_linear"`` is the same additive scheme but with the MLP
    replaced by a single ``torch.nn.Linear`` (no hidden layer, no
    nonlinearity): a strictly less expressive, cheaper variant of
    ``"additive"``.
    ``"film"`` instead lets the edge embedding gate *and* shift the message
    (FiLM, Perez et al. 2018) via two small 2-layer MLPs (``gamma_mlp`` /
    ``beta_mlp``), so the embedding can modulate how much of the neighbor's
    feature passes through instead of only offsetting it by a fixed amount.
    ``"film_gate"`` keeps only the multiplicative ``gamma_mlp`` term (no
    ``beta_mlp``), i.e. a pure gate on the neighbor's feature with no additive
    shift. Both ``gamma_mlp`` and ``beta_mlp`` have their final layer
    zero-initialized and ``gamma`` enters as ``(1 + gamma)``, so at
    initialization the FiLM path is an identity pass-through (``m = x_j``) and
    the modulation is learned as a residual on top, instead of nulling the
    neighbor's message when ``gamma`` starts near zero.
    ``"nnconv"`` ports ``torch_geometric.nn.NNConv``'s edge-conditioned filter
    into this relational layer: a small MLP (``nnconv_mlp``) maps the edge
    embedding to a full ``input_dim x input_dim`` matrix, which is applied to
    the neighbor's feature by batched matrix-vector product (``x_j @ W_e``)
    instead of only shifting or gating it elementwise. This is strictly more
    expressive than ``"film"``/``"film_gate"`` (a full linear map instead of a
    diagonal one) at the cost of ``input_dim**2`` output units per edge.

        u_{i,r}  = mean_{j in N_r(i)} m_{j->i}            (per relation r)
        h_i'     = W_self x_i + W_rel [u_{i,0}; ...; u_{i,R-1}]

    The per-relation aggregation itself (``aggregation``) is also swappable,
    independently of ``edge_fusion``, while ``W_self``/``W_rel`` and the rest
    of the layer stay identical:

        "mean":      u_{i,r} = mean_{j in N_r(i)} m_{j->i}       (default, above)
        "gin":       u_{i,r} = sum_{j in N_r(i)} m_{j->i}
        "attention": u_{i,r} = sum_{j in N_r(i)} alpha_{ij} m_{j->i},
                     alpha_{ij} = softmax_{j in N_r(i)}(a^T LeakyReLU(W_q h_i + W_k m_{j->i}))

    ``"gin"`` replaces the normalized mean with an unnormalized sum (GIN,
    Xu et al. 2019): injective on neighbourhood multisets, unlike the mean.
    ``"attention"`` replaces the uniform mean with a learned, softmax-normalized
    weighting of each neighbor's (already edge-fused) message, GATv2-style
    (Brody et al. 2021), normalized within each (target node, relation) group.

    If ``update_edge_feats`` is True, the edge embedding is also refined after
    this layer as a residual function of its own previous state and the
    just-updated state of its source node:

        e_{ij}^{(l+1)} = e_{ij}^{(l)} + MLP([e_{ij}^{(l)}, h_j^{(l+1)}])

    so geometric information can accumulate context across layers instead of
    being re-injected identically (and un-transformed by any nonlinearity, as
    in the original ``edge_linear``) at every layer. When ``False``, the edge
    embedding passed to the next layer is unchanged (original behaviour).

    Every relation carries the edge embedding: ``edge_attr`` is passed through
    ``edge_linear``/``gamma_mlp``/``beta_mlp`` for all edges regardless of
    relation type.

    When ``edge_input_dim`` is ``None`` (or ``edge_attr`` is ``None`` at call
    time) the edge term vanishes and the layer is exactly standard RGCN, so the
    same layer serves both the ``use_edge_tokens`` model and the no-token
    baseline.

    BatchNorm / activation are intentionally left out (applied by ``PygModel``
    after each conv, like the other conv layers in this module).

    :param input_dim: node feature dim (== ``hidden_channels`` in ``PygModel``).
    :param output_dim: output node feature dim.
    :param num_relation: number of discrete edge types (relations).
    :param edge_input_dim: dim of the per-edge feature passed at call time
        (already projected by ``PygModel.edge_proj``); ``None`` disables the
        edge term.
    :param edge_fusion: ``"additive"``, ``"additive_linear"``, ``"film"``,
        ``"film_gate"`` or ``"nnconv"``, see above.
    :param update_edge_feats: whether to refine the edge embedding after this
        layer, see above.
    :param aggregation: ``"mean"``, ``"gin"`` or ``"attention"``, see above.
    """

    eps = 1e-10

    def __init__(
        self,
        input_dim,
        output_dim,
        num_relation,
        edge_input_dim=None,
        edge_fusion="additive",
        update_edge_feats=False,
        aggregation="mean",
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_relation = num_relation
        self.edge_input_dim = edge_input_dim
        self.edge_fusion = edge_fusion
        self.update_edge_feats = update_edge_feats
        if aggregation not in ("mean", "gin", "attention"):
            raise ValueError(
                f"Unknown aggregation {aggregation!r}, expected 'mean', 'gin' or 'attention'"
            )
        self.aggregation = aggregation

        self.self_loop = torch.nn.Linear(input_dim, output_dim)
        self.linear = torch.nn.Linear(num_relation * input_dim, output_dim)

        self.edge_linear = None
        self.gamma_mlp = None
        self.beta_mlp = None
        self.nnconv_mlp = None
        self.edge_update_mlp = None

        self.att_q = None
        self.att_k = None
        self.att_vec = None
        self.att_leaky_relu = None
        if aggregation == "attention":
            self.att_q = torch.nn.Linear(input_dim, input_dim)
            self.att_k = torch.nn.Linear(input_dim, input_dim)
            self.att_vec = torch.nn.Parameter(torch.empty(1, input_dim))
            self.att_leaky_relu = torch.nn.LeakyReLU(0.2)
            torch.nn.init.xavier_uniform_(self.att_vec)

        if edge_input_dim:
            if edge_fusion in ("film", "film_gate"):
                self.gamma_mlp = torch.nn.Sequential(
                    torch.nn.Linear(edge_input_dim, input_dim),
                    torch.nn.ReLU(),
                    torch.nn.Linear(input_dim, input_dim),
                )
                # Zero-init the final layer so gamma == 0 at init: combined with
                # the (1 + gamma) reparameterization in forward(), the FiLM path
                # then starts as an identity pass-through (message unchanged) and
                # the network learns modulation as a residual on top.
                torch.nn.init.zeros_(self.gamma_mlp[-1].weight)
                torch.nn.init.zeros_(self.gamma_mlp[-1].bias)
                if edge_fusion == "film":
                    self.beta_mlp = torch.nn.Sequential(
                        torch.nn.Linear(edge_input_dim, input_dim),
                        torch.nn.ReLU(),
                        torch.nn.Linear(input_dim, input_dim),
                    )
                    # Zero-init so beta == 0 at init (no additive shift initially).
                    torch.nn.init.zeros_(self.beta_mlp[-1].weight)
                    torch.nn.init.zeros_(self.beta_mlp[-1].bias)
            elif edge_fusion == "additive":
                self.edge_linear = torch.nn.Sequential(
                    torch.nn.Linear(edge_input_dim, input_dim),
                    torch.nn.ReLU(),
                    torch.nn.Linear(input_dim, input_dim),
                )
            elif edge_fusion == "additive_linear":
                self.edge_linear = torch.nn.Linear(edge_input_dim, input_dim)
            elif edge_fusion == "nnconv":
                # Mirrors torch_geometric.nn.NNConv's edge network: a bottleneck
                # MLP maps the edge embedding to a full input_dim x input_dim
                # filter, applied to the neighbor's feature by batched
                # matrix-vector product in forward(). The 32-wide hidden layer
                # matches the existing edge_gcn + nnconv NNConv instantiation
                # above (PygModel.__init__), so parameter count doesn't explode
                # with input_dim**2 regardless of hidden_channels.
                self.nnconv_mlp = torch.nn.Sequential(
                    torch.nn.Linear(edge_input_dim, 32),
                    torch.nn.ReLU(),
                    torch.nn.Linear(32, input_dim * input_dim),
                )
            else:
                raise ValueError(
                    f"Unknown edge_fusion {edge_fusion!r}, expected 'additive', "
                    "'additive_linear', 'film', 'film_gate' or 'nnconv'"
                )

            if update_edge_feats:
                self.edge_update_mlp = torch.nn.Sequential(
                    torch.nn.Linear(edge_input_dim + input_dim, input_dim),
                    torch.nn.ReLU(),
                    torch.nn.Linear(input_dim, edge_input_dim),
                )

    def forward(self, x, edge_index, edge_type, edge_attr=None):
        node_in, node_out = edge_index[0], edge_index[1]

        # ---- message: source node feature (+ edge fusion) --------------------
        message = x[node_in]
        if edge_attr is not None:
            if self.edge_fusion == "film" and self.gamma_mlp is not None:
                message = (1 + self.gamma_mlp(edge_attr)) * message + self.beta_mlp(edge_attr)
            elif self.edge_fusion == "film_gate" and self.gamma_mlp is not None:
                message = (1 + self.gamma_mlp(edge_attr)) * message
            elif self.edge_fusion == "nnconv" and self.nnconv_mlp is not None:
                weight = self.nnconv_mlp(edge_attr).view(-1, self.input_dim, self.input_dim)
                message = torch.bmm(message.unsqueeze(1), weight).squeeze(1)
            elif self.edge_linear is not None:
                message = message + self.edge_linear(edge_attr)

        # ---- aggregate per (target node, relation) ---------------------------
        # edge_type routes each message into its relation-specific slot: the
        # flattened index node_out * R + edge_type sends B53 / B35 / base-pair
        # messages of the same target node to distinct rows.
        N, R = x.size(0), self.num_relation
        index = node_out * R + edge_type.long()          # (E,) flattened index
        dim_size = N * R

        if self.aggregation == "attention":
            logits = (
                self.att_leaky_relu(self.att_q(x)[node_out] + self.att_k(message)) * self.att_vec
            ).sum(dim=-1)
            alpha = pyg_softmax(logits, index, num_nodes=dim_size)
            num = torch.zeros(dim_size, self.input_dim, dtype=message.dtype, device=x.device)
            num.index_add_(0, index, alpha.unsqueeze(-1) * message)
            update = num.view(N, R * self.input_dim)
        elif self.aggregation == "gin":
            num = torch.zeros(dim_size, self.input_dim, dtype=message.dtype, device=x.device)
            num.index_add_(0, index, message)
            update = num.view(N, R * self.input_dim)
        else:
            num = torch.zeros(dim_size, self.input_dim, dtype=message.dtype, device=x.device)
            num.index_add_(0, index, message)
            den = torch.zeros(dim_size, 1, dtype=message.dtype, device=x.device)
            den.index_add_(0, index, torch.ones(index.size(0), 1, dtype=message.dtype, device=x.device))
            update = (num / (den + self.eps)).view(N, R * self.input_dim)

        # ---- combine: relation-specific weight (via flattened linear) + self-loop
        out = self.linear(update) + self.self_loop(x)

        # ---- optionally refine the edge embedding for the next layer --------
        new_edge_attr = edge_attr
        if self.update_edge_feats and self.edge_update_mlp is not None and edge_attr is not None:
            src_state = out[node_in]  # updated state of the edge's source node (j)
            delta = self.edge_update_mlp(torch.cat([edge_attr, src_state], dim=-1))
            new_edge_attr = edge_attr + delta

        return out, new_edge_attr


class EdgeAttentionConv(torch.nn.Module):
    """Edge-conditioned attention (option A): a GATv2-style layer in which the
    per-edge RNAcoder token enters the attention logit directly, so the edge
    embedding decides *how much* each neighbor contributes to a node — instead
    of being an additive offset the optimizer can null out (as in the
    ``edge_rgcn`` additive fusion). Motivated by the finding that the base-pair
    / backbone tokens are barely used downstream: attention is a harder channel
    to ignore, since suppressing a token that gates a neighbor changes the whole
    aggregate.

    Attention logit (GATv2, Brody et al. 2021), per directed edge j -> i:

        e_{ij} = a^T LeakyReLU(W_q h_i + W_k h_j + W_e edge_{ij})
        alpha_{ij} = softmax_i(e_{ij})        (over i's incoming neighbors)

    Message value is **relation-specific** (one weight block per relation), so
    the layer keeps the 2.75D design: distinct matrices for base-pair / B35 /
    B53 edges, but a single shared matrix for *all* base pairs (LW-blind), since
    ``num_relation`` is ``num_unique_edge_attrs`` == 3 for the 2.75D edge map:

        v_{ij}  = W_val[r_{ij}] h_j
        h_i'    = W_self h_i + sum_{j in N(i)} alpha_{ij} v_{ij}

    The edge token is passed through unchanged (this layer does not refine it),
    so the ``x, edge_feats = conv(...)`` call site in ``PygModel.forward`` still
    works. When ``edge_attr`` is ``None`` the W_e term drops and the layer is a
    plain relational GATv2.

    :param input_dim: node feature dim (== ``hidden_channels``).
    :param output_dim: output node feature dim.
    :param num_relation: number of discrete edge relations (3 for 2.75D).
    :param edge_input_dim: dim of the per-edge feature passed at call time
        (already projected by ``PygModel``); ``None`` disables the edge term.
    """

    def __init__(self, input_dim, output_dim, num_relation, edge_input_dim=None):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_relation = num_relation
        self.edge_input_dim = edge_input_dim

        self.lin_q = torch.nn.Linear(input_dim, output_dim)
        self.lin_k = torch.nn.Linear(input_dim, output_dim)
        self.lin_e = torch.nn.Linear(edge_input_dim, output_dim) if edge_input_dim else None
        # Relation-specific value transform: one (input_dim -> output_dim) block
        # per relation, applied by gathering the source node's block for each
        # edge's relation. Shared across all base pairs (LW-blind) by construction.
        self.lin_val = torch.nn.Linear(input_dim, num_relation * output_dim, bias=False)
        self.self_loop = torch.nn.Linear(input_dim, output_dim)
        self.att = torch.nn.Parameter(torch.empty(1, output_dim))
        self.leaky_relu = torch.nn.LeakyReLU(0.2)
        torch.nn.init.xavier_uniform_(self.att)

    def forward(self, x, edge_index, edge_type, edge_attr=None):
        node_in, node_out = edge_index[0], edge_index[1]  # src (j), dst (i)

        # ---- attention logits (GATv2): a . LeakyReLU(W_q h_i + W_k h_j + W_e e)
        g = self.lin_q(x)[node_out] + self.lin_k(x)[node_in]
        if edge_attr is not None and self.lin_e is not None:
            g = g + self.lin_e(edge_attr)
        alpha = (self.leaky_relu(g) * self.att).sum(dim=-1)      # (E,)
        alpha = pyg_softmax(alpha, node_out, num_nodes=x.size(0))  # normalized per dst

        # ---- relation-specific value of the source node ---------------------
        val = self.lin_val(x).view(-1, self.num_relation, self.output_dim)  # (N, R, d)
        v = val[node_in, edge_type.long()]                       # (E, d)
        message = alpha.unsqueeze(-1) * v                        # (E, d)

        # ---- aggregate at target node + self-loop ---------------------------
        out = torch.zeros(x.size(0), self.output_dim, dtype=x.dtype, device=x.device)
        out.index_add_(0, node_out, message)
        out = out + self.self_loop(x)

        return out, edge_attr


class RGINConv(torch.nn.Module):
    """Relational GIN (Xu et al., 2019, made relational): the vanilla GINConv
    learns a single aggregation MLP shared by every edge, regardless of its
    relation type. This layer instead learns one distinct 2-layer aggregation
    MLP AND one distinct learnable ``eps`` per relation (base pair / B35 /
    B53 in the 2.75D edge map), the GIN analogue of how ``RelationalGraphConv``
    gives every relation its own weight block instead of one shared linear:

        u_{i,r} = sum_{j in N_r(i)} x_j                        (SUM aggregation, per relation r)
        h_i'    = sum_r MLP_r( (1 + eps_r) * x_i + u_{i,r} )

    SUM aggregation (not mean, as in RGCN) is kept because it is injective on
    neighbourhood multisets, which is what makes GIN match the 1-WL test;
    relation-specific ``eps_r`` lets each relation weigh its own node's
    previous state independently of the others.

    Node-only: it ignores continuous per-edge features, only their discrete
    relation id (``edge_type``), which it needs in ``forward`` to route each
    neighbor's message into the right relation's aggregate and MLP -- exactly
    like ``RGCNConv`` / ``RelationalGraphConv`` take ``edge_type``.

    :param input_dim: node feature dim (== ``hidden_channels`` in ``PygModel``).
    :param output_dim: output node feature dim.
    :param num_relation: number of discrete edge types (relations).
    :param train_eps: whether ``eps_r`` is learned (True) or fixed at 0.
    """

    def __init__(self, input_dim, output_dim, num_relation, train_eps=True):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_relation = num_relation

        self.mlps = torch.nn.ModuleList([
            torch.nn.Sequential(
                torch.nn.Linear(input_dim, output_dim),
                torch.nn.ReLU(),
                torch.nn.Linear(output_dim, output_dim),
            )
            for _ in range(num_relation)
        ])
        if train_eps:
            self.eps = torch.nn.Parameter(torch.zeros(num_relation))
        else:
            self.register_buffer("eps", torch.zeros(num_relation))

    def forward(self, x, edge_index, edge_type):
        node_in, node_out = edge_index[0], edge_index[1]
        N, R = x.size(0), self.num_relation

        # ---- per-relation SUM aggregation of neighbor features --------------
        message = x[node_in]
        index = node_out * R + edge_type.long()
        dim_size = N * R
        agg = torch.zeros(dim_size, self.input_dim, dtype=x.dtype, device=x.device)
        agg.index_add_(0, index, message)
        agg = agg.view(N, R, self.input_dim)

        # ---- relation-specific GIN update, summed across relations ----------
        out = x.new_zeros(N, self.output_dim)
        for r in range(R):
            out = out + self.mlps[r]((1 + self.eps[r]) * x + agg[:, r, :])
        return out


class EdgeRGINConv(torch.nn.Module):
    """Relational GINE (edge-feature-aware GIN, Hu et al. 2020, made
    relational): extends ``RGINConv`` with a per-relation edge encoder so the
    RNAcoder base-pair / backbone edge tokens enter the message, while keeping
    GIN's injective SUM aggregation and, like ``RGINConv``, one distinct
    aggregation MLP per relation (instead of one shared MLP + one shared edge
    encoder as in vanilla ``GINEConv``):

        m_{j->i,r} = ReLU(x_j + W_e[r] e_{ij})                  (per-relation edge weight matrix)
        u_{i,r}    = sum_{j in N_r(i)} m_{j->i,r}
        h_i'       = sum_r MLP_r( (1 + eps_r) * x_i + u_{i,r} )

    Both ``W_e[r]`` (``edge_lins``) and ``MLP_r`` (``mlps``) are distinct per
    relation type, so the aggregation MLP AND the edge-token projection are
    both relation-specific.

    Takes both ``edge_type`` (discrete relation id) and ``edge_attr``
    (continuous per-edge RNAcoder token) in ``forward``, exactly like
    ``RelationalGraphConv`` in its ``edge_rgcn`` (edge-aware) mode.

    :param input_dim: node feature dim (== ``hidden_channels`` in ``PygModel``).
    :param output_dim: output node feature dim.
    :param num_relation: number of discrete edge types (relations).
    :param edge_input_dim: dim of the per-edge feature passed at call time.
    :param train_eps: whether ``eps_r`` is learned (True) or fixed at 0.
    """

    def __init__(self, input_dim, output_dim, num_relation, edge_input_dim, train_eps=True):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_relation = num_relation
        self.edge_input_dim = edge_input_dim

        self.mlps = torch.nn.ModuleList([
            torch.nn.Sequential(
                torch.nn.Linear(input_dim, output_dim),
                torch.nn.ReLU(),
                torch.nn.Linear(output_dim, output_dim),
            )
            for _ in range(num_relation)
        ])
        self.edge_lins = torch.nn.ModuleList([
            torch.nn.Linear(edge_input_dim, input_dim) for _ in range(num_relation)
        ])
        if train_eps:
            self.eps = torch.nn.Parameter(torch.zeros(num_relation))
        else:
            self.register_buffer("eps", torch.zeros(num_relation))

    def forward(self, x, edge_index, edge_type, edge_attr):
        node_in, node_out = edge_index[0], edge_index[1]
        N, R = x.size(0), self.num_relation

        # ---- relation-specific edge-conditioned message: ReLU(x_j + W_e[r] e_ij)
        message = x.new_zeros(edge_type.size(0), self.input_dim)
        for r in range(R):
            rel_mask = edge_type == r
            if rel_mask.any():
                message[rel_mask] = F.relu(
                    x[node_in[rel_mask]] + self.edge_lins[r](edge_attr[rel_mask])
                )

        # ---- per-relation SUM aggregation -----------------------------------
        index = node_out * R + edge_type.long()
        dim_size = N * R
        agg = torch.zeros(dim_size, self.input_dim, dtype=x.dtype, device=x.device)
        agg.index_add_(0, index, message)
        agg = agg.view(N, R, self.input_dim)

        # ---- relation-specific GIN update, summed across relations ----------
        out = x.new_zeros(N, self.output_dim)
        for r in range(R):
            out = out + self.mlps[r]((1 + self.eps[r]) * x + agg[:, r, :])
        return out


class PygModel(torch.nn.Module):
    @classmethod
    def from_task(
        cls,
        task,
        num_node_features=None,
        num_classes=None,
        graph_level=None,
        multi_label=None,
        **model_args
    ):
        """ Try to create a model based on task metadata.
        Will fail if number of node features is not the default.
        """

        if num_node_features is None:
            num_node_features = task.metadata["num_node_features"]
        if num_classes is None:
            num_classes = task.metadata["num_classes"]
        if graph_level is None:
            graph_level = task.metadata["graph_level"]
        if multi_label is None:
            multi_label = task.metadata["multi_label"]
        return cls(
            num_node_features=num_node_features,
            num_classes=num_classes,
            graph_level=graph_level,
            multi_label=multi_label,
            **model_args
        )

    def __init__(
        self,
        num_node_features,
        num_classes,
        num_unique_edge_attrs=20,
        graph_level=False,
        num_layers=2,
        hidden_channels=128,
        dropout_rate=0.5,
        multi_label=False,
        final_activation="softmax",
        layer_type="rgcn",
        num_edge_features=64,
        node_proj_dim=None,
        edge_proj_dim=None,
        edge_fusion="additive",
        update_edge_feats=False,
        use_graph_norm=False,
        edge_projection=None,
        edge_proj_nonlinear=False,
        onehot_edge_attr=False,
        nnconv_mean=False,
        base_pairs_tokens_dim=None,
        backbone_tokens_dim=None,
        residue_tokens_dim=None,
        base_pair_relation_type_indices=None,
        B35_relation_type_index=None,
        B53_relation_type_index=None,
        edge_readout=False,
        edge_readout_dim=32,
        edge_message_passing=False,
        graph_norm_edge_mp=False,
        reduce_edge_mp_relations=False,
        identity_init_edge_mp=False,
        node_aware_edge_mp=False,
        device=None
    ):
        super().__init__()
        self.num_node_features = num_node_features
        self.num_classes = num_classes
        self.num_unique_edge_attrs = num_unique_edge_attrs
        self.graph_level = graph_level
        self.num_layers = num_layers
        self.hidden_channels = hidden_channels
        self.dropout_rate = dropout_rate
        self.multi_label = multi_label
        self.layer_type = layer_type
        self.num_edge_features = num_edge_features
        self.edge_fusion = edge_fusion
        self.update_edge_feats = update_edge_feats
        # edge_projection: instead of edge_rgcn's 3 relation-specific weight
        # matrices (num_unique_edge_attrs), use a single relation and let 3
        # distinct edge_proj_by_relation projections (base pair / B35 / B53)
        # learn to project their respective features into a common dimension.
        # Independent of node_proj_dim: nodes and edges can be projected (or
        # not) on their own, one is not the other's on/off switch.
        self.edge_projection = edge_projection
        if (edge_projection is not None) != (edge_proj_dim is not None):
            raise ValueError(
                "edge_projection and edge_proj_dim must be set together: pass "
                "a concrete edge_proj_dim when edge_projection is not None "
                "('per_type' or 'shared'), and leave both unset (None) for no "
                "edge projection at all."
            )

        # onehot_edge_attr: for a no-tokens "GCN baseline" run, feed the conv a
        # one-hot encoding of the discrete LW / backbone relation id instead of
        # a learned continuous embedding — same architecture family as the
        # token models, naive edge features. Meaningful with either edge_gcn
        # (NNConv over the one-hot vector) or edge_rgcn (RelationalGraphConv,
        # with num_relation collapsed to 1 below, fused via edge_fusion) —
        # which one is used is decided by the caller via edge_fusion/layer_type
        # (see RNAcoder.evaluation.gnn_eval._run_gnn_evaluation).
        self.onehot_edge_attr = onehot_edge_attr
        if onehot_edge_attr and layer_type not in (
            "edge_gcn", "edge_GCN", "edge_rgcn", "edge_RGCN",
            "custom_rgin", "custom_RGIN", "custom_rgat", "custom_RGAT",
        ):
            raise ValueError(
                "onehot_edge_attr=True is only meaningful with layer_type='edge_gcn', "
                "'edge_rgcn', 'custom_rgin' or 'custom_rgat'"
            )
        # nnconv_mean: NNConv (edge_gcn) defaults to aggr="add" (sum), so a
        # node's incoming message scales with its degree; RelationalGraphConv
        # (edge_rgcn) instead divides by the per-relation neighbor count (see
        # its forward()). Setting nnconv_mean=True switches edge_gcn's NNConv
        # to aggr="mean" so the two layer types aggregate comparably.
        self.nnconv_mean = nnconv_mean

        self.use_graph_norm = use_graph_norm

        # Relation ids for the edge-token "missing" substitution below.
        self.B35_relation_type_index = B35_relation_type_index
        self.B53_relation_type_index = B53_relation_type_index

        # ---- Learnable "missing token" embeddings ----------------------------
        # Best practice for imputing a genuinely absent input feature in the
        # transformer/GNN literature is a small learned embedding distinct from
        # any real value -- e.g. BERT's [MASK] token embedding (Devlin et al.
        # 2019), or the learnable per-node embedding OGB (Hu et al., NeurIPS
        # 2020) substitutes for feature-less nodes -- rather than zero: a zero
        # vector sits inside the real embedding distribution and is otherwise
        # indistinguishable from a genuine near-zero encoding, which can bias
        # mean-aggregating GNN layers when only some edges/nodes of a relation
        # are missing. RNAcoderGraphRepresentation still emits zeros at missing
        # positions (to keep every sample's tensor width uniform for batching)
        # but also emits a boolean mask (``x_token_missing`` / ``edge_token_missing``,
        # see its "Missing tokens" docstring section); those positions are
        # swapped for the parameters below in ``forward`` before the tokens
        # reach node_proj / edge_proj, initialized with the same small-std
        # truncated-normal BERT itself uses for its token embeddings.
        self.missing_residue_token = None
        if residue_tokens_dim is not None:
            self.missing_residue_token = torch.nn.Parameter(torch.empty(residue_tokens_dim))
            torch.nn.init.normal_(self.missing_residue_token, std=0.02)

        self.edge_token_transport_dim = None
        self.missing_base_pair_token = None
        self.missing_backbone_token = None
        if base_pairs_tokens_dim is not None and backbone_tokens_dim is not None:
            self.edge_token_transport_dim = max(base_pairs_tokens_dim, backbone_tokens_dim)
            self.missing_base_pair_token = torch.nn.Parameter(torch.empty(base_pairs_tokens_dim))
            self.missing_backbone_token = torch.nn.Parameter(torch.empty(backbone_tokens_dim))
            torch.nn.init.normal_(self.missing_base_pair_token, std=0.02)
            torch.nn.init.normal_(self.missing_backbone_token, std=0.02)

        # Projection heads: map variable RNAcoder latent dims to fixed dims
        # LayerNorm (not ReLU) as the terminal op keeps the projected embedding
        # signed and scale-normalized: a terminal ReLU would clip every negative
        # coordinate to zero before the GNN sees it, destroying the signed,
        # linearly-decodable directions that carry the LW/geometry structure.
        if node_proj_dim is not None:
            self.node_proj = torch.nn.Sequential(
                torch.nn.Linear(num_node_features, node_proj_dim),
                torch.nn.LayerNorm(node_proj_dim),
            )
            effective_node_dim = node_proj_dim
        else:
            self.node_proj = torch.nn.Identity()
            effective_node_dim = num_node_features

        heterogeneous_edge_tokens = (
            base_pairs_tokens_dim is not None
            and backbone_tokens_dim is not None
            and base_pairs_tokens_dim != backbone_tokens_dim
        )
        if heterogeneous_edge_tokens and not edge_projection:
            raise ValueError(
                "Since base pair and backbone tokens do not have the same dimension, you need to apply a projection. "
                "Please set edge_projection to 'per_type' or 'shared'."
            )
        if heterogeneous_edge_tokens and num_edge_features != max(base_pairs_tokens_dim, backbone_tokens_dim):
            # num_edge_features is inflated beyond the token block by extra
            # geometric edge features (relative_orientation / spherical_harmonics_degree /
            # distance_edge_features), appended *after* the token in edge_feats.
            # Slicing each relation down to its native token width would silently
            # drop those trailing columns, so this combination isn't supported.
            raise ValueError(
                "Heterogeneous base_pairs_tokens_dim/backbone_tokens_dim is not "
                "supported together with extra geometric edge features "
                "(relative_orientation, spherical_harmonics_degree, "
                "distance_edge_features): they are appended after the RNAcoder "
                "token and would be sliced away per-relation."
            )

        if self.edge_projection=="per_type":
            effective_edge_dim = edge_proj_dim
            # One distinct learned projection per edge kind (base pair / B35 /
            # B53), all mapping into the same effective_edge_dim: the discrete
            # edge type only selects which projection maps the raw RNAcoder
            # token
            self.edge_proj = None

            # Each relation's own native token width (before the representation's
            # zero-padding to the common transport width). Only used when the
            # two dims actually differ (heterogeneous_edge_tokens); otherwise
            # every relation keeps num_edge_features as before. onehot_edge_attr
            # feeds a one-hot relation id instead of an RNAcoder token, so its
            # native width is num_unique_edge_attrs regardless of token dims.
            if onehot_edge_attr:
                _native_bp = _native_bb = self.num_unique_edge_attrs
            else:
                _native_bp = base_pairs_tokens_dim if heterogeneous_edge_tokens else num_edge_features
                _native_bb = backbone_tokens_dim if heterogeneous_edge_tokens else num_edge_features
            self._native_dim_by_relation = {
                **{bp_idx: _native_bp for bp_idx in base_pair_relation_type_indices},
                B35_relation_type_index: _native_bb,
                B53_relation_type_index: _native_bb,
            }

            def _make_edge_proj_by_type(native_dim):
                # edge_proj_nonlinear: same terminal LayerNorm (not ReLU, see
                # node_proj above for why), but with a ReLU hidden layer first,
                # so each relation's projection can learn a non-linear reshaping
                # of its RNAcoder token instead of only an affine map.
                if edge_proj_nonlinear:
                    return torch.nn.Sequential(
                        torch.nn.Linear(native_dim, effective_edge_dim),
                        torch.nn.ReLU(),
                        torch.nn.Linear(effective_edge_dim, effective_edge_dim),
                        torch.nn.LayerNorm(effective_edge_dim),
                    )
                return torch.nn.Sequential(
                    torch.nn.Linear(native_dim, effective_edge_dim),
                    torch.nn.LayerNorm(effective_edge_dim),
                )

            self.edge_proj_by_relation = torch.nn.ModuleDict({
                **{str(bp_idx): _make_edge_proj_by_type(self._native_dim_by_relation[bp_idx]) for bp_idx in base_pair_relation_type_indices},
                str(B35_relation_type_index):  _make_edge_proj_by_type(self._native_dim_by_relation[B35_relation_type_index]),
                str(B53_relation_type_index): _make_edge_proj_by_type(self._native_dim_by_relation[B53_relation_type_index]),
            })

        elif self.edge_projection=="shared":
            # Same onehot_edge_attr override as "per_type" above: a one-hot
            # relation id is num_unique_edge_attrs-wide, not num_edge_features.
            _shared_in_dim = self.num_unique_edge_attrs if onehot_edge_attr else num_edge_features
            self.edge_proj = torch.nn.Sequential(
                torch.nn.Linear(_shared_in_dim, edge_proj_dim),
                torch.nn.LayerNorm(edge_proj_dim),
            )
            effective_edge_dim = edge_proj_dim

        else:
            self.edge_proj = torch.nn.Identity()
            effective_edge_dim = num_edge_features

        self.effective_edge_dim = effective_edge_dim

        # ---- Late edge -> node readout fusion (optional) --------------------
        # Give the RNAcoder edge tokens a direct, un-averaged path to the
        # prediction: after message passing, pool each node's incident edge
        # features (both endpoints, attention-gated) and fuse them into that
        # node's final hidden state before the classifier. Attacks the "no
        # readout route" bottleneck — pairwise base-pair/backbone geometry no
        # longer has to survive mean-aggregation + several GraphNorm layers to
        # reach the output. Operates on the (possibly layer-refined) edge_feats,
        # which are effective_edge_dim wide; intended for RNAcoder-token runs.
        self.edge_readout = edge_readout
        if edge_readout:
            self.edge_readout_dim = edge_readout_dim
            self.edge_readout_val = torch.nn.Linear(effective_edge_dim, edge_readout_dim)
            self.edge_readout_gate = torch.nn.Linear(effective_edge_dim, 1)
            self.edge_readout_fuse = torch.nn.Sequential(
                torch.nn.Linear(hidden_channels + edge_readout_dim, hidden_channels),
                torch.nn.ReLU(),
            )

        self.convs = torch.nn.ModuleList()
        self.bns = torch.nn.ModuleList()
        self.dropouts = torch.nn.ModuleList()

        # ---- GearNet-style edge message passing (optional) ------------------
        # One relational conv per layer, run on the line graph of the RNA graph
        # (see _build_edge_line_graph): edge representations exchange messages
        # with the edges they are chained to, typed by the pair of base-pair /
        # backbone relations. Refines edge_feats BEFORE each node conv, so the
        # geometry tokens carry multi-edge (e.g. pseudoknot) context by the time
        # the node layer consumes them. Runs at effective_edge_dim so it composes
        # with the existing edge_rgcn additive fusion and edge readout unchanged.
        # The conv's raw output is a pre-activation relational-conv output (sum
        # of relation-specific linear layers + self-loop, no nonlinearity), so it
        # is post-processed BatchNorm -> ReLU -> Linear before the residual add,
        # matching GearNet's own conv block rather than a bare activation.
        self.edge_message_passing = edge_message_passing
        # graph_norm_edge_mp: normalize edge_mp_bns per-graph (GraphNorm, using
        # edge_batch = batch[edge_index[0]] as the group index) instead of over
        # the whole flattened batch of edges (BatchNorm1d) -- mirrors the
        # use_graph_norm switch for the node convs' self.bns, but was
        # previously hardcoded to BatchNorm1d regardless of that flag.
        self.graph_norm_edge_mp = graph_norm_edge_mp
        # identity_init_edge_mp: zero-init edge_mp_out_proj's weight/bias, the
        # last op before the residual add (edge_feats + ef_msg). Mirrors the
        # FiLM zero-init convention above (gamma_mlp/beta_mlp): at init,
        # ef_msg == 0 regardless of edge_mp_convs' own init, so the block
        # starts as an identity pass-through (edge_feats unchanged, modulo the
        # trailing LayerNorm) and the edge-mp refinement is learned as a
        # residual on top instead of injecting an untrained transform from step 0.
        self.identity_init_edge_mp = identity_init_edge_mp
        # node_aware_edge_mp: feed each line-graph edge (a -> b, joined through
        # a shared original RNA node) the INITIAL feature of that shared node
        # (x right after input_non_linear_layer, before any node conv) as its
        # own edge_attr, via RelationalGraphConv's existing edge_fusion path.
        # Off by default: edge_mp_convs then gets edge_input_dim=None and
        # behaves exactly as before (no edge_attr passed at call time).
        self.node_aware_edge_mp = node_aware_edge_mp
        if self.update_edge_feats and self.edge_message_passing:
            raise ValueError(
                "update_edge_feats and edge_message_passing both refine edge "
                "embeddings across layers and are mutually exclusive; set only one."
            )
        # reduce_edge_mp_relations: collapse the line graph's num_unique_edge_attrs**2
        # raw (rel_a, rel_b) relations down to the smaller set built by
        # _build_edge_mp_relation_reduction_map (merges (B53,B53)/(B35,B35), drops
        # the (B53,B35)/(B35,B53) combinations that can never occur). Off by default
        # so the raw R*R relation count stays the baseline behaviour.
        self.reduce_edge_mp_relations = reduce_edge_mp_relations
        # Registered once (as None) so a later plain assignment (in the if-branch
        # below) updates the buffer in place instead of colliding with it.
        self.register_buffer("edge_mp_relation_reduction_map", None)
        edge_mp_num_relations = self.num_unique_edge_attrs ** 2
        if self.edge_message_passing and reduce_edge_mp_relations:
            if B53_relation_type_index is None or B35_relation_type_index is None or base_pair_relation_type_indices is None:
                raise ValueError(
                    "reduce_edge_mp_relations=True requires B53_relation_type_index, "
                    "B35_relation_type_index and base_pair_relation_type_indices to be set."
                )
            relation_reduction_map, edge_mp_num_relations = _build_edge_mp_relation_reduction_map(
                self.num_unique_edge_attrs, B53_relation_type_index, B35_relation_type_index,
                base_pair_relation_type_indices,
            )
            self.edge_mp_relation_reduction_map = relation_reduction_map
        self.edge_mp_num_relations = edge_mp_num_relations
        self.edge_mp_convs = torch.nn.ModuleList()
        self.edge_mp_bns = torch.nn.ModuleList()
        self.edge_mp_out_proj = torch.nn.ModuleList()
        self.edge_mp_norms = torch.nn.ModuleList()

        if final_activation == "sigmoid":
            self.final_activation = torch.nn.Sigmoid()
        elif final_activation == "softmax":
            self.final_activation = torch.nn.Softmax(dim=1)
        else:
            self.final_activation = torch.nn.Identity()

        # Input layer

        self.input_non_linear_layer = torch.nn.Sequential(
            torch.nn.Linear(effective_node_dim, self.hidden_channels),
            torch.nn.ReLU(),
            torch.nn.Dropout(self.dropout_rate),
        )

        for i in range(self.num_layers):                
            if self.layer_type in ["gcn", "GCN"]:
                self.convs.append(GCNConv(self.hidden_channels, self.hidden_channels))

            elif self.layer_type in ["gat", "GAT", "edge_gat", "edge_GAT"]:
                self.convs.append(GATConv(self.hidden_channels, self.hidden_channels))

            elif self.layer_type in ["edge_gcn","edge_GCN"] and self.edge_fusion=="nnconv":
                # Raw one-hot width only when nothing projects it; once a
                # projection is applied, onehot edge_feats lands at
                # effective_edge_dim just like real RNAcoder tokens.
                edge_gcn_input_dim = self.num_unique_edge_attrs if (self.onehot_edge_attr and self.edge_projection is None) else effective_edge_dim
                self.nn = torch.nn.Sequential(torch.nn.Linear(edge_gcn_input_dim, 32), torch.nn.ReLU(), torch.nn.Linear(32, self.hidden_channels**2))
                self.convs.append(NNConv(
                    self.hidden_channels, self.hidden_channels, self.nn,
                    aggr="mean" if self.nnconv_mean else "add",
                ))

            # in case we use an edge gcn with a different edge fusion method than NNConv, we use our custom RelationalGraphConv layer
            # (but using it as if it were non relational)
            elif self.layer_type in [
                "edge_rgcn", "edge_RGCN", "edge_gcn", "edge_GCN",
                "custom_rgin", "custom_RGIN", "custom_rgat", "custom_RGAT",
            ]:
                # In case the specified layer type was edge-GCN, use RelationalGraphConv in non relational mode (collapse all edges to a single relation)
                if self.layer_type in ["edge_gcn", "edge_GCN"]:
                    num_relation = 1
                # In case the specified layer type was edge-RGCN / custom_rgin / custom_rgat, use RelationalGraphConv in relational mode
                else:
                    num_relation = self.num_unique_edge_attrs
                # custom_rgin / custom_rgat only change the aggregation step of
                # RelationalGraphConv (see its aggregation param), keeping the
                # self-loop, edge_fusion and per-relation combine identical to
                # edge_rgcn, so the aggregation scheme is the only thing that varies.
                if self.layer_type in ["custom_rgin", "custom_RGIN"]:
                    aggregation = "gin"
                elif self.layer_type in ["custom_rgat", "custom_RGAT"]:
                    aggregation = "attention"
                else:
                    aggregation = "mean"
                # Mirrors edge_gcn_input_dim above: onehot_edge_attr's edge_feats
                # is raw one-hot (num_unique_edge_attrs-wide) only when no
                # projection remaps it; once projected, it lands at
                # effective_edge_dim like real RNAcoder tokens.
                rgcn_edge_input_dim = self.num_unique_edge_attrs if (self.onehot_edge_attr and self.edge_projection is None) else effective_edge_dim
                self.convs.append(RelationalGraphConv(
                    self.hidden_channels, self.hidden_channels, num_relation,
                    edge_input_dim=rgcn_edge_input_dim,
                    edge_fusion=edge_fusion,
                    update_edge_feats=update_edge_feats,
                    aggregation=aggregation,
                ))
                
            elif self.layer_type in ["edge_attn", "edge_ATTN"]:
                # Edge-conditioned attention (option A). LW-blind relational:
                # num_relation == num_unique_edge_attrs (3 for 2.75D). Same
                # onehot/projection width resolution as edge_rgcn above.
                edge_attn_input_dim = self.num_unique_edge_attrs if (self.onehot_edge_attr and self.edge_projection is None) else effective_edge_dim
                self.convs.append(EdgeAttentionConv(
                    self.hidden_channels, self.hidden_channels,
                    self.num_unique_edge_attrs,
                    edge_input_dim=edge_attn_input_dim,
                ))

            elif self.layer_type in ["rgin", "RGIN"]:
                # Relational GIN (custom RGINConv): SUM aggregation over
                # neighbours is injective on neighbourhood multisets, so GIN
                # matches the 1-Weisfeiler-Lehman test -- strictly more
                # structure-aware than the mean-aggregating GCN/RGCN. Unlike
                # plain GINConv, one distinct 2-layer aggregation MLP and one
                # distinct learnable eps is learned PER relation type (base
                # pair / B35 / B53), mirroring RelationalGraphConv's
                # per-relation weight matrices instead of a single shared
                # aggregation MLP. Node-only (ignores continuous edge tokens,
                # only their discrete relation id): the "without edge
                # features" arm.
                self.convs.append(RGINConv(
                    self.hidden_channels, self.hidden_channels, self.num_unique_edge_attrs,
                    train_eps=True,
                ))

            elif self.layer_type in ["edge_rgin", "edge_RGIN"]:
                # Relational GINE (custom EdgeRGINConv): edge-aware GIN
                # (message = ReLU(x_j + W_e[r] e_ij)), SUM-aggregated, keeping
                # GIN's injective aggregation while letting the RNAcoder bp/bb
                # edge tokens in. Both the aggregation MLP and the edge weight
                # matrix W_e are distinct PER relation type (unlike vanilla
                # GINEConv's single shared MLP + single shared edge encoder).
                # The "with edge features" arm. Same onehot/projection width
                # resolution as the other edge layers above.
                edge_rgin_input_dim = self.num_unique_edge_attrs if (self.onehot_edge_attr and self.edge_projection is None) else effective_edge_dim
                self.convs.append(EdgeRGINConv(
                    self.hidden_channels, self.hidden_channels, self.num_unique_edge_attrs,
                    edge_input_dim=edge_rgin_input_dim, train_eps=True,
                ))

            elif self.layer_type in ["transformer"]:
                self.convs.append(TransformerConv(self.hidden_channels, self.hidden_channels))

            elif self.layer_type in ["rgat", "RGAT", "edge_rgat", "edge_RGAT"]:
                self.convs.append(RGATConv(self.hidden_channels, self.hidden_channels, self.num_unique_edge_attrs, edge_dim=effective_edge_dim))

            else:
                self.convs.append(RGCNConv(self.hidden_channels, self.hidden_channels, self.num_unique_edge_attrs))

            if self.use_graph_norm:
                self.bns.append(GraphNorm(self.hidden_channels))

            else:
                self.bns.append(BatchNorm1d(self.hidden_channels))

            self.dropouts.append(Dropout(self.dropout_rate))

            if self.edge_message_passing:
                # Line graph has R*R relations (ordered pair of original edge types),
                # or self.edge_mp_num_relations if reduce_edge_mp_relations collapsed them.
                self.edge_mp_convs.append(RelationalGraphConv(
                    self.effective_edge_dim, self.effective_edge_dim,
                    self.edge_mp_num_relations,
                    edge_input_dim=self.hidden_channels if self.node_aware_edge_mp else None,
                ))
                if self.graph_norm_edge_mp:
                    self.edge_mp_bns.append(GraphNorm(self.effective_edge_dim))
                else:
                    self.edge_mp_bns.append(torch.nn.BatchNorm1d(self.effective_edge_dim))
                out_proj = torch.nn.Linear(self.effective_edge_dim, self.effective_edge_dim)
                if self.identity_init_edge_mp:
                    torch.nn.init.zeros_(out_proj.weight)
                    torch.nn.init.zeros_(out_proj.bias)
                self.edge_mp_out_proj.append(out_proj)
                self.edge_mp_norms.append(torch.nn.LayerNorm(self.effective_edge_dim))

        # Initialize training components
        # Output layer
        if self.multi_label:
            self.final_linear = torch.nn.Linear(self.hidden_channels, self.num_classes)
            self.criterion = torch.nn.BCEWithLogitsLoss()
            self.final_activation = torch.nn.Identity()  # Use Identity for multi-label
        elif num_classes == 2:
            self.final_linear = torch.nn.Linear(self.hidden_channels, 1)
            # Weight will be set in train_model based on actual class distribution
            self.criterion = torch.nn.BCEWithLogitsLoss()
            self.final_activation = torch.nn.Identity()  # Use Identity for binary
        else:
            self.final_linear = torch.nn.Linear(self.hidden_channels, self.num_classes)
            self.criterion = torch.nn.CrossEntropyLoss()
            if final_activation == "sigmoid":
                self.final_activation = torch.nn.Sigmoid()
            elif final_activation == "softmax":
                self.final_activation = torch.nn.Softmax(dim=1)
            else:
                self.final_activation = torch.nn.Identity()

        self.optimizer = None
        if device is None:
            if torch.cuda.is_available():
                self.device = "cuda"
            elif torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = device

        self.configure_training()

    def forward(self, data, return_mask=False):
        x, edge_index, edge_attrs, batch = data.x, data.edge_index, data.edge_attr, data.batch
        edge_batch = batch[edge_index[0]]

        # Swap in the learnable "missing residue token" wherever
        # RNAcoderGraphRepresentation flagged the row as a zero fallback for
        # an absent residue embedding (see missing_residue_token above).
        x_token_missing = getattr(data, "x_token_missing", None)
        if self.missing_residue_token is not None and x_token_missing is not None and x_token_missing.any():
            d = self.missing_residue_token.numel()
            # Pad to x's full width, then apply via torch.where instead of the boolean
            # row-mask assignment `x[x_token_missing] = residue_token` -- that form hits
            # a CUDA indexing bug ("number of flattened indices did not match number of
            # elements in the value tensor", aten/src/ATen/native/cuda/Indexing.cu) on
            # some PyTorch/CUDA/GPU combos (confirmed on P100), including the d ==
            # x.size(1) case where the pad above is a no-op. torch.where is an
            # elementwise select rather than advanced indexing, so it doesn't go
            # through that kernel; it also returns a fresh tensor, so the explicit
            # x.clone() this replaced is no longer needed.
            residue_token = F.pad(self.missing_residue_token, (0, x.size(1) - d))
            x = torch.where(x_token_missing.unsqueeze(-1), residue_token.unsqueeze(0), x)

        x = self.node_proj(x)

        edge_feats = None
        graph_has_nan = None
        if self.onehot_edge_attr:
            # No RNAcoder tokens at all (GCN baseline): every edge always has a
            # well-defined relation id, so there is nothing to NaN-mask here.
            edge_feats = F.one_hot(edge_attrs.long(), num_classes=self.num_unique_edge_attrs).float()
        elif hasattr(data,"edge_feats"):
            # Per-edge: does this edge have a NaN?
            nan_mask_edges = torch.isnan(data.edge_feats).any(dim=1).float()  # [num_edges]

            # Per-graph: does any edge in this graph have a NaN? (max reduce: 1.0 if any NaN)
            num_graphs = batch.max().item() + 1
            graph_has_nan = torch.zeros(num_graphs, device=batch.device).scatter_reduce(
                0, edge_batch, nan_mask_edges, reduce="amax"
            ).bool()

            # Propagate back to edges
            clean_edge_mask = ~graph_has_nan[edge_batch]  # [num_edges]

            # Zero out edges belonging to graphs with NaNs
            edge_feats = data.edge_feats.clone()
            edge_feats[~clean_edge_mask] = 0.0

            # Swap in the learnable "missing base-pair/backbone token" wherever
            # RNAcoderGraphRepresentation flagged the edge as a zero fallback for
            # a genuinely missing embedding (lookup failure) -- NOT for a
            # deliberately disabled
            # token type, which stays plain zeros (see missing_base_pair_token /
            # missing_backbone_token above and edge_token_missing in
            # RNAcoderGraphRepresentation.to_pyg).
            edge_token_missing = getattr(data, "edge_token_missing", None)
            if (
                edge_token_missing is not None
                and edge_token_missing.any()
                and self.edge_token_transport_dim is not None
                and self.B35_relation_type_index is not None
                and self.B53_relation_type_index is not None
            ):
                is_backbone = (
                    (edge_attrs == self.B35_relation_type_index)
                    | (edge_attrs == self.B53_relation_type_index)
                )
                is_bp_missing = edge_token_missing & ~is_backbone
                is_bb_missing = edge_token_missing & is_backbone
                fill = edge_feats.new_zeros(edge_feats.size(0), self.edge_token_transport_dim)
                # Pad each token to the full transport width, then apply via
                # torch.where rather than the boolean row-mask assignment
                # `fill[mask] = token` -- that form hits a CUDA indexing bug
                # ("number of flattened indices did not match number of elements in
                # the value tensor", aten/src/ATen/native/cuda/Indexing.cu) on some
                # PyTorch/CUDA/GPU combos (confirmed on P100), including cases where
                # the pad above is a no-op. torch.where is an elementwise select
                # rather than advanced indexing, so it doesn't go through that
                # kernel -- see the matching fix for missing_residue_token above.
                if is_bp_missing.any():
                    bp_token = F.pad(
                        self.missing_base_pair_token,
                        (0, self.edge_token_transport_dim - self.missing_base_pair_token.numel()),
                    )
                    fill = torch.where(is_bp_missing.unsqueeze(-1), bp_token.unsqueeze(0), fill)
                if is_bb_missing.any():
                    bb_token = F.pad(
                        self.missing_backbone_token,
                        (0, self.edge_token_transport_dim - self.missing_backbone_token.numel()),
                    )
                    fill = torch.where(is_bb_missing.unsqueeze(-1), bb_token.unsqueeze(0), fill)
                edge_feats[:, :self.edge_token_transport_dim] = torch.where(
                    edge_token_missing.unsqueeze(-1),
                    fill,
                    edge_feats[:, :self.edge_token_transport_dim],
                )

        if self.edge_projection=="per_type":
            # Route each edge through the projection matching its relation
            # (base pair / B35 / B53)
            projected = torch.zeros(
                edge_feats.size(0), self.effective_edge_dim,
                dtype=edge_feats.dtype, device=edge_feats.device,
            )
            for rel_id_str, proj in self.edge_proj_by_relation.items():
                rel_id = int(rel_id_str)
                rel_mask = edge_attrs == rel_id
                if rel_mask.any():
                    native_dim = self._native_dim_by_relation[rel_id]
                    projected[rel_mask] = proj(edge_feats[rel_mask][:, :native_dim])
            edge_feats = projected
        else:
            edge_feats = self.edge_proj(edge_feats)

        x = self.input_non_linear_layer(x)
        # Initial (pre-conv) node features: kept around so node_aware_edge_mp
        # can use the shared node's ORIGINAL feature at every layer, instead
        # of the node conv's evolving state.
        x_init = x

        # Line graph for edge message passing, built once from the (batched)
        # edge_index + relation ids (no coordinates needed).
        line_edge_index = line_edge_type = line_edge_shared_node = None
        if self.edge_message_passing and edge_feats is not None:
            line_edge_index, line_edge_type, line_edge_shared_node = _build_edge_line_graph(
                edge_index, edge_attrs, self.num_unique_edge_attrs,
                relation_reduction_map=self.edge_mp_relation_reduction_map,
            )

        for i in range(self.num_layers):

            # Refine edge features by exchanging messages along the line graph
            # BEFORE the node conv consumes them (residual + LayerNorm).
            if self.edge_message_passing and edge_feats is not None:
                line_edge_attr = x_init[line_edge_shared_node] if self.node_aware_edge_mp else None
                ef_msg, _ = self.edge_mp_convs[i](edge_feats, line_edge_index, line_edge_type, line_edge_attr)
                if self.graph_norm_edge_mp:
                    ef_msg = self.edge_mp_out_proj[i](F.relu(self.edge_mp_bns[i](ef_msg, edge_batch)))
                else:
                    ef_msg = self.edge_mp_out_proj[i](F.relu(self.edge_mp_bns[i](ef_msg)))
                edge_feats = self.edge_mp_norms[i](edge_feats + ef_msg)

            if self.layer_type in ["gcn", "GCN", "gat", "GAT"]:
                x = self.convs[i](x, edge_index)
            elif self.layer_type in ["rgin", "RGIN"]:
                # RGINConv needs the discrete relation id (edge_attrs) to route
                # each neighbor's message into its relation's aggregate and
                # MLP, exactly like the RGCNConv branch below.
                x = self.convs[i](x, edge_index, edge_attrs)
            elif self.layer_type in ["edge_rgin", "edge_RGIN"]:
                # EdgeRGINConv needs both the relation id (edge_attrs) and the
                # continuous edge token (edge_feats), exactly like edge_rgcn.
                x = self.convs[i](x, edge_index, edge_attrs, edge_feats)
            elif self.layer_type in ["edge_gcn", "edge_GCN"] and self.edge_fusion!="nnconv":
                # if we want a GCN layer but do not use nnconv for edge fusion, then use RelationalGraphConv but with uniform edge types
                # so that it behaves as a non-relational GCN
                x, edge_feats = self.convs[i](x, edge_index, torch.zeros_like(edge_attrs), edge_feats)
            elif self.layer_type in ["edge_rgat", "edge_RGAT"]:
                x = self.convs[i](x, edge_index, edge_attrs, edge_feats)
            elif self.layer_type in ["edge_rgcn", "edge_RGCN", "custom_rgin", "custom_RGIN", "custom_rgat", "custom_RGAT"]:
                # RelationalGraphConv (unlike RGATConv above) returns (out, new_edge_attr).
                x, edge_feats = self.convs[i](x, edge_index, edge_attrs, edge_feats)
            elif self.layer_type in ["edge_attn", "edge_ATTN"]:
                # EdgeAttentionConv also returns (out, edge_attr) (edge unchanged).
                x, edge_feats = self.convs[i](x, edge_index, edge_attrs, edge_feats)
            elif self.layer_type in ["edge_gat", "edge_GAT", "edge_gcn", "edge_GCN"]:
                x = self.convs[i](x, edge_index, edge_feats)
            else:
                x = self.convs[i](x, edge_index, edge_attrs)
            x = self.bns[i](x, batch) if self.use_graph_norm else self.bns[i](x)
            x = F.relu(x)
            x = self.dropouts[i](x)

        # Late edge -> node readout fusion: pool each node's incident edge
        # features (aggregated over BOTH endpoints so every node with any
        # incident edge is covered), attention-gated per node, and fuse into
        # its final state. Applied at node level (before any graph-level pool),
        # so it works for both node- and graph-level tasks.
        if self.edge_readout and edge_feats is not None:
            node_in, node_out = edge_index[0], edge_index[1]
            endpoints = torch.cat([node_in, node_out], dim=0)              # (2E,)
            ef2 = torch.cat([edge_feats, edge_feats], dim=0)              # (2E, effective_edge_dim)
            gate = self.edge_readout_gate(ef2).squeeze(-1)               # (2E,)
            alpha = pyg_softmax(gate, endpoints, num_nodes=x.size(0))    # softmax over each node's incident edges
            val = self.edge_readout_val(ef2)                            # (2E, edge_readout_dim)
            pooled = torch.zeros(x.size(0), self.edge_readout_dim, dtype=x.dtype, device=x.device)
            pooled.index_add_(0, endpoints, alpha.unsqueeze(-1) * val)
            x = self.edge_readout_fuse(torch.cat([x, pooled], dim=-1))

        if self.graph_level:
            x = global_mean_pool(x, batch)
        # Raw logits: compute_loss() feeds this straight into BCEWithLogitsLoss
        # (binary/multi-label) or CrossEntropyLoss (multi-class), both of which
        # expect unnormalized logits and apply their own internal activation.
        # self.final_activation is applied separately in inference() to turn
        # these logits into proper probabilities for metrics (e.g. AUC).
        x = self.final_linear(x)
        if return_mask:
            # For graph-level: check if batch has edge_feats attribute
            # For node-level: create mask based on whether data has edge_feats
            if self.graph_level:
                # Assuming you add a flag to the batch data
                mask = torch.ones(x.size(0), dtype=torch.bool, device=x.device)
                if hasattr(data, 'has_edge_feats_mask'):
                    mask = data.has_edge_feats_mask
            elif graph_has_nan is not None:
                # For node-level, all nodes in a graph share the same edge features status
                #mask = ~torch.isnan(data.edge_feats).any(dim=1)
                mask =  ~graph_has_nan[batch]
            else:
                # onehot_edge_attr (or no edge_feats at all): nothing to mask.
                mask = torch.ones(x.size(0), dtype=torch.bool, device=x.device)
            return x, mask
        return x

    def configure_training(self, learning_rate=0.001, weight_decay=0.0):
        """Configure training settings."""
        self.to(self.device)
        self.criterion = self.criterion.to(self.device)  # Move criterion to device for all cases
        self.optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate, weight_decay=weight_decay)

    def compute_loss(self, out, target, weighted=False, metadata=None, mask=None):
        # Apply mask if provided
        if mask is not None:
            out = out[mask]
            target = target[mask]
            # If no valid samples remain, return zero loss
            if out.size(0) == 0:
                return torch.tensor(0.0, device=out.device, requires_grad=True)
            
        # If just two classes, flatten outputs since BCE behavior expects equal dimensions and CE (N,k):(N)
        # Otherwise CE expects long as outputs
        if not self.multi_label:
            if self.num_classes == 2:
                out = out.flatten()
            else:
                target = target.long()
        loss = self.criterion(out, target)
        if weighted:
            batch_class_distribution = {i: (target == i).sum().item() for i in range(metadata['num_classes'])}
            batch_weight = 0
            num_classes = metadata['num_classes']
            for i in range(num_classes):
                batch_weight += 1 / metadata["class_distribution"][str(i)] * batch_class_distribution[i] / len(target)
            batch_weight = batch_weight * metadata["dataset_size"] / num_classes
            loss = loss * batch_weight
        return loss

    def train_model(self, task, epochs=500):
        if self.optimizer is None:
            self.configure_training()

        # Set class weights for binary classification based on actual distribution
        if self.num_classes == 2:
            neg_count = float(task.metadata["class_distribution"]["0"])
            pos_count = float(task.metadata["class_distribution"]["1"])
            pos_weight = torch.tensor(np.sqrt(neg_count / pos_count)).to(self.device)
            self.criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        for epoch in range(epochs):
            # Training phase
            self.train()
            epoch_loss = 0
            num_batches = 0
            for batch in task.train_dataloader:
                graph = batch["graph"].to(self.device)
                self.optimizer.zero_grad()
                if "edge_feats" in graph:
                    out, mask = self(graph, return_mask=True)
                    loss = self.compute_loss(out, graph.y, mask=mask)
                else:
                    out = self(graph)
                    loss = self.compute_loss(out, graph.y)
                loss.backward()
                self.optimizer.step()
                epoch_loss += loss.item()
                num_batches += 1

            # Validation phase
            if epoch % 10 == 0:
                val_metrics = self.evaluate(task, split="val")
                print(
                    f"Epoch {epoch}: train_loss = {epoch_loss / num_batches:.4f}, val_loss = {val_metrics['loss']:.4f}",
                )

    def inference(self, loader) -> tuple:
        """Evaluate model performance on a dataset.

        Args:
            loader: Data loader to use

        Returns:
            3 list containing predictions, probs, targets if residue level,
        else 3 np arrays
        """
        self.eval()
        all_probs = []
        all_preds = []
        all_labels = []
        total_loss = 0
        num_valid_samples = 0
        with torch.no_grad():
            for batch in loader:
                graph = batch["graph"]
                graph = graph.to(self.device)
                labels = graph.y
                if "edge_feats" in graph:
                    out, mask = self(graph, return_mask=True)
                    loss = self.compute_loss(out, labels, mask=mask)
                else:
                    out = self(graph)
                    loss = self.compute_loss(out, labels)
                total_loss += loss.item()

                # For binary/multilabel, threshold the logits at 0 (equivalent to prob > 0.5 after sigmoid)
                preds = (out > 0).float() if (self.multi_label or self.num_classes == 2) else out.argmax(dim=1)
                # self.final_activation turns raw logits into proper probabilities for
                # metrics: Identity (binary/multi-label, unchanged from the raw logits
                # that already worked for roc_auc_score there) or Softmax (multi-class,
                # so the per-row scores sum to 1 as sklearn's multi_class="ovo" AUC requires).
                probs = self.final_activation(out)

                probs = tonumpy(probs)
                preds = tonumpy(preds)
                labels = tonumpy(labels)

                # split predictions per RNA if residue level
                if not self.graph_level:
                    cumulative_sizes = tuple(tonumpy(graph.ptr))
                    probs = [
                        probs[start:end]
                        for start, end in zip(cumulative_sizes[:-1], cumulative_sizes[1:], strict=False)
                    ]
                    preds = [
                        preds[start:end]
                        for start, end in zip(cumulative_sizes[:-1], cumulative_sizes[1:], strict=False)
                    ]
                    labels = [
                        labels[start:end]
                        for start, end in zip(cumulative_sizes[:-1], cumulative_sizes[1:], strict=False)
                    ]

                all_probs.extend(probs)
                all_preds.extend(preds)
                all_labels.extend(labels)

        if self.graph_level:
            all_probs = np.stack(all_probs)
            all_preds = np.stack(all_preds)
            all_labels = np.stack(all_labels)
        mean_loss = total_loss / len(loader)
        return mean_loss, all_preds, all_probs, all_labels

    def get_dataloader(self, task, split="test"):
        if split == "test":
            dataloader = task.test_dataloader
        elif split == "val":
            dataloader = task.val_dataloader
        else:
            dataloader = task.train_dataloader
        return dataloader

    def evaluate(self, task, split="test"):
        dataloader = self.get_dataloader(task=task, split=split)
        mean_loss, all_preds, all_probs, all_labels = self.inference(loader=dataloader)
        metrics = task.compute_metrics(all_preds, all_probs, all_labels)
        metrics["loss"] = mean_loss
        return metrics
