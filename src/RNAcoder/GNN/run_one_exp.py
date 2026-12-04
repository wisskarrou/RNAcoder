import os
import json

from pathlib import Path
from types import SimpleNamespace
import time
from datetime import datetime
import torch
import argparse

from rnaglib.learning import GVPModel
from rnaglib.transforms import SequenceRepresentation, RNAFMTransform
from rnaglib.encoders import ListEncoder
from rnaglib.config.graph_keys import GRAPH_KEYS, TOOL
from rnaglib.tasks import get_task

from RNAcoder.dataset import ResiduePairDataset
from RNAcoder.evaluation.embeddings import _encode_dataset_streaming
from RNAcoder.reconstruct import load_model
from RNAcoder.GNN.rnacoder_graph import DISTANCE_NUM_RBF, RNAcoderGraphRepresentation
from RNAcoder.GNN.consolidate_gnn_tokens import consolidate_one
from RNAcoder.GNN.task_models import PygModel
from RNAcoder.constants import NUM_UNIQUE_EDGE_ATTRS, SEEDS, RNACODER_EDGE_MAP, base_pair_labels
from RNAcoder.utils import set_seed, RNATrainer, RNAcoderGVPGraphRepresentation, RGVPModel

script_dir = Path(__file__).resolve().parent

def run_experiment(kwargs):
    for seed in SEEDS:
        run_experiment(seed=seed, **kwargs)


def _additional_hyperparameters(
    hparams_dict, representation, layer_type, edge_projection, edge_proj_nonlinear,
    onehot_edge_attr, nnconv_mean, graph_construction,
    model_selection, use_cosine_annealing, distance_edge_features,
):
    """Every model-defining hyperparameter that isn't already covered by
    RNATrainer.save_results()'s own base "hyperparameters" dict (learning_rate,
    dropout_rate, num_layers, ...) -- saved into every results JSON, and also
    used by RNAcoder.evaluation.gnn_eval._run_gnn_evaluation to verify a
    candidate cached baseline result's config still matches the current run
    before reusing it (instead of trusting the cache filename alone).
    Extracted as its own function so both call sites always agree on exactly
    what "all the hyperparameters" means, with no risk of one adding a new
    knob and forgetting to also add it here.
    """
    return {
        "representation": representation,
        "layer_type": layer_type,
        "edge_projection": edge_projection,
        "edge_proj_nonlinear": edge_proj_nonlinear,
        "onehot_edge_attr": onehot_edge_attr,
        "nnconv_mean": nnconv_mean,
        "graph_construction": graph_construction,
        "batch_size": hparams_dict["batch_size"],
        "hidden_channels": hparams_dict["hidden_channels"],
        "loss_weights": hparams_dict["loss_weights"],
        "weight_decay": hparams_dict.get("weight_decay", 0.0),
        # None means early stopping was disabled (--early_stopping_patience <= 0); previously
        # not recorded anywhere in the saved results, which made it impossible for a
        # results-table script to tell a real early-stopping-enabled run apart from a
        # disabled-early-stopping one without trusting the filename/folder.
        "early_stopping_patience": hparams_dict.get("early_stopping_patience"),
        "use_residue_tokens": hparams_dict["use_residue_tokens"],
        "use_base_pair_tokens": hparams_dict["use_base_pair_tokens"],
        "use_backbone_tokens": hparams_dict["use_backbone_tokens"],
        "residue_encoder": hparams_dict.get("residue_encoder"),
        "base_pairs_encoder": hparams_dict.get("base_pairs_encoder"),
        "backbone_encoder": hparams_dict.get("backbone_encoder"),
        "residue_tokens_dim": hparams_dict["residue_tokens_dim"],
        "base_pairs_tokens_dim": hparams_dict["base_pairs_tokens_dim"],
        "backbone_tokens_dim": hparams_dict["backbone_tokens_dim"],
        "node_proj_dim": hparams_dict["node_proj_dim"],
        "edge_proj_dim": hparams_dict["edge_proj_dim"],
        "edge_fusion": hparams_dict["edge_fusion"],
        "update_edge_feats": hparams_dict["update_edge_feats"],
        "edge_readout": hparams_dict["edge_readout"],
        "edge_readout_dim": hparams_dict["edge_readout_dim"],
        "edge_message_passing": hparams_dict["edge_message_passing"],
        "graph_norm_edge_mp": hparams_dict["graph_norm_edge_mp"],
        "reduce_edge_mp_relations": hparams_dict["reduce_edge_mp_relations"],
        "identity_init_edge_mp": hparams_dict["identity_init_edge_mp"],
        "node_aware_edge_mp": hparams_dict["node_aware_edge_mp"],
        "model_selection": model_selection,
        "use_cosine_annealing": use_cosine_annealing,
        "use_graph_norm": hparams_dict["use_graph_norm"],
        "num_layers": hparams_dict.get("num_layers"),
        "relative_orientation": hparams_dict.get("relative_orientation"),
        "spherical_harmonics_degree": hparams_dict.get("spherical_harmonics_degree"),
        "node_normal_sph_degree": hparams_dict.get("node_normal_sph_degree"),
        "distance_edge_features": distance_edge_features,
    }


def _require_equiformer_encoder(mode: str, encoder_name: str) -> None:
    """Raise if the RNAcoder checkpoint for *encoder_name* (checkpoints/<mode>/<encoder_name>/best.pt)
    is not an equiformerv3 encoder. --all_modifications only works with equiformerv3 checkpoints,
    since the nt_types="all" GNN-tasks embeddings it selects are graph-only (no atom37 matrix) for
    residues with no RNATOM37 entry -- see ResiduePairDataset's nt_types docstring.
    """
    checkpoint_path = script_dir.parents[2] / "checkpoints" / mode / encoder_name / "best.pt"
    if not checkpoint_path.exists():
        raise ValueError(
            f"--all_modifications: checkpoint not found for {mode} encoder '{encoder_name}' "
            f"at {checkpoint_path}"
        )
    ckpt_meta = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    encoder_type = ckpt_meta["model_config"]["encoder_type"]
    if encoder_type != "equiformerv3":
        raise ValueError(
            f"--all_modifications requires an equiformerv3 encoder, but the {mode} encoder "
            f"'{encoder_name}' is '{encoder_type}'."
        )


def _infer_gnn_tasks_threshold(model_config: dict) -> float:
    """Infer the GNN-tasks dataset threshold (Angstrom) a checkpoint's encoder expects, from
    its own architecture config -- equiformerv3 stores its neighbourhood cutoff as
    eq_max_radius (set at training time to match the dataset it was trained on, e.g. 5.0 for
    a "_5A_" run, 10.0 for a "_10A_" run). Other encoder types (transformer, painn, egnn) don't
    expose a configurable cutoff here, so fall back to the repo-wide default threshold (5A,
    e.g. data/base_pairs_dataset_nr_5A/).
    """
    return model_config.get("eq_max_radius", 5.0)


def _encode_gnn_tasks_if_missing(
    mode: str, encoder_name: str, tokens_path: Path, batch_size: int, num_workers: int, debug: bool,
    all_modifications: bool, pair_type: str | None = None,
) -> None:
    """If *tokens_path* (embeddings/GNN_tasks_<encoder_name>[_all_modifications]/) doesn't
    already exist, encode it from the matching GNN-tasks ResiduePairDataset
    (data/<pair_type>_dataset_<threshold>A_GNN_tasks[_all_modifications]/) with the
    *encoder_name* checkpoint, via RNAcoder.evaluation.embeddings._encode_dataset_streaming.

    *mode* names where the checkpoint lives (checkpoints/<mode>/<encoder_name>/best.pt) and is one
    of "residues", "base_pairs", "backbone". *pair_type* (defaults to *mode*) names the
    ResiduePairDataset pair_type and GNN-tasks dataset directory to encode from, and the token
    filename (<pair_type>.pt) -- pass "nucleotide_pairs" here (with mode="base_pairs", since a
    nucleotide-pair encoder is trained and checkpointed via --mode base_pairs, see
    src/RNAcoder/save_dataset_nucleotide_pairs.py) to encode the broader, FR3D-annotation-
    independent GNN-tasks dataset instead of the FR3D base-pairs one.
    """
    pair_type = pair_type if pair_type is not None else mode
    if tokens_path.exists():
        return
    checkpoint_path = script_dir.parents[2] / "checkpoints" / mode / encoder_name / "best.pt"
    if not checkpoint_path.exists():
        raise ValueError(f"[{pair_type} GNN tasks encoding] Checkpoint not found: {checkpoint_path}")
    ckpt_meta = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model_config = ckpt_meta["model_config"]
    encoder_type = model_config["encoder_type"]
    threshold = _infer_gnn_tasks_threshold(model_config)

    _all_mod_suffix = "_all_modifications" if all_modifications else ""
    dataset_path = (
        script_dir.parents[2] / "data" / f"{pair_type}_dataset_{int(threshold)}A_GNN_tasks{_all_mod_suffix}"
    )
    if not dataset_path.exists():
        raise ValueError(f"[{pair_type} GNN tasks encoding] Dataset path not found: {dataset_path}")

    dataset_kwargs = dict(
        pair_type=pair_type,
        residue_pair_dataset_path=str(dataset_path),
        build_graph=(encoder_type in ("painn", "egnn", "equiformerv3")),
        threshold=threshold,
    )
    if all_modifications:
        dataset_kwargs["nt_types"] = "all"
    gnn_tasks_dataset = ResiduePairDataset(**dataset_kwargs)
    print(f"[{pair_type} GNN tasks dataset] {len(gnn_tasks_dataset.all_residue_pairs)} pairs loaded from {dataset_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(checkpoint_path, device)
    print(f"Loaded {encoder_type} autoencoder from {checkpoint_path}")

    encode_args = SimpleNamespace(debug=debug, recompute=False, batch_size=batch_size, num_workers=num_workers)
    tokens_path.mkdir(parents=True, exist_ok=True)
    _encode_dataset_streaming(
        gnn_tasks_dataset, tokens_path, encode_args, model, device,
        desc=f"{pair_type} GNN tasks ({encoder_name})", mode=pair_type,
    )
    # Merge the per-PDB files just written into one consolidated.pt so
    # RNAcoderGraphRepresentation can load this encoder's tokens with a
    # single read instead of one torch.load() per PDB per epoch -- see
    # consolidate_gnn_tokens.py's docstring.
    consolidate_one(tokens_path)


def run_experiment_one_seed(
    task,
    split,
    seed = 0,
    shuffle = False,
    hparams_dict = None,
    rna_fm = False,
    representation = "2.75D",
    layer_type = "rgcn",
    output = "wandb",
    project_name = "RNAcoder_GNN",
    retrain = False,
    debug = False,
    graph_construction="base_pair",
    distance_edge_features=False,
    exp_name=None,
    residue_tokens_path=None,
    backbone_tokens_path=None,
    base_pairs_tokens_path=None,
    model_selection="best_val",
    log_test_metrics=True,
    use_cosine_annealing=False,
    edge_projection=None,
    edge_proj_nonlinear=False,
    onehot_edge_attr=False,
    nnconv_mean=False,
    precomputed_pyg=False,
    pyg_num_workers=0,
    cache_representations=False,
    nucleotide_pair_threshold=12.0,
    nucleotide_pair_min_distance=4.0,
    nucleotide_pair_criterion="atom_contact",
    nucleotide_pair_contact_distance=4.0,
    nucleotide_pair_coarse_radius=20.0,
    task_data_dir=None,
):
    start = time.time()

    additional_hyperparameters = _additional_hyperparameters(
        hparams_dict=hparams_dict, representation=representation, layer_type=layer_type,
        edge_projection=edge_projection, edge_proj_nonlinear=edge_proj_nonlinear,
        onehot_edge_attr=onehot_edge_attr, nnconv_mean=nnconv_mean,
        graph_construction=graph_construction,
        model_selection=model_selection, use_cosine_annealing=use_cosine_annealing,
        distance_edge_features=distance_edge_features,
    )
    additional_hyperparameters["task_data_dir"] = task_data_dir
    additional_hyperparameters["plateau_scheduler"] = hparams_dict.get("plateau_scheduler", False)
    additional_hyperparameters["gvp_head"] = hparams_dict.get("gvp_head", "linear")
    additional_hyperparameters["selection_monitor"] = hparams_dict.get("selection_monitor")
    additional_hyperparameters["early_stopping_monitor"] = hparams_dict.get("early_stopping_monitor")
    additional_hyperparameters["knn_edges"] = hparams_dict.get("knn_edges", 0)
    additional_hyperparameters["pocket_level_tokens"] = hparams_dict.get("pocket_level_tokens", False)

    if exp_name is not None:
        now = datetime.now()
        exp_name = f"""{exp_name}_{now.strftime("%Y%m%d_%H%M")}"""
    else:
        now = datetime.now()
        exp_name = f"""{task}_{now.strftime("%Y%m%d_%H%M")}"""

    if os.path.exists(f"../results/{exp_name}_seed{seed}_results.json") and not retrain:
        print("Already computed")

    else:

        # Instantiate representation
        if representation == "2D":
            edge_map = GRAPH_KEYS["2D_edge_map"][TOOL]
        elif representation == "simplified_2.5D":
            edge_map = GRAPH_KEYS["simplified_edge_map"][TOOL]
        elif representation == "2.5D":
            edge_map = GRAPH_KEYS["edge_map"][TOOL]
        elif representation == "2.75D":
            edge_map = RNACODER_EDGE_MAP

        if representation in ["2D", "simplified_2.5D", "2.5D", "2.75D"]:
            graph_representation_args = {
                "edge_map": edge_map,
                "graph_construction": graph_construction,
                "purine_representative": "C4",
                "pyrimidine_representative": "C2",
                "distance_edge_features": distance_edge_features,
                "residue_tokens_path": residue_tokens_path,
                "backbone_tokens_path": backbone_tokens_path,
                "base_pairs_tokens_path": base_pairs_tokens_path,
                "use_residue_tokens": hparams_dict["use_residue_tokens"],
                "use_base_pair_tokens": hparams_dict["use_base_pair_tokens"],
                "use_backbone_tokens": hparams_dict["use_backbone_tokens"],
                "residue_tokens_dim": hparams_dict["residue_tokens_dim"],
                "base_pairs_tokens_dim": hparams_dict["base_pairs_tokens_dim"],
                "backbone_tokens_dim": hparams_dict["backbone_tokens_dim"],
                "relative_orientation": hparams_dict["relative_orientation"],
                "spherical_harmonics_degree": hparams_dict["spherical_harmonics_degree"],
                "node_normal_sph_degree": hparams_dict["node_normal_sph_degree"],
                "nucleotide_pair_threshold": nucleotide_pair_threshold,
                "nucleotide_pair_min_distance": nucleotide_pair_min_distance,
                "nucleotide_pair_criterion": nucleotide_pair_criterion,
                "nucleotide_pair_contact_distance": nucleotide_pair_contact_distance,
                "nucleotide_pair_coarse_radius": nucleotide_pair_coarse_radius,
            }
            rep = RNAcoderGraphRepresentation(**graph_representation_args)

        elif representation in ("GVP_2.5D", "GVP_2.75D"):
            # rnaglib's stock GVPGraphRepresentation reads backbone coordinates
            # off per-atom xyz_<atom> node attributes, which this project's
            # all-atom graphs don't have (they only carry a "heavy_atoms" dict
            # per node) -- it KeyErrors on them. RNAcoderGVPGraphRepresentation
            # reads from heavy_atoms instead (like RNAcoderGraphRepresentation),
            # and builds the same base-pair + backbone graph as the 2D/2.5D/2.75D
            # GNN path, with RNATOM37[nt_type][13] (N1/N9) as each residue's
            # coordinate. As in that path, "2.5D" keeps all 20 base-pair/backbone
            # edge classes distinct (GRAPH_KEYS["edge_map"]) while "2.75D" collapses
            # the 18 LW families into one "base_pair" class (RNACODER_EDGE_MAP).
            # With layer_type="gvp" (plain rnaglib GVPModel, no per-relation
            # weights), the only place this distinction is visible is the
            # onehot_edge_attr edge feature's width (20 vs 3). With
            # layer_type="rgvp" (RGVPModel / RelationalGVPConv) it also sets
            # rep.num_relations, i.e. how many distinct per-relation weight
            # matrices the conv layers get.
            gvp_edge_map = GRAPH_KEYS["edge_map"][TOOL] if representation == "GVP_2.5D" else RNACODER_EDGE_MAP
            rep = RNAcoderGVPGraphRepresentation(
                edge_map=gvp_edge_map,
                residue_tokens_path=residue_tokens_path,
                backbone_tokens_path=backbone_tokens_path,
                base_pairs_tokens_path=base_pairs_tokens_path,
                use_residue_tokens=hparams_dict["use_residue_tokens"],
                use_base_pair_tokens=hparams_dict["use_base_pair_tokens"],
                use_backbone_tokens=hparams_dict["use_backbone_tokens"],
                residue_tokens_dim=hparams_dict["residue_tokens_dim"],
                base_pairs_tokens_dim=hparams_dict["base_pairs_tokens_dim"],
                backbone_tokens_dim=hparams_dict["backbone_tokens_dim"],
                onehot_edge_attr=onehot_edge_attr,
                graph_construction=graph_construction,
                nucleotide_pair_threshold=nucleotide_pair_threshold,
                nucleotide_pair_min_distance=nucleotide_pair_min_distance,
                nucleotide_pair_criterion=nucleotide_pair_criterion,
                nucleotide_pair_contact_distance=nucleotide_pair_contact_distance,
                nucleotide_pair_coarse_radius=nucleotide_pair_coarse_radius,
                knn_k=hparams_dict["knn_edges"],
            )
        elif representation.startswith("1D"):
            rep = SequenceRepresentation(framework="pyg")
        else:
            raise ValueError(f"Representation {representation} not supported")

        # Instantiate task
        remove_redundancy = not task.endswith("redundant")
        # Task folder under data/GNN/<task>; --task_data_dir overrides it.
        task_dir = task_data_dir or task
        task_root = os.path.join(script_dir.parents[2], f"data/GNN/{task_dir}")

        task_args = {
            "debug": debug,
            "graph_path": os.path.join(script_dir.parents[2],f"data/all_atom_graphs_all_rnaglib/default/graphs"),
            "root": task_root,
            "in_memory": not os.path.exists(task_root),
            "redundancy_removal": remove_redundancy,
            "precomputed": False,
        }
        task_id = task.split("_redundant")[0]
        ta = get_task(task_id=task_id, **task_args)

        # If the sequence information is needed, add it to the task dataset
        if rna_fm or representation.startswith("1D"):
            rnafm = RNAFMTransform()
            [rnafm(rna) for rna in ta.dataset]
            ta.dataset.features_computer.add_feature(feature_names = ["rnafm"], custom_encoders = {"rnafm": ListEncoder(640)})

        # The consolidated token caches hold every GNN-tasks RNA (several GB for wide
        # tokens), but only this task's RNAs are ever looked up (by graph.graph["pdbid"]): drop the
        # rest so concurrent seeds on one node don't each keep the whole set in RAM.
        task_pdbids = {name.split("_")[0].lower() for name in ta.dataset.all_rnas}
        for cache_attr in (
            "_residue_tokens_cache", "_backbone_tokens_cache", "_base_pairs_tokens_cache",
        ):
            cache = getattr(rep, cache_attr, None)
            if not cache:
                continue
            pruned = {pdbid: tokens for pdbid, tokens in cache.items() if pdbid.lower() in task_pdbids}
            if not pruned:
                raise ValueError(f"{cache_attr}: none of its {len(cache)} PDB ids match this task's RNAs")
            print(f"[{cache_attr}] kept {len(pruned)}/{len(cache)} PDBs used by {task}")
            setattr(rep, cache_attr, pruned)

        # Add the right representation to the task dataset
        ta.dataset.add_representation(rep)

        # Keep each split's built graphs in memory after their first epoch, so
        # later epochs reuse them instead of rebuilding from the RNA JSONs. Set
        # before the split subsets are carved out below so they inherit it.
        ta.dataset.cache_representations = cache_representations

        # Prepare model arguments
        if representation in ["2D", "simplified_2.5D", "2.5D", "2.75D"]:
            num_node_features = hparams_dict["residue_tokens_dim"] if hparams_dict["use_residue_tokens"] else ta.metadata["num_node_features"]
            use_edge_tokens = hparams_dict["use_base_pair_tokens"] or hparams_dict["use_backbone_tokens"]
            num_edge_features = max(hparams_dict["base_pairs_tokens_dim"], hparams_dict["backbone_tokens_dim"]) if use_edge_tokens else 64

            if hparams_dict["node_normal_sph_degree"]>0:
                num_node_features += 9

            if hparams_dict["relative_orientation"]:
                num_edge_features += 9

            if hparams_dict["spherical_harmonics_degree"]>0:
                num_edge_features += 9

            if distance_edge_features:
                # without edge tokens, the RBF is the whole of edge_feats (no 64-d placeholder)
                num_edge_features += DISTANCE_NUM_RBF - (0 if use_edge_tokens else num_edge_features)

            # When only one of the two edge-token types is enabled, the other's
            # *_tokens_dim still carries its independent (default or explicitly-passed)
            # value, which PygModel.__init__ then sees as a genuine dimension mismatch
            # requiring --edge_projection, even though the disabled type contributes no
            # edge features at all (e.g. --use_base_pair_tokens --base_pairs_tokens_dim 64
            # with --use_backbone_tokens never passed left backbone_tokens_dim at its
            # argparse default of 32, tripping PygModel's heterogeneous-dims check for an
            # isolation run that should never need a projection). Mute the disabled type's
            # dim to match the enabled one's so PygModel sees no heterogeneity -- NOT None,
            # which would also suppress PygModel's missing_base_pair_token/
            # missing_backbone_token creation for the *enabled* type (it only creates
            # either when both dims are non-None).
            _base_pairs_tokens_dim = hparams_dict["base_pairs_tokens_dim"]
            _backbone_tokens_dim = hparams_dict["backbone_tokens_dim"]
            if hparams_dict["use_base_pair_tokens"] and not hparams_dict["use_backbone_tokens"]:
                _backbone_tokens_dim = _base_pairs_tokens_dim
            elif hparams_dict["use_backbone_tokens"] and not hparams_dict["use_base_pair_tokens"]:
                _base_pairs_tokens_dim = _backbone_tokens_dim

            model_args = {
                "num_node_features": num_node_features,
                "num_edge_features": num_edge_features,
                "num_unique_edge_attrs": NUM_UNIQUE_EDGE_ATTRS[representation],
                "num_layers": hparams_dict['num_layers'],
                "hidden_channels": hparams_dict['hidden_channels'],
                "dropout_rate": hparams_dict["dropout_rate"],
                "layer_type": layer_type,
                "node_proj_dim": hparams_dict["node_proj_dim"],
                "edge_proj_dim": hparams_dict["edge_proj_dim"],
                "edge_fusion": hparams_dict["edge_fusion"],
                "update_edge_feats": hparams_dict["update_edge_feats"],
                "use_graph_norm": hparams_dict["use_graph_norm"],
                "edge_projection": edge_projection,
                "edge_proj_nonlinear": edge_proj_nonlinear,
                "onehot_edge_attr": onehot_edge_attr,
                "nnconv_mean": nnconv_mean,
                # Native (pre-geometric-feature-inflation) per-relation token
                # widths, only used by PygModel when they actually differ.
                "base_pairs_tokens_dim": _base_pairs_tokens_dim,
                "backbone_tokens_dim": _backbone_tokens_dim,
                "residue_tokens_dim": hparams_dict["residue_tokens_dim"] if hparams_dict["use_residue_tokens"] else None,
                "base_pair_relation_type_indices": {edge_map[lw_code] for lw_code in base_pair_labels},
                "B35_relation_type_index": edge_map['B35'],
                "B53_relation_type_index": edge_map['B53'],
                "edge_readout": hparams_dict["edge_readout"],
                "edge_readout_dim": hparams_dict["edge_readout_dim"],
                "edge_message_passing": hparams_dict["edge_message_passing"],
                "graph_norm_edge_mp": hparams_dict["graph_norm_edge_mp"],
                "reduce_edge_mp_relations": hparams_dict["reduce_edge_mp_relations"],
                "identity_init_edge_mp": hparams_dict["identity_init_edge_mp"],
                "node_aware_edge_mp": hparams_dict["node_aware_edge_mp"],
            }
            if rna_fm:
                model_args["num_node_features"] = 644

        elif representation in ("GVP_2.5D", "GVP_2.75D"):
            # Get the dimensions of the (scalar and vector, node and edge) features
            node_s, node_v = ta.dataset[0]['gvp_graph'].h_V
            edge_s, edge_v = ta.dataset[0]['gvp_graph'].h_E
            model_args = {
                "num_classes": ta.metadata["num_classes"],
                "graph_level": ta.metadata["graph_level"],
                "multi_label": ta.metadata["multi_label"],
                "num_layers": hparams_dict['num_layers'],
                "node_in_dim": (node_s.shape[1],node_v.shape[1]),
                "node_h_dim": hparams_dict['h_node_dim'],
                "edge_in_dim": (edge_s.shape[1],edge_v.shape[1]),
                "edge_h_dim": hparams_dict['h_edge_dim'],
                "dropout_rate": hparams_dict["dropout_rate"],
            }

        elif representation.startswith("1D"):
            use_bilstm = representation=="1D_LSTM"
            model_args = {
                "num_layers": hparams_dict['num_layers'],
                "hidden_channels": hparams_dict['hidden_channels'],
                "dropout_rate": hparams_dict["dropout_rate"],
                "use_bilstm": use_bilstm,
                "num_node_features": 644
            }

        # Seed *before* any randomness-dependent step. This must precede
        # get_split_loaders (whose `shuffle=True` reorders/re-splits the data)
        # so that a given seed fully determines the run — otherwise the split
        # order depends on whatever RNG state happened to be left over from a
        # previous seed's run in the same process, and results are not
        # reproducible per-seed.
        set_seed(seed)

        # Recompute loaders to change them for each seed (if shuffle = True)
        ta.get_split_loaders(batch_size = hparams_dict["batch_size"], recompute = False, shuffle = shuffle)

        # Opt-in two-tier precomputed cache: replace the JSON-backed dataloaders
        # (rebuilt every epoch) with ones that serve finished PyG Data from a
        # per-task skeleton cache + this config's tokens. Only supported for the
        # RNAcoderGraphRepresentation path; a no-op (with a warning) otherwise.
        # RNATrainer.setup() re-calls get_split_loaders(recompute=False), which
        # is skipped since the loaders now exist, so these survive.
        if precomputed_pyg:
            if representation in ["2D", "simplified_2.5D", "2.5D", "2.75D"]:
                from RNAcoder.GNN.pyg_cache import (
                    skeleton_dir, ensure_skeleton_cache, build_precomputed_loaders,
                )
                sk_dir = skeleton_dir(task_root, representation)
                ensure_skeleton_cache(ta, rep, sk_dir, n_jobs=(pyg_num_workers or 1))
                ta.train_dataloader, ta.val_dataloader, ta.test_dataloader = (
                    build_precomputed_loaders(
                        ta, rep, sk_dir,
                        batch_size=hparams_dict["batch_size"], seed=seed,
                        shuffle_train=shuffle, num_workers=pyg_num_workers,
                    )
                )
            else:
                print(
                    f"[precomputed_pyg] ignored: representation {representation!r} "
                    "is not an RNAcoderGraphRepresentation path"
                )

        # Per-sample training weights, if the task folder provides a sample_weights.json (e.g. to
        # down-weight sequence variants of one ligand site): the train loader draws samples with
        # probability proportional to their weight (with replacement, same number of draws per epoch
        # as training samples). Validation and test are unweighted.
        sample_weights_path = os.path.join(task_root, "sample_weights.json")
        if os.path.exists(sample_weights_path):
            with open(sample_weights_path) as f:
                sample_weights = json.load(f)
            loader = ta.train_dataloader
            train_names = (
                loader.dataset.names if hasattr(loader.dataset, "names")
                else [loader.dataset.all_rnas.inv[i] for i in range(len(loader.dataset))]
            )
            weights = torch.tensor([sample_weights[name] for name in train_names], dtype=torch.double)
            ta.train_dataloader = torch.utils.data.DataLoader(
                loader.dataset,
                batch_size=loader.batch_size,
                sampler=torch.utils.data.WeightedRandomSampler(weights, num_samples=len(weights), replacement=True),
                collate_fn=loader.collate_fn,
                num_workers=loader.num_workers,
                worker_init_fn=loader.worker_init_fn,
            )
            print(f"[sample_weights] weighted train sampler over {len(weights)} pockets "
                  f"(effective size {weights.sum() ** 2 / (weights ** 2).sum():.1f})")

        if representation in ["2D", "simplified_2.5D", "2.5D", "2.75D"]:
            if layer_type in ("gvp", "rgvp"):
                raise ValueError(
                    f"layer_type={layer_type!r} only applies to representation in "
                    f"('GVP_2.5D', 'GVP_2.75D'), got representation={representation!r}."
                )
            model = PygModel.from_task(ta, **model_args)
        elif representation in ("GVP_2.5D", "GVP_2.75D"):
            if layer_type == "gvp":
                model = GVPModel(**model_args)
            elif layer_type == "rgvp":
                model = RGVPModel(
                    num_relations=rep.num_relations,
                    use_graph_norm=hparams_dict["use_graph_norm"],
                    residue_tokens_dim=hparams_dict["residue_tokens_dim"] if hparams_dict["use_residue_tokens"] else None,
                    head=hparams_dict.get("gvp_head", "linear"),
                    **model_args,
                )
            else:
                raise ValueError(
                    f"layer_type={layer_type!r} is not supported for representation={representation!r}; "
                    "expected 'gvp' (non-relational, shared weights across edge types) or "
                    "'rgvp' (relational, one weight matrix per edge type)."
                )
        else:
            raise ValueError(f"Representation {representation} not supported")

        trainer = RNATrainer(
            ta,
            model,
            rep,
            wandb_project = project_name,
            exp_name = f"{exp_name}_seed{seed}",
            learning_rate = hparams_dict["learning_rate"],
            weight_decay = hparams_dict.get("weight_decay", 0.0),
            epochs = 1 if debug else hparams_dict["epochs"],
            seed = seed,
            batch_size = hparams_dict["batch_size"],
            output = output,
            additional_hyperparameters=additional_hyperparameters,
            save_detailed_metrics=True,
            loss_weights = hparams_dict["loss_weights"],
            early_stopping_patience = hparams_dict.get("early_stopping_patience", 30),
            train_eval_interval = hparams_dict.get("train_eval_interval", 20),
            model_selection = model_selection,
            log_test_metrics = log_test_metrics,
            use_cosine_annealing = use_cosine_annealing,
            plateau_scheduler_kwargs = (
                {"factor": 0.5, "patience": 30, "min_lr": 1e-7}
                if hparams_dict.get("plateau_scheduler", False) else None
            ),
            selection_monitor = hparams_dict.get("selection_monitor"),
            early_stopping_monitor = hparams_dict.get("early_stopping_monitor"),
        )
        trainer.train()
        end = time.time()
        print(f"Training time: {end - start} seconds")
        print("Trained")

def build_parser() -> argparse.ArgumentParser:
    """Command-line interface of this script. reconstruct_complete.py also uses it to get
    the default hyperparameters (via hparams_from_args)."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--representation',
        type=str,
        default='2.5D',
        choices=['2D', '2.5D', '2.75D', 'GVP_2.5D', 'GVP_2.75D'],
        help="Choose the graph type."
    )
    parser.add_argument(
        '--layer_type',
        type=str,
        default='2.5D',
        choices=['gcn', 'edge_gcn', 'rgcn', 'edge_rgcn', 'gat', 'rgat', 'edge_gat', 'edge_rgat', 'edge_attn', 'rgin', 'edge_rgin', 'custom_rgin', 'custom_rgat', 'gvp', 'rgvp'],
        help="Choose the graph type. 'gvp' and 'rgvp' only apply to representation in ('GVP_2.5D', 'GVP_2.75D'): "
             "'gvp' uses the non-relational rnaglib GVPModel (one shared weight matrix for every edge type); "
             "'rgvp' uses RGVPModel, giving each edge type its own weight matrices (see RelationalGVPConv)."
    )
    parser.add_argument(
        '--task',
        type=str,
        default='rna_site',
        choices=['rna_site', 'rna_prot', 'rna_ligand'],
        help="Choose the task"
    )
    parser.add_argument(
        '--lr',
        type=float,
        default=1e-4,
        help="Learning rate for the optimizer"
    )
    parser.add_argument(
        '--weight_decay',
        type=float,
        default=0.0,
        help="L2 weight decay for the Adam optimizer (default: 0.0)"
    )
    parser.add_argument(
        '--num_layers',
        type=int,
        default=3,
        help="Number of GNN layers (default: 3)"
    )
    parser.add_argument(
        '--hidden_channels',
        type=int,
        default=128,
        help="Hidden channel dimension of the GNN (default: 128)"
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=200,
        help="Number of training epochs (default: 200)"
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=8,
        help="Training batch size (default: 8)"
    )
    parser.add_argument(
        '--dropout_rate',
        type=float,
        default=0.2,
        help="Dropout rate of the GNN (default: 0.2)"
    )
    parser.add_argument(
        '--gvp_node_h_scalar',
        type=int,
        default=100,
        help="GVP hidden node scalar channel width (--representation GVP_2.5D/GVP_2.75D only, default: 100)"
    )
    parser.add_argument(
        '--gvp_node_h_vector',
        type=int,
        default=16,
        help="GVP hidden node vector channel width (--representation GVP_2.5D/GVP_2.75D only, default: 16)"
    )
    parser.add_argument(
        '--gvp_edge_h_scalar',
        type=int,
        default=32,
        help="GVP hidden edge scalar channel width (--representation GVP_2.5D/GVP_2.75D only, default: 32)"
    )
    parser.add_argument(
        '--gvp_edge_h_vector',
        type=int,
        default=1,
        help="GVP hidden edge vector channel width (--representation GVP_2.5D/GVP_2.75D only, default: 1)"
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=0,
        help="Seed"
    )
    parser.add_argument(
        '--early_stopping_patience',
        type=int,
        default=30,
        help="Early stopping patience in epochs; set to <=0 to disable early stopping "
             "entirely and train for the full --epochs (default: 30)"
    )
    parser.add_argument(
        "--folder_name",
        type=str,
        default="RNAcoder_GNN",
    )
    parser.add_argument(
        "--task_data_dir",
        type=str,
        default=None,
        help="Task folder under data/GNN/ (default: the --task name).",
    )
    parser.add_argument(
        "--pocket_level_tokens", action="store_true",
        help="Pocket tasks (rna_ligand): read the residue tokens from "
             "embeddings/GNN_tasks_<residue_encoder>_pockets_<task folder>/, where each pocket was encoded on "
             "its own (build_pocket_level_tokens.py), instead of the whole-RNA cache. Residue tokens only.",
    )
    parser.add_argument(
        "--knn_edges", type=int, default=0,
        help="--representation GVP_2.5D/GVP_2.75D: also join every residue to its K nearest residues (N1/N9), "
             "as an extra 'KNN' relation without RNAcoder tokens (default 0: no kNN edges).",
    )
    parser.add_argument(
        "--residue_encoder",
        type=str,
        default="debug",
        help="name of the encoder to use to embed residues"
    )
    parser.add_argument(
        "--base_pairs_encoder",
        type=str,
        default="debug",
        help="name of the encoder to use to embed base pairs (or nucleotide pairs, see "
             "--base_pair_edge_source)"
    )
    parser.add_argument(
        "--base_pair_edge_source",
        type=str,
        default="fr3d",
        choices=["fr3d", "distance"],
        help="Where the 'paired' relation's edges (and, when --use_base_pair_tokens, their "
             "RNAcoder embeddings) come from. 'fr3d' (default): the FR3D/rnaglib-annotated "
             "Leontis-Westhof base-pair edges already in the task's graph -- --base_pairs_encoder "
             "must be a base_pairs-trained checkpoint. 'distance': every non-consecutive residue "
             "pair within --nucleotide_pair_threshold (C1'-C1'), bypassing FR3D annotation "
             "entirely (useful for predicted structures, whose noncanonical base pairs FR3D "
             "annotates poorly) -- --base_pairs_encoder must be a nucleotide_pairs-trained "
             "checkpoint (see ResiduePairDataset pair_type='nucleotide_pairs' / "
             "src/RNAcoder/save_dataset_nucleotide_pairs.py). Both share the same "
             "--base_pairs_encoder/--use_base_pair_tokens/--base_pairs_tokens_dim flags, since a "
             "nucleotide-pair encoder is a drop-in alternative for the same 'paired' relation, "
             "not a separate encoder slot."
    )
    parser.add_argument(
        "--nucleotide_pair_threshold",
        type=float,
        default=12.0,
        help="C1'-C1' distance (Angstrom) below which two non-consecutive residues become a "
             "'paired' edge under --base_pair_edge_source distance. Should match the threshold "
             "the --base_pairs_encoder checkpoint was pretrained with (default 12.0, matching "
             "src/RNAcoder/save_dataset_nucleotide_pairs.py's default). Ignored under "
             "--base_pair_edge_source fr3d."
    )
    parser.add_argument(
        "--nucleotide_pair_min_distance",
        type=float,
        default=4.0,
        help="C1'-C1' distance (Angstrom) below which a candidate 'paired' edge under "
             "--base_pair_edge_source distance is dropped as a duplicate/near-duplicate residue "
             "position (crystallographic/NCS symmetry copy) rather than a real interaction -- see "
             "ResiduePairDataset's nucleotide_pair_min_distance docstring. Should match the value "
             "the --base_pairs_encoder checkpoint was pretrained with (default 4.0). Ignored under "
             "--base_pair_edge_source fr3d."
    )
    parser.add_argument(
        "--nucleotide_pair_criterion",
        type=str,
        default="atom_contact",
        choices=["c1_distance", "atom_contact"],
        help="How a 'paired' edge is selected under --base_pair_edge_source distance. MUST match "
             "the criterion the --base_pairs_encoder checkpoint was pretrained with, or the pairs "
             "enumerated here won't be the pairs that encoder has embeddings for (which surfaces "
             "as 'Missing base pair embeddings'). 'c1_distance': C1'-C1' below "
             "--nucleotide_pair_threshold, matching data/nucleotide_pairs_dataset_5A_*. "
             "'atom_contact': any heavy atom of residue i within --nucleotide_pair_contact_distance "
             "of any heavy atom of residue j, matching "
             "data/nucleotide_pairs_dataset_atomcontact4A_* (built by "
             "src/RNAcoder/save_dataset_nucleotide_pairs_atomcontact4A.py). Ignored under "
             "--base_pair_edge_source fr3d."
    )
    parser.add_argument(
        "--nucleotide_pair_contact_distance",
        type=float,
        default=4.0,
        help="Inter-atom distance (Angstrom) defining contact under --nucleotide_pair_criterion "
             "atom_contact (default 4.0). Ignored otherwise."
    )
    parser.add_argument(
        "--nucleotide_pair_coarse_radius",
        type=float,
        default=20.0,
        help="C1'-C1' KD-tree radius bounding the candidate set before the precise all-atom check "
             "under --nucleotide_pair_criterion atom_contact. Purely a performance bound: raising "
             "it only costs compute, lowering it below the true worst case silently drops genuine "
             "contacts (default 20.0). Ignored otherwise."
    )
    parser.add_argument(
        "--backbone_encoder",
        type=str,
        default="debug",
        help="name of the encoder to use to embed dinucleotides"
    )
    parser.add_argument(
        "--use_residue_tokens",
        action="store_true",
    )
    parser.add_argument(
        '--residue_tokens_dim',
        type=int,
        default=32,
        help="Dimension of residue tokens"
    )
    parser.add_argument(
        '--base_pairs_tokens_dim',
        type=int,
        default=32,
        help="Dimension of base pairs tokens"
    )
    parser.add_argument(
        '--backbone_tokens_dim',
        type=int,
        default=32,
        help="Dimension of backbone tokens"
    )
    parser.add_argument(
        "--use_edge_tokens",
        action="store_true",
        help="Shorthand for --use_base_pair_tokens together with --use_backbone_tokens.",
    )
    parser.add_argument(
        "--use_base_pair_tokens",
        action="store_true",
        help="Use RNAcoder base-pair embeddings as edge features, on base-pair relations only "
             "(e.g. for an isolation run with no backbone tokens).",
    )
    parser.add_argument(
        "--use_backbone_tokens",
        action="store_true",
        help="Use RNAcoder backbone embeddings as edge features, on backbone (B53/B35) relations "
             "only (e.g. for an isolation run with no base-pair tokens).",
    )
    parser.add_argument(
        "--distance_edge_features",
        action="store_true",
        help="Edge features += Gaussian RBF of each edge's minimum heavy-atom distance "
             "(rnacoder_graph.DISTANCE_NUM_RBF centers over 0-DISTANCE_RBF_MAX A).",
    )
    parser.add_argument(
        "--relative_orientation",
        action="store_true",
    )
    parser.add_argument(
        '--spherical_harmonics_degree',
        type=int,
        default=0,
        help="Degree of residue-to-residue vector spherical harmonics as edge features (0: no SH edge features)"
    )
    parser.add_argument(
        '--node_normal_sph_degree',
        type=int,
        default=0,
        help="Degree of base plane normal's spherical harmonics as node features (0: no SH node features)"
    )
    parser.add_argument(
        '--node_proj_dim',
        type=int,
        default=None,
        help="Project node embeddings to this fixed dim before the GNN (None = no projection)"
    )
    parser.add_argument(
        '--edge_proj_dim',
        type=int,
        default=None,
        help="Width to project edge embeddings to before the GNN, when --edge_projection is set "
             "(must be given together with --edge_projection: both None, or both set)."
    )
    parser.add_argument(
        '--edge_fusion',
        type=str,
        default='additive',
        choices=['additive', 'additive_linear', 'film', 'film_gate', 'nnconv'],
        help="How the per-edge RNAcoder embedding is fused into the GNN message. 'additive' adds "
             "a non-linear MLP projection of the embedding to the source node's feature (edge_rgcn "
             "layer); 'additive_linear' is the same additive scheme but with a single linear layer "
             "instead of the MLP (edge_rgcn layer); 'film' instead computes a FiLM-style gate and "
             "shift from the embedding via two small MLPs, gamma(e) * h_j + beta(e) (edge_rgcn "
             "layer); 'film_gate' keeps only the multiplicative gate, gamma(e) * h_j, with no "
             "additive shift (edge_rgcn layer); 'nnconv' instead switches the layer itself to "
             "edge_gcn (NNConv), which computes a per-edge weight "
             "matrix from the embedding rather than fusing it into an RGCN message."
    )
    parser.add_argument(
        '--update_edge_feats',
        action=argparse.BooleanOptionalAction,
        default=False,
        help="If set, the projected edge embedding is refined after each GNN layer as a residual "
             "function of its own previous state and the just-updated source-node state, instead "
             "of being re-injected unchanged (and untransformed by any nonlinearity) at every layer. "
             "Off by default; disable an --update_edge_feats default inherited from a launch wrapper "
             "with --no-update_edge_feats. Mutually exclusive with --edge_message_passing."
    )
    parser.add_argument(
        "--model_selection",
        type=str,
        default="best_val",
        choices=["best_val", "last_epoch"],
        help=(
            "How to select the reported model. 'best_val' (default) early-stops "
            "on the monitored val metric and reports/uses the best-val epoch. "
            "'last_epoch' disables early stopping, runs the full number of "
            "epochs, and reports/uses the last epoch (its exp_name gets a "
            "'_last' suffix so results don't collide with the best_val run)."
        ),
    )

    parser.add_argument(
        "--use_cosine_annealing",
        action="store_true",
        help="Anneal the learning rate over training with "
             "torch.optim.lr_scheduler.CosineAnnealingLR (T_max=epochs), stepped once per "
             "epoch. Off by default (constant learning rate)."
    )
    parser.add_argument(
        "--plateau_scheduler",
        action="store_true",
        help="ReduceLROnPlateau on the val loss "
             "(factor 0.5, patience 30, min_lr 1e-7), stepped once per epoch. Overrides "
             "--use_cosine_annealing. Off by default (constant learning rate)."
    )
    parser.add_argument(
        "--gvp_head",
        type=str,
        default="linear",
        choices=["linear", "mlp"],
        help="--layer_type rgvp readout: 'linear' (default, GVPModel's: GVP to scalars + one "
             "Linear) or 'mlp' (vector-gated GVP to (32,1), GVP to 32 scalars, "
             "MLP [64, 32] with LayerNorm/GELU/dropout --dropout_rate, final Linear)."
    )
    parser.add_argument(
        "--loss_weights",
        type=str,
        default="ratio",
        choices=["ratio", "sqrt_ratio"],
        help="BCE pos_weight of binary tasks: neg/pos ('ratio', default) or sqrt(neg/pos) "
             "('sqrt_ratio')."
    )
    parser.add_argument(
        "--selection_monitor",
        type=str,
        default=None,
        help="Per-epoch log key selecting the best-val weights (e.g. "
             "val_global_balanced_accuracy: balanced accuracy pooled over all val "
             "residues). Default: RNATrainer._MONITOR_PRIORITY."
    )
    parser.add_argument(
        "--early_stopping_monitor",
        type=str,
        default=None,
        help="Per-epoch log key driving early stopping, if different from the selection "
             "metric (e.g. val_global_auc: AUC pooled over all val "
             "residues). Default: same as --selection_monitor."
    )
    parser.add_argument(
        "--graph_norm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use GraphNorm (per-graph normalization) instead of BatchNorm1d after each GNN "
             "layer. Off by default (BatchNorm1d)."
    )
    parser.add_argument(
        "--edge_projection",
        choices=["per_type", "shared", None],
        default=None,
        help="If not None, apply a projection module to the edge features (independent of "
             "--node_proj_dim, which does the same for node features). "
             "If set to per_type, apply a different projection module for base pairs, B35 and B53 edges. "
             "If set to shared, apply the same projection weights to all edges. "
             "Must be set together with --edge_proj_dim: both None, or both given."
    )
    parser.add_argument(
        "--edge_proj_nonlinear",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Give each of the projections (see --edge_projection) a ReLU hidden layer instead of a " \
             "single affine Linear -> LayerNorm map, so each relation can learn a non-linear " \
             "reshaping of its RNAcoder token before fusion. LayerNorm stays the terminal op" \
             "either way. Only meaningful with --edge_projection not None. On by default; disable with "
             "--no-edge_proj_nonlinear."
    )
    parser.add_argument(
        "--nnconv_mean",
        action="store_true",
        help="Use aggr='mean' instead of the NNConv default aggr='add' (sum) in the 'edge_gcn' "
             "layer, so a node's incoming message is averaged over its neighbors instead of "
             "scaling with its degree -- matches how 'edge_rgcn' (RelationalGraphConv) already "
             "aggregates. Off by default (aggr='add')."
    )
    parser.add_argument(
        "--edge_readout",
        action="store_true",
        help="Late edge -> node readout fusion: after message passing, pool each node's "
             "incident RNAcoder edge tokens (attention-gated, over both endpoints) and fuse "
             "them into that node's final hidden state before the classifier, giving the edge "
             "geometry a direct un-averaged path to the prediction. For RNAcoder-token runs."
    )
    parser.add_argument(
        "--edge_readout_dim",
        type=int,
        default=32,
        help="Width the pooled incident-edge features are projected to for the late edge -> "
             "node readout fusion (see --edge_readout). Default 32."
    )
    parser.add_argument(
        "--edge_message_passing",
        action="store_true",
        help="GearNet-style edge message passing (geometry-free): before each node conv, "
             "refine the RNAcoder edge tokens on the LINE GRAPH of the RNA graph -- each edge "
             "exchanges messages with the edges it is chained to, typed by the ordered pair of "
             "base-pair / backbone relations (no coordinates / angle bins). Lets an edge token "
             "carry multi-edge (e.g. pseudoknot) context before the node layer consumes it. "
             "Composes with edge_rgcn additive fusion."
    )
    parser.add_argument(
        "--graph_norm_edge_mp",
        action="store_true",
        help="Use GraphNorm (per-graph normalization, over edge_batch = batch[edge_index[0]]) "
             "instead of BatchNorm1d for the edge-message-passing block's normalization (see "
             "--edge_message_passing). Only meaningful together with --edge_message_passing. "
             "Off by default (BatchNorm1d)."
    )
    parser.add_argument(
        "--reduce_edge_mp_relations",
        action="store_true",
        help="Collapse the edge-message-passing line graph's num_unique_edge_attrs**2 raw "
             "(rel_a, rel_b) relations down to a smaller set: merges (B53,B53) and (B35,B35) "
             "into one 'chain continues' relation (mirror images of the same physical pattern, "
             "seen from opposite traversal directions) and drops the (B53,B35)/(B35,B53) "
             "combinations, which can never occur (a residue has at most one 5' and one 3' "
             "neighbor). Every combination involving a base pair keeps its own distinct relation. "
             "Only meaningful together with --edge_message_passing. Off by default (raw R*R)."
    )
    parser.add_argument(
        "--identity_init_edge_mp",
        action="store_true",
        help="Zero-init the edge-message-passing block's output projection (edge_mp_out_proj), "
             "the last op before the residual add (edge_feats + ef_msg), so at init the block is "
             "an identity pass-through (ef_msg == 0) and the refinement is learned as a residual "
             "on top, instead of injecting an untrained transform from step 0. Only meaningful "
             "together with --edge_message_passing. Off by default."
    )
    parser.add_argument(
        "--node_aware_edge_mp",
        action="store_true",
        help="Feed each edge-message-passing line-graph edge (which joins two original RNA "
             "edges through a shared nucleotide) the INITIAL feature of that shared node "
             "(computed once, before any node conv) as its own edge_attr, via "
             "RelationalGraphConv's existing edge_fusion path -- so the line-graph message "
             "passing is itself edge-aware of node identity, not just of the (rel_a, rel_b) "
             "relation type. Only meaningful together with --edge_message_passing. Off by "
             "default (edge_mp_convs gets no edge_attr, as before)."
    )
    parser.add_argument(
        "--log_test_metrics",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Evaluate and log the test-split metrics to wandb every epoch "
            "(like the val metrics), on top of the single final test "
            "evaluation. Monitoring only: does not affect early stopping or "
            "model selection. Disable with --no-log_test_metrics."
        ),
    )
    parser.add_argument(
        "--onehot_edge_attr",
        action="store_true",
    )
    parser.add_argument(
        "--debug", action="store_true",
        help=(
            "Run the full pipeline on a small subset (20 pairs) for fast iteration. "
        ),
    )
    parser.add_argument(
        "--all_modifications", action="store_true",
        help=(
            "Use the nt_types=\"all\" GNN-tasks embeddings — i.e. also include residues whose "
            "nt_full has no RNATOM37 entry (novel/uncatalogued modifications), encoded from "
            "data/<pair_type>_dataset_5A_GNN_tasks_all_modifications/. Such residues carry "
            "only a graph representation and are only meaningful for encoder_type='equiformerv3', "
            "so every RNAcoder encoder actually enabled via --use_residue_tokens / "
            "--use_base_pair_tokens / --use_backbone_tokens (directly or through "
            "--use_edge_tokens) must be an equiformerv3 checkpoint, or this errors out. "
            "Appends '_all_modifications' to the GNN-tasks token paths "
            "(embeddings/GNN_tasks_<encoder>_all_modifications/) for --residue_encoder, "
            "--base_pairs_encoder and --backbone_encoder alike. Off by default."
        ),
    )
    parser.add_argument(
        "--num_workers", type=int, default=4,
        help=(
            "DataLoader workers used only when auto-encoding missing GNN-tasks embeddings for "
            "--residue_encoder / --base_pairs_encoder / --backbone_encoder (see "
            "_encode_gnn_tasks_if_missing). (default: 4)"
        ),
    )
    parser.add_argument(
        "--precomputed_pyg",
        action="store_true",
        help=(
            "Opt in to the two-tier precomputed PyG cache (src/RNAcoder/GNN/pyg_cache.py): "
            "serve finished graphs from a per-task skeleton cache (built once, reused across "
            "encoder/latent-dim cells) + this run's tokens, instead of re-parsing the RNA JSONs "
            "every epoch. Only affects the RNAcoderGraphRepresentation path (2D/2.5D/2.75D). "
            "Off by default (original JSON-backed dataloaders)."
        ),
    )
    parser.add_argument(
        "--pyg_num_workers", type=int, default=0,
        help=(
            "DataLoader workers for the --precomputed_pyg path, and joblib jobs for the one-time "
            "skeleton build. 0 (default) keeps a single-process, deterministic loader."
        ),
    )
    parser.add_argument(
        "--cache_representations",
        action="store_true",
        help=(
            "Keep each split's built PyG graphs in memory after the first epoch and reuse them on "
            "every subsequent epoch, instead of rebuilding them from the RNA JSONs each time. "
            "Off by default."
        ),
    )
    parser.add_argument(
        "--exp_name",
        type=str,
        default=None,
        help=(
            "Custom name for the run, overwriting the auto-derived default (task + representation + "
            "encoder-identity tags etc., see below). Use this when the auto-derived name doesn't "
            "distinguish two configs that should stay separate (e.g. it only tags encoders as "
            "'eq'/'tf' plus latent dim, so two different checkpoints from the same family/dim would "
            "otherwise collapse onto the same exp_name and overwrite each other's results when run "
            "concurrently)."
        ),
    )

    return parser


def hparams_from_args(args: argparse.Namespace) -> dict:
    """The hparams_dict that run_experiment_one_seed expects, built from parsed CLI args."""
    use_base_pair_tokens = args.use_edge_tokens or args.use_base_pair_tokens
    use_backbone_tokens = args.use_edge_tokens or args.use_backbone_tokens
    return {
        'num_layers': args.num_layers,
        'hidden_channels': args.hidden_channels,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.lr,
        'weight_decay': args.weight_decay,
        'dropout_rate': args.dropout_rate,
        'loss_weights': args.loss_weights,
        'plateau_scheduler': args.plateau_scheduler,
        'gvp_head': args.gvp_head,
        'selection_monitor': args.selection_monitor,
        'early_stopping_monitor': args.early_stopping_monitor,
        'knn_edges': args.knn_edges,
        'pocket_level_tokens': args.pocket_level_tokens,
        'early_stopping_patience': (
            args.early_stopping_patience if args.early_stopping_patience > 0 else None
        ),
        'train_eval_interval': 20,
        "use_residue_tokens": args.use_residue_tokens,
        "use_base_pair_tokens": use_base_pair_tokens,
        "use_backbone_tokens": use_backbone_tokens,
        "residue_encoder": args.residue_encoder,
        "base_pairs_encoder": args.base_pairs_encoder,
        "backbone_encoder": args.backbone_encoder,
        "residue_tokens_dim": args.residue_tokens_dim,
        "base_pairs_tokens_dim": args.base_pairs_tokens_dim,
        "backbone_tokens_dim": args.backbone_tokens_dim,
        "h_node_dim": (args.gvp_node_h_scalar, args.gvp_node_h_vector),
        "h_edge_dim": (args.gvp_edge_h_scalar, args.gvp_edge_h_vector),
        "relative_orientation": args.relative_orientation,
        "spherical_harmonics_degree": args.spherical_harmonics_degree,
        "node_normal_sph_degree": args.node_normal_sph_degree,
        "node_proj_dim": args.node_proj_dim,
        "edge_proj_dim": args.edge_proj_dim,
        "edge_fusion": args.edge_fusion,
        "update_edge_feats": args.update_edge_feats,
        "use_graph_norm": args.graph_norm,
        "edge_readout": args.edge_readout,
        "edge_readout_dim": args.edge_readout_dim,
        "edge_message_passing": args.edge_message_passing,
        "graph_norm_edge_mp": args.graph_norm_edge_mp,
        "reduce_edge_mp_relations": args.reduce_edge_mp_relations,
        "identity_init_edge_mp": args.identity_init_edge_mp,
        "node_aware_edge_mp": args.node_aware_edge_mp,
    }


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    if args.knn_edges > 0 and args.representation not in ("GVP_2.5D", "GVP_2.75D"):
        parser.error("--knn_edges only applies to --representation GVP_2.5D/GVP_2.75D")

    split = "struc"

    layer_type = args.layer_type

    folder_name = args.folder_name
    rna_fm = False
    output = "wandb"
    retrain = False
    debug = args.debug

    task = args.task
    # --use_edge_tokens is a shorthand for enabling both; the two dedicated
    # flags let a run enable just one (e.g. an isolation run).
    use_base_pair_tokens = args.use_edge_tokens or args.use_base_pair_tokens
    use_backbone_tokens = args.use_edge_tokens or args.use_backbone_tokens

    # --all_modifications is only compatible with equiformerv3 encoders (see
    # _require_equiformer_encoder) -- check every RNAcoder encoder actually enabled via
    # --use_*_tokens, not the (possibly unused, default "debug") --*_encoder args.
    if args.all_modifications:
        if args.use_residue_tokens:
            _require_equiformer_encoder("residues", args.residue_encoder)
        if use_base_pair_tokens:
            _require_equiformer_encoder("base_pairs", args.base_pairs_encoder)
        if use_backbone_tokens:
            _require_equiformer_encoder("backbone", args.backbone_encoder)

    hparams_set = hparams_from_args(args)
    if args.representation in ["2D", "2.5D", "2.75D", "GVP_2.5D", "GVP_2.75D"]:
        representation = args.representation
    else:
        representation = "2D"

    # "distance" bypasses FR3D annotation for the "paired" relation's edges (and, when
    # --use_base_pair_tokens, their RNAcoder embeddings) -- see --base_pair_edge_source.
    graph_construction = "nucleotide_pairs" if args.base_pair_edge_source == "distance" else "base_pair"

    distance_edge_features = args.distance_edge_features
    _all_mod_suffix = "_all_modifications" if args.all_modifications else ""
    if args.residue_encoder:
        residue_tokens_path = script_dir.parents[2] / "embeddings" / f"GNN_tasks_{args.residue_encoder}{_all_mod_suffix}"
    if args.backbone_encoder:
        backbone_tokens_path = script_dir.parents[2] / "embeddings" / f"GNN_tasks_{args.backbone_encoder}{_all_mod_suffix}"
    if args.base_pairs_encoder:
        base_pairs_tokens_path = script_dir.parents[2] / "embeddings" / f"GNN_tasks_{args.base_pairs_encoder}{_all_mod_suffix}"
    # Pocket-level residue tokens (each pocket encoded without the rest of its RNA), built by
    # build_pocket_level_tokens.py; never auto-encoded, so the cache must already exist.
    if args.pocket_level_tokens:
        if not args.use_residue_tokens or use_base_pair_tokens or use_backbone_tokens or args.all_modifications:
            raise ValueError(
                "--pocket_level_tokens needs --use_residue_tokens and no base-pair/backbone tokens or --all_modifications"
            )
        pocket_task_dir = args.task_data_dir or args.task
        residue_tokens_path = (
            script_dir.parents[2] / "embeddings" / f"GNN_tasks_{args.residue_encoder}_pockets_{pocket_task_dir}"
        )
        if not (residue_tokens_path / "consolidated_residues.pt").exists():
            raise ValueError(
                f"--pocket_level_tokens: {residue_tokens_path}/consolidated_residues.pt not found -- build it with "
                "src/RNAcoder/GNN/build_pocket_level_tokens.py"
            )

    # Auto-encode GNN-tasks embeddings for whichever of --residue_encoder / --base_pairs_encoder /
    # --backbone_encoder are actually enabled (via --use_*_tokens) and don't have their embeddings
    # directory on disk yet (see _encode_gnn_tasks_if_missing). The dataset threshold is inferred per-encoder from
    # its own checkpoint (see _infer_gnn_tasks_threshold), not passed in here.
    if args.use_residue_tokens:
        _encode_gnn_tasks_if_missing(
            "residues", args.residue_encoder, residue_tokens_path,
            args.batch_size, args.num_workers, args.debug, args.all_modifications,
        )
    if use_base_pair_tokens:
        _encode_gnn_tasks_if_missing(
            "base_pairs", args.base_pairs_encoder, base_pairs_tokens_path,
            args.batch_size, args.num_workers, args.debug, args.all_modifications,
            pair_type=("nucleotide_pairs" if args.base_pair_edge_source == "distance" else "base_pairs"),
        )
    if use_backbone_tokens:
        _encode_gnn_tasks_if_missing(
            "backbone", args.backbone_encoder, backbone_tokens_path,
            args.batch_size, args.num_workers, args.debug, args.all_modifications,
        )

    # Distinguish "both token types" from an isolation run (only one enabled)
    # directly in the filename, so results can be traced back without opening
    # the hyperparameters json.
    if use_base_pair_tokens and use_backbone_tokens:
        edge_tokens_suffix = "_edge_tokens"
    elif use_base_pair_tokens:
        edge_tokens_suffix = "_bp_tokens_only"
    elif use_backbone_tokens:
        edge_tokens_suffix = "_bb_tokens_only"
    else:
        edge_tokens_suffix = ""

    # Two runs that only differ by which RNAcoder encoder checkpoint produced
    # the tokens (e.g. transformer vs equiformerv3) or by --edge_proj_dim
    # previously produced the *same* exp_name and therefore the same results
    # path, silently overwriting each other's output when launched close
    # together (as sweeps over those axes do). Encode both in the filename --
    # base-pair and backbone tags independently, since e.g. bp=eq/bb=eq and
    # bp=eq/bb=tf (same latent dims) previously collapsed to the same tag
    # (whichever of the two was non-empty first) and silently overwrote each
    # other's results.
    encoder_suffix = ""
    if use_base_pair_tokens or use_backbone_tokens:
        def _encoder_tag(name):
            if not name:
                return None
            # released checkpoints (rnacoder_<element>_5A_dim<d>) are all equiformerv3
            if "_eq_" in name or name.startswith("rnacoder_"):
                return "eq"
            if "_tf_" in name:
                return "tf"
            return name
        bp_tag = _encoder_tag(args.base_pairs_encoder)
        bb_tag = _encoder_tag(args.backbone_encoder)
        if bp_tag:
            # Tag whether the "paired" relation's edges/embeddings came from FR3D
            # annotation or the distance-based nucleotide_pairs alternative -- two
            # checkpoints from the same family/dim (e.g. an equiformerv3 base-pair encoder
            # and an equiformerv3 nucleotide-pair encoder) would otherwise both tag as "eq" and collapse
            # onto the same exp_name.
            bp_tag = f"{bp_tag}dist" if args.base_pair_edge_source == "distance" else bp_tag
            encoder_suffix += f"_bp{bp_tag}"
        if bb_tag:
            encoder_suffix += f"_bb{bb_tag}"

    # For a residue-tokens-ONLY run (no edge tokens) the encoder_suffix above is
    # empty and lat_suffix only records the residue *dimension*, so two runs that
    # differ only by which residue encoder produced the tokens (e.g. eq vs tf vs
    # uni at the same latent dim) would collapse to the same exp_name and silently
    # overwrite each other's results. Tag the residue encoder family here so a
    # residue-encoder sweep stays distinguishable. Scoped to residue-only runs so
    # edge-token run names are unchanged.
    res_suffix = ""
    if args.use_residue_tokens and not use_base_pair_tokens and not use_backbone_tokens:
        def _res_tag(name):
            if not name:
                return "none"
            if "uni" in name:
                return "uni"
            # released checkpoints (rnacoder_<element>_5A_dim<d>) are all equiformerv3
            if "_eq_" in name or name.startswith("rnacoder_"):
                return "eq"
            if "_tf_" in name:
                return "tf"
            return name
        res_suffix = f"_res{_res_tag(args.residue_encoder)}"

    # node_proj_dim and edge_projection are independent on/off switches (one
    # projects node features, the other edges), so each gets its own suffix
    # condition rather than a single combined one.
    ep_suffix = f"_ep{args.edge_proj_dim}" if args.edge_projection is not None else ""
    np_suffix = f"_np{args.node_proj_dim}" if args.node_proj_dim is not None else ""
    proj_suffix = f"{ep_suffix}{np_suffix}"

    # Two runs that only differ by the RNAcoder encoder checkpoint's latent
    # dimension (e.g. lat16 vs lat32, same family/task/edge_proj_dim) also
    # previously produced the *same* exp_name -- observed in practice as
    # concurrent lat16/lat32 launches silently overwriting each other's
    # results file. Encode the token dimension(s) in the filename too.
    lat_suffix = ""
    if args.use_residue_tokens or use_base_pair_tokens or use_backbone_tokens:
        lat_suffix = f"_residue_lat{args.residue_tokens_dim}"
    if use_base_pair_tokens:
        lat_suffix += f"_bp_lat{args.base_pairs_tokens_dim}"
    if use_backbone_tokens:
        lat_suffix += f"_bb_lat{args.backbone_tokens_dim}"

    if args.exp_name is not None:
        exp_name = args.exp_name
    else:
        exp_name = (
            f"{args.task}_{args.representation}"
            f"{'_residue_tokens' if args.use_residue_tokens else ''}"
            f"{'_pocket_level' if args.pocket_level_tokens else ''}"
            f"{edge_tokens_suffix}"
            f"{encoder_suffix}"
            f"{res_suffix}"
            f"{lat_suffix}"
            f"_{args.layer_type}"
            f"{'_' + args.edge_fusion if args.edge_fusion != 'additive' else ''}"
            f"{'_edge-update' if args.update_edge_feats else ''}"
            f"{'_edge-readout' if args.edge_readout else ''}"
            f"{'_edge-mp' if args.edge_message_passing else ''}"
            f"{'_last' if args.model_selection == 'last_epoch' else ''}"
            f"{f'_projection{args.edge_projection}' if args.edge_projection is not None else ''}"
            f"{proj_suffix}"
            f"{'_edge_proj_nonlinear' if args.edge_proj_nonlinear and args.edge_projection is not None else ''}"
            f"{f'_edge_fusion{args.edge_fusion}' if args.edge_fusion else ''}"
            f"{'_nnconv_mean' if args.nnconv_mean else ''}"
        )
    params = (task, split, args.seed, True, hparams_set, rna_fm, representation, layer_type, output, folder_name, retrain, debug, graph_construction, distance_edge_features, exp_name, residue_tokens_path, backbone_tokens_path, base_pairs_tokens_path, args.model_selection, args.log_test_metrics, args.use_cosine_annealing, args.edge_projection, args.edge_proj_nonlinear, args.onehot_edge_attr, args.nnconv_mean)
    run_experiment_one_seed(
        *params,
        precomputed_pyg=args.precomputed_pyg,
        pyg_num_workers=args.pyg_num_workers,
        cache_representations=args.cache_representations,
        nucleotide_pair_threshold=args.nucleotide_pair_threshold,
        nucleotide_pair_min_distance=args.nucleotide_pair_min_distance,
        nucleotide_pair_criterion=args.nucleotide_pair_criterion,
        nucleotide_pair_contact_distance=args.nucleotide_pair_contact_distance,
        nucleotide_pair_coarse_radius=args.nucleotide_pair_coarse_radius,
        task_data_dir=args.task_data_dir,
    )