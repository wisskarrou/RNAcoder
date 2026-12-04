"""Two-tier precomputed PyG cache for the GNN training path.

Motivation
----------
The default GNN training loop iterates ``task.train_dataloader`` (rnaglib's
``RNADataset``), and *every* access recomputes the whole PyG graph from
scratch: JSON parse -> NetworkX build -> ``fix_buggy_edges`` -> node/edge
sorting -> per-edge Python loop -> three token ``torch.load``s -> frame build.
None of this is memoized, so it runs identically on every one of the (up to)
200 epochs. The JSON parse alone dominates (~50 ms/sample).

Tier 1 — skeleton (this module's ``build_skeleton_cache``)
    Everything derivable from the graph JSON + task target var, and thus
    *independent of the encoder configuration*: node ordering, ``edge_index``,
    ``edge_attr``, targets ``y``, RNAcoder frames, ``nt_features`` fallback, and
    per-edge token-stitch metadata. Built **once per task** (keyed by the graph
    representation, e.g. ``2.75D``) and reused by every encoder/latent-dim
    gridsearch cell. See ``RNAcoderGraphRepresentation.build_skeleton``.

Tier 2 — token merge at load (``SkeletonPygDataset`` / ``assemble``)
    Given a skeleton + the current config, ``RNAcoderGraphRepresentation.assemble``
    stitches the residue/base-pair/backbone tokens and geometric features into
    the final ``Data`` — no JSON, no NetworkX, no frame rebuild. Token files are
    loaded through an LRU cache (``rnacoder_graph._load_token_dict``) so they
    stay resident across epochs.

This whole path is opt-in (``run_one_exp.py --precomputed_pyg``); with the flag
off, nothing here runs and the original pipeline is used unchanged.
"""

from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader, Dataset

from rnaglib.utils import load_graph

from RNAcoder.utils import seed_worker

# Marker written once a task's skeleton cache is fully built.
SKELETON_MARKER = ".skeleton_done"


def skeleton_dir(task_root, representation: str) -> Path:
    """Directory holding a task's skeleton cache for a given graph representation.

    Keyed by ``representation`` because the edge set / ``edge_attr`` depend on
    the representation's edge map (e.g. ``2.5D`` vs ``2.75D``); everything else
    in the skeleton is representation-independent.
    """
    return Path(task_root) / f"pyg_skeleton_{representation}"


def _build_one_skeleton(dataset_path, extension, name, features_computer, rep, out_dir):
    out = Path(out_dir) / f"{name}.pt"
    if out.exists():
        return
    nx_path = Path(dataset_path) / f"{name}{extension}"
    graph = load_graph(str(nx_path))
    graph.name = name
    # Mirror RNADataset.__getitem__: features_computer is called on the same
    # rna_dict shape before the representation would run.
    features_dict = features_computer(
        {"rna": graph, "graph_path": nx_path, "cif_path": None}
    )
    skeleton = rep.build_skeleton(graph, features_dict)
    skeleton["rna_name"] = name
    torch.save(skeleton, out)


def build_skeleton_cache(ta, rep, out_dir, n_jobs: int = 1, verbose: bool = True):
    """Build (or complete) the per-task skeleton cache in ``out_dir``.

    Idempotent: existing ``<name>.pt`` files are skipped. ``n_jobs > 1`` uses
    joblib process parallelism; on any pickling issue it falls back to a
    sequential build (this is a one-time cost, amortized over the gridsearch).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset = ta.dataset
    names = list(dataset.all_rnas.keys())
    todo = [n for n in names if not (out_dir / f"{n}.pt").exists()]
    if verbose:
        print(f"[pyg skeleton] building {len(todo)}/{len(names)} skeletons in {out_dir}")

    dataset_path = dataset.dataset_path
    extension = dataset.extension
    features_computer = dataset.features_computer

    def work(name):
        try:
            _build_one_skeleton(dataset_path, extension, name, features_computer, rep, out_dir)
        except Exception as e:  # noqa: BLE001 — report and continue, don't abort the whole build
            print(f"[pyg skeleton] FAILED {name}: {e}")

    ran_parallel = False
    if n_jobs and n_jobs != 1:
        try:
            from joblib import Parallel, delayed
            Parallel(n_jobs=n_jobs)(delayed(work)(n) for n in todo)
            ran_parallel = True
        except Exception as e:  # noqa: BLE001
            print(f"[pyg skeleton] parallel build failed ({e}); falling back to sequential")
    if not ran_parallel:
        for name in todo:
            work(name)

    (out_dir / SKELETON_MARKER).write_text("")
    if verbose:
        print(f"[pyg skeleton] done ({out_dir})")


def ensure_skeleton_cache(ta, rep, out_dir, n_jobs: int = 1):
    """Build the skeleton cache if it is missing or incomplete."""
    out_dir = Path(out_dir)
    marker = out_dir / SKELETON_MARKER
    names = list(ta.dataset.all_rnas.keys())
    need = (not marker.exists()) or any(
        not (out_dir / f"{n}.pt").exists() for n in names
    )
    if need:
        build_skeleton_cache(ta, rep, out_dir, n_jobs=n_jobs)


class SkeletonPygDataset(Dataset):
    """Serves finished PyG ``Data`` from cached skeletons + current-config tokens."""

    def __init__(self, names, sk_dir, rep):
        self.names = list(names)
        self.dir = Path(sk_dir)
        self.rep = rep

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        skeleton = torch.load(self.dir / f"{name}.pt", weights_only=False)
        data = self.rep.assemble(skeleton)
        data.rna_name = name
        return data


class _Collater:
    """Collate finished ``Data`` into the ``{"graph", "rna"}`` dict the loop expects.

    Reproduces ``RNAcoderGraphRepresentation.batch`` (dtype fixups +
    ``has_edge_feats_mask``) and provides ``batch["rna"]`` with ``.name`` for
    ``RNATrainer.save_results``.
    """

    def __call__(self, datas):
        from torch_geometric.data import Batch

        batch = Batch.from_data_list(datas)
        batch.edge_index = batch.edge_index.to(torch.int64)
        batch.edge_attr = batch.edge_attr.to(torch.int64)
        try:
            batch.edge_feats = batch.edge_feats.to(torch.float32)
            batch.has_edge_feats_mask = torch.tensor(
                [~torch.isnan(s.edge_feats).any() for s in datas]
            )
        except Exception:
            pass
        return {
            "graph": batch,
            "rna": [SimpleNamespace(name=d.rna_name) for d in datas],
        }


def build_precomputed_loaders(
    ta, rep, sk_dir, batch_size, seed, shuffle_train: bool = True, num_workers: int = 0
):
    """Build train/val/test DataLoaders over the precomputed skeleton cache.

    Splits follow ``ta.train_ind/val_ind/test_ind`` (indices into the full
    dataset), mapped to RNA names via ``ta.dataset.all_rnas.inv`` — identical to
    how ``RNADataset.subset`` selects each split. No explicit generator is
    passed (matching rnaglib's ``Task.set_loaders``): with ``num_workers=0`` the
    train shuffle draws from the global RNG that ``set_seed(seed)`` seeds just
    before the loaders are built, so this path shuffles bit-identically to the
    original JSON-backed loaders — the two differ only in *how* each graph is
    produced, not in ordering. ``seed`` is accepted for signature symmetry.
    """
    del seed  # ordering comes from the already-seeded global RNG (see docstring)
    inv = ta.dataset.all_rnas.inv
    train_names = [inv[i] for i in ta.train_ind]
    val_names = [inv[i] for i in ta.val_ind]
    test_names = [inv[i] for i in ta.test_ind]

    collate = _Collater()

    def make(names, shuffle):
        return DataLoader(
            SkeletonPygDataset(names, sk_dir, rep),
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=collate,
            num_workers=num_workers,
            worker_init_fn=seed_worker if num_workers > 0 else None,
        )

    return (
        make(train_names, shuffle_train),
        make(val_names, False),
        make(test_names, False),
    )
