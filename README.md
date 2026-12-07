<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/rnacoder_logo_dark.svg">
  <img src="figures/rnacoder_logo_light.svg" alt="RNAcoder" width="360">
</picture>
</p>

# RNAcoder: Tokenizing RNA Structure with Local All-Atom Autoencoders

**Pretrained all-atom tokens for every residue, base pair and dinucleotide of an RNA 3D structure, ready to use as node and edge features in graph neural networks.**

<p align="center">
<a href="https://arxiv.org/abs/2612.07777"><b>Paper</b></a> ·
<a href="https://arxiv.org/pdf/2612.07777"><b>PDF</b></a> ·
<a href="https://wisskarrou.github.io/RNAcoder-site/"><b>Interactive explorer</b></a> ·
<a href="https://zenodo.org/records/24714110"><b>Data</b></a>
</p>

[![arXiv](https://img.shields.io/badge/arXiv-2612.07777-b31b1b.svg)](https://arxiv.org/abs/2612.07777)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Data: Zenodo](https://zenodo.org/badge/DOI/10.5281/zenodo.24714110.svg)](https://zenodo.org/records/24714110)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](setup_env.sh)
[![PyTorch 2.4](https://img.shields.io/badge/PyTorch-2.4-ee4c2c.svg)](setup_env.sh)
[![Explore the token spaces](https://img.shields.io/badge/explore-token%20spaces-7cc4ff.svg)](https://wisskarrou.github.io/RNAcoder-site/)

[![The RNAcoder token spaces: UMAPs of base-pair, residue and dinucleotide tokens. Click to open the interactive explorer.](figures/latent_space_teaser.png)](https://wisskarrou.github.io/RNAcoder-site/)

<p align="center">
<b>Explore the token spaces interactively:</b>
<a href="https://wisskarrou.github.io/RNAcoder-site/residues/">residues</a> ·
<a href="https://wisskarrou.github.io/RNAcoder-site/base-pairs/">base pairs</a> ·
<a href="https://wisskarrou.github.io/RNAcoder-site/dinucleotides/">dinucleotides</a><br>
<sub>Each point is one residue, base pair or dinucleotide of a held-out PDB structure. Hover it to see the structure decoded from its token (red) over the input (green).</sub>
</p>

## Why RNAcoder

- **All-atom, local and context-free.** Each token is computed from the heavy atoms of one residue, one base pair or one dinucleotide (two consecutive residues), so it is the same wherever the element occurs: in a whole RNA, a chain or a binding pocket.
- **Faithful.** The tokens come from autoencoders trained to rebuild every heavy atom, atom type and residue type, modified nucleotides included. The Leontis–Westhof families emerge in the base-pair token space although the encoder is never trained to predict them.
- **Plug-in features for GNNs.** Residue tokens become node features; base-pair and dinucleotide tokens become edge features of the RNA graph. The downstream pipeline for the rnaglib benchmark tasks is included.

<p align="center"><img src="figures/rnacoder_overview.png" alt="How RNAcoder works: all-atom local frames of residues, base pairs and dinucleotides are encoded into tokens, which become node and edge features of a graph neural network." width="88%"></p>

## Quickstart: tokens for your own structures

**1. Install** (see [Installation](#installation) for prerequisites and other setups).

*Linux* (CUDA 12.1 build; a GPU is optional for computing tokens):

```bash
git clone https://github.com/wisskarrou/RNAcoder.git && cd RNAcoder
bash setup_env.sh && conda activate rnacoder
```

*macOS* (CPU build):

```bash
git clone https://github.com/wisskarrou/RNAcoder.git && cd RNAcoder
bash setup_env.sh && conda activate rnacoder
```

**2. Prepare a structure.** The repository ships one example, [`examples/1duh.cif`](examples/1duh.cif) (domain IV of the *E. coli* 4.5S RNA). Put your own mmCIF files in the same folder to encode them too. This step annotates base pairs with FR3D (through rnaglib) and extracts the all-atom neighbourhood of every element.

```python
from pathlib import Path
from rnaglib.prepare_data.main import build_graph_from_cif
from RNAcoder.dataset import ResiduePairDataset

Path("examples/graphs").mkdir(exist_ok=True)
for cif in sorted(Path("examples").glob("*.cif")):
    build_graph_from_cif(cif, dump_dir="examples/graphs", atom_coords_to_store=["all_atom"])

for pair_type in ["residues", "base_pairs", "backbone"]:
    ResiduePairDataset(pair_type=pair_type, rna_dataset_path="examples/graphs",
                       residue_pair_dataset_path=f"examples/datasets/{pair_type}", threshold=5.0)
```

Dataset folders that already exist are reused as they are: delete `examples/graphs/` and `examples/datasets/` before re-running with new structures.

**3. Encode** with the three pretrained encoders shipped in `checkpoints/`.

```bash
for spec in residues/rnacoder_residue_5A_dim32 base_pairs/rnacoder_basepair_5A_dim64 backbone/rnacoder_dinucleotide_5A_dim64; do
  mode=${spec%/*}
  python src/RNAcoder/embed.py --mode $mode --encoder_checkpoint checkpoints/$spec/encoder_best.pt \
      --data_root examples/datasets/$mode --output_dir examples/embeddings
done
```

**4. Use the tokens.** Each file maps an element name to its token.

```python
import torch

residues      = torch.load("examples/embeddings/1duh/residues.pt",   weights_only=True)  # {"1duh.A.32": tensor(32,), ...}
base_pairs    = torch.load("examples/embeddings/1duh/base_pairs.pt", weights_only=True)  # {"1duh.A.32_1duh.A-4-555.74": tensor(64,), ...}
dinucleotides = torch.load("examples/embeddings/1duh/backbone.pt",   weights_only=True)  # {"1duh.A.32_1duh.A.33": tensor(64,), ...}
```

Element names are `<pdbid>.<chain>.<residue number>`. Pairs join two names with `_`, so avoid `_` in mmCIF file names. Base pairs are stored in both directions. Chain copies generated by crystal symmetry appear as `<chain>-<operator>` (e.g. `A-4-555`). A few chain-end residues have no residue or dinucleotide token, because their local frame needs a neighbouring residue.

## Pretrained encoders

| Model | Encodes | Token size | Checkpoint (`checkpoints/…`) | Parameters |
|---|---|---|---|---|
| **RNAcoder-Residue** | one nucleotide | 32 | `residues/rnacoder_residue_5A_dim32/` | 0.89 M |
| **RNAcoder-BasePair** | one base pair (two residues) | 64 | `base_pairs/rnacoder_basepair_5A_dim64/` | 1.33 M |
| **RNAcoder-Dinucleotide** | one dinucleotide (two consecutive residues) | 64 | `backbone/rnacoder_dinucleotide_5A_dim64/` | 1.33 M |

All three are EquiformerV3 encoders over the heavy atoms of the element (atom-graph cutoff 5 Å). Each folder holds `best.pt` (full model and its `model_config`) and `encoder_best.pt` (encoder only, used by `embed.py`); keep them together. To load a full autoencoder (encoder and decoder) in Python:

```python
import torch
from RNAcoder.reconstruct import load_model

model = load_model("checkpoints/base_pairs/rnacoder_basepair_5A_dim64/best.pt", torch.device("cpu"))
z = model.encode(batch["graph"])   # (B, 64); batch from ResiduePairDataset + RNAcoder.dataset._pyg_collate
```

<details>
<summary><b>Shared architecture</b></summary>

`eq_lmax=2`, `eq_mmax=1`, `num_enc_layers=3`, `eq_num_heads=2`, `eq_attn_hidden=32`, `eq_ffn_hidden=64`, `eq_num_radial_basis=64`, `eq_pooling=mean`, residue-type prediction on. The decoder is an MLP that outputs RNATOM37 coordinates, atom types and residue types.

</details>

## Use the tokens in a graph neural network

`src/RNAcoder/GNN/run_one_exp.py` trains GNNs on the benchmark tasks `rna_site`, `rna_prot` (rnaglib) and `rna_ligand` (pocket-level, `data/GNN/rna_ligand/`) with RNAcoder tokens as node and edge features. Encoders are referenced by run name. Tokens are computed on first use and cached under `embeddings/GNN_tasks_<run_name>_all_modifications/`. Pass `--all_modifications`: the data release only ships the GNN-task datasets of that variant, which also covers modified residues without an RNATOM37 entry.

```bash
python src/RNAcoder/GNN/run_one_exp.py \
    --task rna_site --representation 2.75D --layer_type edge_rgcn \
    --residue_encoder rnacoder_residue_5A_dim32 \
    --base_pairs_encoder rnacoder_basepair_5A_dim64 \
    --backbone_encoder rnacoder_dinucleotide_5A_dim64 \
    --use_residue_tokens --use_base_pair_tokens --use_backbone_tokens \
    --residue_tokens_dim 32 --base_pairs_tokens_dim 64 --backbone_tokens_dim 64 \
    --hidden_channels 128 --num_layers 2 --lr 1e-4 --all_modifications --seed 0
```

This needs the task data of the [data release](#data-release). Representations: `2D`, `2.5D`, `2.75D`, `GVP_2.5D`, `GVP_2.75D`. Layer types include `gcn`, `rgcn`, `edge_rgcn`, `rgat`, `edge_rgat`, `rgin`, `edge_rgin`, `gvp`, `rgvp` (see `--help`).

<details>
<summary><b>Annotation-free pairing edges (e.g. for predicted structures)</b></summary>

By default the "paired" relation uses the FR3D base pairs of the graphs. `--base_pair_edge_source distance` uses nucleotide pairs instead: residue pairs in heavy-atom contact, which need no annotation. Pair it with `--all_modifications` (the nucleotide-pair token dataset is built in that variant) and a `--base_pairs_encoder` trained on nucleotide pairs. That encoder is trained with `--mode base_pairs` on the dataset built by `src/RNAcoder/save_dataset_nucleotide_pairs_atomcontact4A.py` (`--dataset_name nucleotide_pairs_dataset_atomcontact4A_autoencoder_splits`). `subsample_nucleotide_pairs.py` can cut it to the size of the base-pair dataset, used through `--pair_subset_file`.

</details>

<details>
<summary><b>Baselines: RiboSphere and BiHiTo residue tokens</b></summary>

Residue tokens from two pretrained all-atom tokenizers, [RiboSphere](https://github.com/Zhangz312/RiboSphere) and [BiHiTo](https://github.com/RuochongZheng/BiHiTo), can replace RNAcoder's residue tokens for comparison. Their checkpoints are downloaded from the Hugging Face Hub. BiHiTo needs a GPU (its Mamba layers run on CUDA only).

```bash
python src/RNAcoder/GNN/build_ribosphere_tokens.py    # -> embeddings/GNN_tasks_ribosphere_backbone_base_vocab4375/
python src/RNAcoder/GNN/build_bihito_tokens.py        # -> embeddings/GNN_tasks_bihito_meanpool/

python src/RNAcoder/GNN/run_one_exp.py --task rna_site --representation 2.5D --layer_type rgcn \
    --residue_encoder ribosphere_backbone_base_vocab4375 --use_residue_tokens --residue_tokens_dim 512
```

Use `--residue_encoder bihito_meanpool --residue_tokens_dim 128` for BiHiTo.

**Pocket-level tokens** (`rna_ligand`). RiboSphere and BiHiTo encode a whole chain, so a residue's token depends on the rest of the molecule. `src/RNAcoder/GNN/build_pocket_level_tokens.py --encoder {ribosphere,bihito}` encodes each binding pocket on its own; use the result with `--task rna_ligand --pocket_level_tokens`. RNAcoder tokens only depend on an element's own atoms, so they are already pocket-level.

</details>

## Installation

### Linux

**Prerequisites:** [Miniconda/Anaconda](https://docs.conda.io/en/latest/miniconda.html), `curl`, a C++ compiler (`g++`, e.g. `sudo apt install build-essential`) and, for GPU use, a CUDA 12.1-compatible driver (≥ 525.60). The CUDA toolkit (`nvcc`) is not needed: all CUDA packages, `mamba-ssm` included, are installed as prebuilt wheels.

```bash
bash setup_env.sh          # CUDA 12.1 (default)
bash setup_env.sh cu118    # CUDA 11.8
bash setup_env.sh cpu      # CPU only (enough to compute tokens; no BiHiTo baseline)
conda activate rnacoder
```

The CUDA builds also install on machines without a GPU (tokens are then computed on the CPU). On a Slurm cluster, activate the environment in job scripts with `source $(conda info --base)/etc/profile.d/conda.sh && conda activate rnacoder`.

### macOS

**Prerequisites:** [Miniconda/Anaconda](https://docs.conda.io/en/latest/miniconda.html) and a C++ compiler (`xcode-select --install`).

```bash
bash setup_env.sh          # CPU only (the only PyTorch build for macOS; enough to compute tokens; no BiHiTo baseline)
conda activate rnacoder
```

### What the script installs

The script creates a conda environment named `rnacoder` (Python 3.11, PyTorch 2.4.1, PyTorch Geometric 2.6.1, e3nn, rnaglib from its `dev` branch, wandb, pymol-open-source, …), builds USalign, installs the dependencies of the RiboSphere/BiHiTo baselines (BiHiTo's `mamba-ssm` only for the Linux CUDA builds) and runs `pip install -e .`.

## Data release

The datasets used to train the encoders and to run the downstream tasks are distributed as a separate archive: [10.5281/zenodo.24714110](https://doi.org/10.5281/zenodo.24714110). It holds one zip per folder of `data/`; extract the ones you need with `unzip <archive>.zip -d data/` from the repository root. The all-atom graphs of every PDB RNA entry (`data/all_atom_graphs_all_rnaglib/`, 36 GB, only needed to rebuild the task datasets with `save_gnn_dataset.py`) are not included: build them with rnaglib (`rnaglib.prepare_data.main.build_graph_from_cif(..., atom_coords_to_store=["all_atom"])`).

| Folder | Content |
|---|---|
| `data/residues_dataset_nr/`, `data/base_pairs_dataset_nr_5A/`, `data/backbone_dataset_nr_5A/` | training sets of the three encoders (non-redundant PDB RNAs, 5 Å) |
| `data/residues_base_frame_dataset_nr_5A/`, `data/backbone_base_frame_dataset_nr_5A/` | extra streams of the `unified_encoder` mode |
| `data/all_atom_graphs_nr_rnaglib/` | rnaglib all-atom graphs of the non-redundant PDB RNAs |
| `data/GNN/rna_site/`, `data/GNN/rna_prot/` | rnaglib task folders (splits, labels) for `rna_site` and `rna_prot` |
| `data/GNN/rna_ligand/` | pocket-level ligand task (one graph per binding pocket) |
| `data/<residues,base_pairs,backbone>_dataset_5A_GNN_tasks_all_modifications/` | RNAcoder datasets of every RNA used by the tasks (used with `run_one_exp.py --all_modifications`) |
| `data/nucleotide_pairs_dataset_5A_GNN_tasks_all_modifications/` | the same for nucleotide pairs |
| `data/ribosome_alignment_base_pairs/` | base pairs of the aligned 5S/16S/23S rRNAs (isostericity-evolution analysis, `--dataset_dir`) |

Every dataset folder holds per-RNA subfolders with one `.pt` bundle per element (atom37 tensors and the atom graph, `<element>_threshold_5.0.pt`), plus `bidict.json` (element name → integer id). They are built from rnaglib all-atom graphs with `ResiduePairDataset`, exactly as in the [Quickstart](#quickstart-tokens-for-your-own-structures). `src/RNAcoder/save_gnn_dataset.py` documents how the task folders and their RNAcoder datasets were built (`save_gnn_dataset_nucleotide_pairs.py` for the nucleotide-pair one).

## Train your own autoencoder

```bash
# Base-pair autoencoder with the reference encoder (uses data/base_pairs_dataset_nr_5A/)
python src/RNAcoder/train.py --mode base_pairs --encoder_type equiformerv3 --latent_dim 64

# Quick check on a small subset, without W&B logging
python src/RNAcoder/train.py --mode residues --encoder_type equiformerv3 --latent_dim 32 --no-wandb --debug

# Resume a crashed run (loads checkpoints/<mode>/<run_name>/latest.pt)
python src/RNAcoder/train.py --mode base_pairs --encoder_type equiformerv3 --run_name my_run --resume
```

Always pass `--encoder_type equiformerv3` to reproduce the pretrained encoders: the default encoder is `transformer`. The datasets come from the [data release](#data-release); other folders can be used with `--data_root` / `--dataset_name`.

<details>
<summary><b>Modes</b></summary>

| `--mode` | Element | Typical use |
|---|---|---|
| `residues` | one nucleotide (RNATOM37 representation) | node features |
| `base_pairs` | two residues forming a base pair | edge features |
| `backbone` | one dinucleotide: two consecutive residues (B35/B53 edge) | edge features |
| `unified_encoder` | one EquiformerV3 encoder trained jointly on the three sources above | node and edge features from a single model |

Each of the first three modes trains an independent autoencoder (`n_residues=1` for residues, `2` for base pairs and dinucleotides). The encoder maps the heavy atoms of the element, connected into an atom graph by a 5 Å cutoff, to a latent vector `z ∈ ℝ^d`; an MLP decoder reconstructs RNATOM37 atom coordinates, atom types and (optionally) residue types from `z`.

</details>

<details>
<summary><b>Encoders</b> (<code>--encoder_type</code>)</summary>

| Encoder | `--encoder_type` | Input | Status |
|---|---|---|---|
| EquiformerV3 | `equiformerv3` | PyG atom graph | **Reference encoder** (pretrained checkpoints) |
| EGNN | `egnn` | PyG atom graph | Supported (Satorras et al. 2021) |
| Transformer | `transformer` | Flat atom sequence with residue-membership encoding; optional SwiGLU FFN | Supported (default) |
| Linear | `linear` | Flattened masked coordinates + atom-type one-hot | Lower-bound baseline |
| PaiNN | `painn` | PyG atom graph | Legacy, no longer maintained |

PaiNN relies on `schnetpack`, whose pins (`numpy>=2`, `sympy<=1.12`) conflict with the rest of the environment; it is only available when `schnetpack` imports successfully.

**EquiformerV3 options:** `--eq_lmax` (2), `--eq_mmax` (1), `--eq_num_heads` (2), `--eq_attn_hidden` (32), `--eq_attn_alpha` (16), `--eq_attn_value` (8), `--eq_ffn_hidden` (64), `--eq_num_radial_basis` (64), `--eq_pooling` (`mean`), `--eq_grad_checkpoint`.

**Transformer options:** `--d_model` (128), `--nhead` (4), `--dim_feedforward` (256), `--num_enc_layers` (3), `--d_atom` (32), `--swiglu` (iso-param: set `--dim_feedforward 171`).

</details>

<details>
<summary><b>Latent bottleneck</b> (<code>--framework</code>)</summary>

| `--framework` | Description |
|---|---|
| `autoencoder` (default) | Deterministic bottleneck |
| `vae` | Diagonal-Gaussian posterior, KL weight `--w_kl` (`--kl_warmup_epochs`) |
| `vq_vae` | Vector quantisation against a learned codebook (`--codebook_size`, `--vq_dim`, `--vq_num_codebooks`, EMA updates) |
| `fsq` | Finite scalar quantisation (`--fsq_levels`) |

```bash
python src/RNAcoder/train.py --mode base_pairs --framework vae --w_kl 1e-5
python src/RNAcoder/train.py --mode base_pairs --framework vq_vae --codebook_size 20 --vq_dim 2
```

The exported embedding keeps dimension `--latent_dim` in all cases.

</details>

<details>
<summary><b>Key arguments</b></summary>

| Argument | Default | Description |
|---|---|---|
| `--mode` | required | `residues`, `base_pairs`, `backbone`, or `unified_encoder` |
| `--encoder_type` | `transformer` | `equiformerv3`, `egnn`, `transformer`, `linear` (`painn`: legacy) |
| `--framework` | `autoencoder` | `autoencoder`, `vae`, `vq_vae`, `fsq` |
| `--latent_dim` | 64 | Latent vector dimensionality |
| `--batch_size` | 32 | Mini-batch size |
| `--lr` | 1e-3 | Initial learning rate (AdamW + `ReduceLROnPlateau`) |
| `--max_epochs` / `--patience` | 100 / 10 | Max epochs / early-stopping patience |
| `--val_split` / `--test_split` | 0.1 / 0.2 | Held-out fractions (or a fixed split via `--splits_file`) |
| `--threshold` | 5.0 | Atom-graph distance cutoff (Å) for graph encoders |
| `--pt_cache` | False | Keep loaded `.pt` bundles in RAM (~25–40 GB) |
| `--weighted_sampling` | True | Stratified quota sampler (see below) |
| `--w_coords` / `--w_atom_type` / `--w_residue_type` | 1.0 / 0.1 / 0.1 | Loss weights |
| `--kabsch` | False | Kabsch-RMSD instead of MSE for the coordinate loss |
| `--predict_residue_types` | True | Residue-type prediction head |
| `--num_workers` | 1 | DataLoader worker processes |
| `--run_name`, `--checkpoint_dir` | –, `checkpoints` | Output location |
| `--wandb_entity`, `--wandb_project` | env default, `RNAcoder` | W&B logging (`--no-wandb` to disable) |

Run `python src/RNAcoder/train.py --help` for the complete list (denoising, focal loss, atom-type input/output variants, unified-encoder streams, …). For speed, use `--pt_cache --num_workers 8 --batch_size 128`; `--timed` prints GPU utilisation and per-step timing after each epoch.

</details>

<details>
<summary><b>Sampler, metrics and checkpoints</b></summary>

**Sampler.** With `--weighted_sampling` (default), training uses a two-phase stratified sampler: (1) all modified residues appear every epoch; (2) per-LW-family quotas, inspired by the subsampling of frequent words in word2vec (Mikolov et al., 2013), keep large families (cWW: ~500K samples) from drowning out rare ones (cHH: ~1K samples).

**Metrics.** Computed on the validation set at the end of each epoch (select with `--metrics`, default: all): `rmsd`, per-class and per-modification-status coordinate RMSD (Å), and `loss_breakdown`, per-class coordinate, atom-type and residue-type losses.

**Checkpoints.** Written to `<checkpoint_dir>/<mode>/<run_name>/`: `best.pt` (full training state and `model_config`, written when validation loss improves), `encoder_best.pt` (encoder and bottleneck only, used by `embed.py`), `latest.pt` (last epoch, used by `--resume`), `splits.txt` and `split_metrics.json` (split and final per-split metrics).

</details>

## Reproduce the analyses

<details>
<summary><b>Latent-space analyses and reconstructions</b></summary>

`latent_space_analysis/` holds the analyses of the token spaces: static and interactive UMAPs (`visualize_latent_space.py`, `visualize_latent_space_interactive.py`, which produced the [online explorers](https://wisskarrou.github.io/RNAcoder-site/), with the PDB → RNA-type map of `build_pdb_rna_type_mapping.py`) and the isostericity analyses of base-pair tokens (`isostericity/`, with the 5S/16S/23S rRNA alignments). `src/RNAcoder/reconstruct_complete.py` runs reconstructions, embeddings, RMSD scoring and these plots in one pass; `reconstruct.py`, `pairs_to_cif.py` and `score_reconstructions.py` do each step separately (reconstructions are written as mmCIF files with the prediction in chains A/B and the input in chains C/D).

</details>

<details>
<summary><b>Project structure</b></summary>

```
RNAcoder/
├── examples/1duh.cif                # Example structure for the Quickstart
├── checkpoints/<mode>/<run_name>/   # Pretrained autoencoders
├── setup_env.sh, environment.yml    # Environment setup
├── latent_space_analysis/           # UMAP and isostericity analyses of the tokens
├── build_nucleotide_pair_sample_classes.py, analyze_nucleotide_pair_clustering.py   # Classes of unannotated nucleotide pairs (sampler)
└── src/RNAcoder/
    ├── train.py                     # Autoencoder training
    ├── embed.py                     # Token computation
    ├── reconstruct.py               # load_model + reconstructions
    ├── reconstruct_complete.py      # Reconstructions + embeddings + RMSD + plots in one pass
    ├── score_reconstructions.py     # Per-sample RMSD of saved reconstructions (CSV)
    ├── pairs_to_cif.py              # Reconstructions -> mmCIF (e.g. for PyMOL)
    ├── save_gnn_dataset.py          # GNN-task folders and token datasets
    ├── save_dataset_nucleotide_pairs*.py, save_gnn_dataset_nucleotide_pairs.py   # Nucleotide-pair (annotation-free) datasets
    ├── subsample_nucleotide_pairs.py   # Size-matched subset of a nucleotide-pair dataset
    ├── constants/                   # RNATOM37, atom/residue vocabularies, LW families, encoder lists
    ├── dataset/                     # ResiduePairDataset, samplers, splits, data loaders
    ├── models/                      # Autoencoder, bottlenecks, decoder, encoders
    ├── losses/, metrics/, training/ # Reconstruction loss, metrics, trainer and callbacks
    ├── evaluation/                  # Token encoding for GNN tasks, decoding latents to CIF, UMAP, isostericity
    ├── GNN/                         # Downstream GNN tasks (run_one_exp.py, task models, graph representations,
    │                                #   RiboSphere/BiHiTo baselines: ribosphere/, bihito/, build_*_tokens.py)
    └── utils/                       # Frames, atom37 tensors, .pt bundles (atom graphs), EquiformerV3 code
```

Code style: `ruff check src/` and `ruff format src/`.

</details>

## Citation

If you use RNAcoder, please cite our [preprint](https://arxiv.org/abs/2612.07777):

```bibtex
@misc{karroucha2026rnacoder,
  title         = {{RNAcoder}: Tokenizing {RNA} Structure with Local All-Atom Autoencoders},
  author        = {Karroucha, Wissam and Mallet, Vincent},
  year          = {2026},
  eprint        = {2612.07777},
  archivePrefix = {arXiv},
  primaryClass  = {q-bio.BM},
  url           = {https://arxiv.org/abs/2612.07777}
}
```

GitHub's "Cite this repository" button uses [`CITATION.cff`](CITATION.cff).

## License

MIT License. See [`LICENSE`](LICENSE).
