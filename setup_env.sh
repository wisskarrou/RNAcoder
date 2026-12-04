#!/usr/bin/env bash
# Creates the 'rnacoder' conda environment with all dependencies.
# Usage:
#   Linux:
#     bash setup_env.sh           # CUDA 12.1 (default)
#     bash setup_env.sh cu118     # CUDA 11.8
#     bash setup_env.sh cpu       # CPU-only
#   macOS:
#     bash setup_env.sh           # CPU-only (the only build PyTorch ships for macOS)

set -euo pipefail

if [[ "$(uname)" == "Darwin" ]]; then
    # ── macOS ────────────────────────────────────────────────────────────────
    # PyTorch ships no CUDA builds for macOS: the CPU build is the only option there.
    PLATFORM="macOS"
    CUDA_TAG="${1:-cpu}"
    if [[ "$CUDA_TAG" != "cpu" ]]; then
        echo "CUDA is not available on macOS: run 'bash setup_env.sh' (CPU build)." >&2
        exit 1
    fi
else
    # ── Linux ────────────────────────────────────────────────────────────────
    PLATFORM="Linux"
    CUDA_TAG="${1:-cu121}"
fi
TORCH_VERSION="2.4.1"
ENV_NAME="rnacoder"

# Resolve torch index URL
if [[ "$CUDA_TAG" == "cpu" ]]; then
    TORCH_INDEX="https://download.pytorch.org/whl/cpu"
else
    TORCH_INDEX="https://download.pytorch.org/whl/${CUDA_TAG}"
fi

echo "========================================"
echo " RNAcoder environment setup"
echo " Platform  : ${PLATFORM}"
echo " CUDA tag  : ${CUDA_TAG}"
echo " PyTorch   : ${TORCH_VERSION}"
echo " Env name  : ${ENV_NAME}"
echo "========================================"

# ── 1. Create conda environment ──────────────────────────────────────────────
# Includes pymol-open-source=3.1.0 (conda-forge, py311) for headless CIF rendering.
echo "[1/7] Creating conda environment from environment.yml ..."
conda env create --name "$ENV_NAME" --file environment.yml --yes

# Activate inside the script
# shellcheck source=/dev/null
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

# ── 2. PyTorch ───────────────────────────────────────────────────────────────
echo "[2/7] Installing PyTorch ${TORCH_VERSION} (${CUDA_TAG}) ..."
pip install "torch==${TORCH_VERSION}" --index-url "$TORCH_INDEX"
pip install "torchdata==0.11.0"

if [[ "$PLATFORM" == "Linux" && "$CUDA_TAG" == "cpu" ]]; then
    # ── Linux + CPU only ─────────────────────────────────────────────────────
    # The CPU torch wheel's RUNPATH does not include the env's lib/, so
    # `import torch` loads the system libstdc++ when torch is imported before
    # numpy. On distributions with GCC < 11 (e.g. Ubuntu 20.04, GLIBCXX <= 3.4.28)
    # conda-forge numpy then fails with "GLIBCXX_3.4.29 not found". (The CUDA
    # wheels resolve libstdc++ from the env and are not affected.) Put the env's
    # lib/ first on LD_LIBRARY_PATH while the env is active.
    mkdir -p "$CONDA_PREFIX/etc/conda/activate.d" "$CONDA_PREFIX/etc/conda/deactivate.d"
    cat > "$CONDA_PREFIX/etc/conda/activate.d/rnacoder_libstdcxx.sh" <<'EOF'
export RNACODER_OLD_LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
EOF
    cat > "$CONDA_PREFIX/etc/conda/deactivate.d/rnacoder_libstdcxx.sh" <<'EOF'
if [ -n "${RNACODER_OLD_LD_LIBRARY_PATH:-}" ]; then
    export LD_LIBRARY_PATH="${RNACODER_OLD_LD_LIBRARY_PATH}"
else
    unset LD_LIBRARY_PATH
fi
unset RNACODER_OLD_LD_LIBRARY_PATH
EOF
    # Re-activate so the rest of this script runs with the hook applied.
    conda deactivate && conda activate "$ENV_NAME"
fi

# ── 3. PyTorch Geometric + CUDA extensions ───────────────────────────────────
echo "[3/7] Installing PyTorch Geometric 2.6.1 + scatter/sparse/cluster ..."
pip install "torch-geometric==2.6.1"

if [[ "$CUDA_TAG" != "cpu" ]]; then
    PYG_FIND="https://data.pyg.org/whl/torch-${TORCH_VERSION}+${CUDA_TAG}.html"
else
    PYG_FIND="https://data.pyg.org/whl/torch-${TORCH_VERSION}+cpu.html"
fi
pip install torch_scatter torch_sparse torch_cluster --find-links "$PYG_FIND"

# ── 4. Equivariant layers ─────────────────────────────────────────────────────
echo "[4/7] Installing e3nn, schnetpack, nequip ..."
pip install "e3nn==0.5.9"
pip install "schnetpack==2.1.1"
pip install "nequip==0.16.2"

# schnetpack pulls in tensorboard unpinned. wandb (installed below) caps
# protobuf<6, but tensorboard>=2.21.0 ships _pb2.py gencode requiring
# protobuf>=6.31.1 at import time -- an unsatisfiable combination pip's
# resolver doesn't catch (tensorboard's declared metadata doesn't reflect its
# gencode requirement), causing `from torch.utils.tensorboard import
# SummaryWriter` to fail with google.protobuf.runtime_version.VersionError.
# Pin to the last version built against the older gencode.
pip install "tensorboard<2.21"

# ── 5. RNA / experiment utilities ────────────────────────────────────────────
echo "[5/7] Installing rnaglib, wandb, pynvml, umap-learn and the baselines' dependencies ..."
pip install git+https://github.com/cgoliver/fr3d-python.git
pip install git+https://github.com/ViennaRNA/forgi.git
# RNAcoder's GVP support (RNAcoder.utils.rnacoder_gvp_graph) imports
# tuple_cat/tuple_sum/normed_vec/rbf_expansion/fix_buggy_edges from
# rnaglib.algorithms. Those were only added to rnaglib's dev branch (commit
# 7212fd72) and have not been published to PyPI (latest release is still
# 3.4.11, cut before that commit), so install straight from the dev branch
# instead of from PyPI.
pip install "git+https://github.com/cgoliver/rnaglib.git@dev"
pip install "wandb==0.18.7"
pip install "pynvml==12.0.0"
pip install "umap-learn>=0.5.7"
# RiboSphere / BiHiTo baselines (src/RNAcoder/GNN/{ribosphere,bihito}, build_*_tokens.py):
# model code needs einops, checkpoints are downloaded from the Hugging Face Hub.
pip install "einops==0.8.2" "safetensors==0.8.0" "huggingface_hub==0.36.2"
# BiHiTo's bidirectional-Mamba encoder needs mamba-ssm, which only builds against CUDA
# (no CPU-only install, so never on macOS; the BiHiTo baseline is then unavailable).
if [[ "$CUDA_TAG" != "cpu" ]]; then
    # ── Linux + CUDA only ────────────────────────────────────────────────────
    # mamba-ssm pulls in transformers unpinned; transformers>=5 drops the
    # generation classes mamba_ssm imports and needs torch>=2.6, and it would
    # also upgrade huggingface_hub past the pin above. Pin the compatible pair.
    pip install "transformers==4.44.2" "huggingface_hub==0.36.2"
    # mamba-ssm's setup.py crashes (NameError: bare_metal_version) when nvcc is
    # not on PATH, before it reaches the step that downloads its prebuilt CUDA
    # wheel. Without a CUDA toolkit, skip the local build check: the prebuilt
    # wheel matching torch/CUDA/Python is downloaded as usual.
    if ! command -v nvcc >/dev/null 2>&1; then
        export MAMBA_SKIP_CUDA_BUILD=TRUE
    fi
    # --no-cache-dir: pip caches the fetched wheel as mamba_ssm-2.2.4-py3-none-any,
    # without the CUDA version in its name, and would reuse a CUDA 12 wheel when
    # a cu118 env is created after a cu121 one on the same machine.
    pip install "mamba-ssm==2.2.4" --no-build-isolation --no-cache-dir
fi

# ── 6. USalign (required by rnaglib for structure-similarity splitting) ──────
# Built from source (rather than via a conda/bioconda package) so the binary
# matches exactly what rnaglib's docs reference: zhanggroup.org's USalign.cpp
# compiled with these flags.
echo "[6/7] Building USalign from source ..."
# curl and c++ exist on both platforms (macOS: Xcode Command Line Tools;
# Linux: g++ is c++). /usr/lib64 only exists on some Linux distributions
# (RHEL/CentOS/Fedora), where the linker is pointed at it explicitly.
USALIGN_LIBFLAGS=""
if [[ "$PLATFORM" == "Linux" && -d /usr/lib64 ]]; then
    USALIGN_LIBFLAGS="-L/usr/lib64 -B/usr/lib64"
fi
USALIGN_TMPDIR=$(mktemp -d)
( cd "$USALIGN_TMPDIR" \
  && curl -fsSLO https://zhanggroup.org/US-align/bin/module/USalign.cpp \
  && c++ -O3 -ffast-math -o USalign USalign.cpp $USALIGN_LIBFLAGS \
  && chmod u+x ./USalign \
  && cp USalign "$CONDA_PREFIX/bin/USalign" )
rm -rf "$USALIGN_TMPDIR"

# ── 7. RNAcoder in editable mode ─────────────────────────────────────────────
echo "[7/7] Installing RNAcoder in editable mode ..."
pip install -e .

echo ""
echo "========================================"
echo " Setup complete!"
echo " Activate with:  conda activate ${ENV_NAME}"
echo "========================================"
