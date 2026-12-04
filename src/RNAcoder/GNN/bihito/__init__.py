"""BiHiTo encoder code, vendored from github.com/RuochongZheng/BiHiTo
(MIT License, see LICENSE in this directory) for use as an alternative per-atom embedding
source in build_bihito_tokens.py.

Only the encoder-side model definition (BiHiTo.encode) is used here -- BiHiTo's own
dataset-loading utilities (Bio.PDB/MMCIF-based) are not vendored since build_bihito_tokens.py
sources atom coordinates from RNAcoder's own atom37 tensors instead.
"""

from .model import BiHiTo, default_config

__all__ = ["BiHiTo", "default_config"]
