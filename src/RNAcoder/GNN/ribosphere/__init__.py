"""RiboSphere model code, vendored from github.com/Zhangz312/RiboSphere
(Apache License 2.0, see LICENSE in this directory) for use as an alternative
per-nucleotide embedding source in build_ribosphere_tokens.py (the RiboSphere
baseline of the downstream GNN tasks).

Only the encoder-side model definition (RiboSphere.encode) is used here --
RiboSphere's own dataset-loading utilities (biotite/PDB-based) are not
vendored since build_ribosphere_tokens.py sources atom coordinates from
RNAcoder's own atom37 tensors instead. attention.py's flex_attention import
was made lazy (see that file) so this package stays importable under the
torch<2.5 pinned in this project's conda env; every shipped RiboSphere config
uses attention_backend="sdpa", so this is a no-op behaviourally.
"""

from .model import RiboSphere, RiboSphereConfig

__all__ = ["RiboSphere", "RiboSphereConfig"]
