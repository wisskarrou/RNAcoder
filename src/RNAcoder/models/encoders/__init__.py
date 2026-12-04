# painn_encoder.py depends on schnetpack throughout (unlike the other encoders here); deferred
# like this so that this package (imported unconditionally by RNAcoder.models.autoencoder, and
# transitively by e.g. RNAcoder.reconstruct) doesn't hard-fail just because schnetpack is
# broken/incompatible with the installed torch version in a given environment. Only actually
# using PaiNN (--encoder_type painn) requires schnetpack to work -- see the guard in
# RNAcoder.models.autoencoder.Autoencoder.__init__.
try:
    from .painn_encoder import PaiNNEncoder
except ImportError:
    PaiNNEncoder = None
from .transformer import TransformerEncoder
from .egnn_encoder import EGNNEncoder
from .transformer_input import TransformerInput
from .equiformer_encoder import EquiformerV3Encoder
from .linear_encoder import LinearEncoder