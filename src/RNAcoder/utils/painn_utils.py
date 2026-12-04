from typing import Dict

import torch
import torch.nn as nn

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Callable, Union

# schnetpack is only needed by ElectronicEmbedding and pairwise_distances (NuclearEmbedding
# doesn't touch it) -- deferred like this so that importing this module (and everything that
# transitively imports it, e.g. RNAcoder.utils/RNAcoder.dataset) doesn't hard-fail just because
# schnetpack is broken/incompatible with the installed torch version in a given environment.
# Only actually using PaiNN (--encoder_type painn) requires schnetpack to work.
try:
    import schnetpack.properties as properties
    from schnetpack.nn.activations import shifted_softplus
    from schnetpack.nn.blocks import ResidualMLP
    _SCHNETPACK_IMPORT_ERROR = None
except ImportError as _e:
    properties = None
    shifted_softplus = None
    ResidualMLP = None
    _SCHNETPACK_IMPORT_ERROR = _e


__all__ = ["NuclearEmbedding", "ElectronicEmbedding"]


"""
The usage of the electron configuration is to provide a shorthand descriptor. This descriptor encode
information about the groundstate information of an atom, the nuclear charge and the number of electrons in the 
valence shell.
The table is read as follows:
The specific descriptor e.g for Oxygen would be: Z = 8, ground-state configuration [1s 2s 2p4] and valence shell vs = 2, vp = 4

Background:
Electrons are arranged around an atom's nucleus in energy levels (shells ranging from K,L,M ..., holding 2n^2 electrons)., 
[K : 2, L : 8, M : 18, N : 32, O : 50, P: 72 ]
and these shells contain subshells designated as 
s: (sharp, orbital angular momentum 0), 
p (principal, orbital angular momentum 1), 
d: (diffuse,orbital angular momentum 2), 
f (fundamental, orbital angular momentum 3).

The arrangement follows the Pauli Exclusion Principle and Hund's Rule ensuring the Aufbau Principle.
This provides the basis for the periodic table's structure and the periodicity of the elements' chemical behavior.

When invoking the complex nuclear embedding method a linear mapping 
from the electron configuration descriptor to a (num_features)-dimensional vector will be learned
Applying the complex nuclear embedding encourages to capture similiarities between different elements based on the electron configuration
This is justified by the fact that the chemistry of an element is mainly dominated by the valence shell.
E.g Bromine and Chlorine tend both to form -1 ions (uptake of one electron for fullfilling the ocette rule)
(Indicated by the same pattern in the electron configuration)


"""

# fmt: off
# up until Z = 100; vs = valence s, vp = valence p, vd = valence d, vf = valence f. 
# electron configuration follows the Aufbauprinzip. Exceptions are in the Lanthanides and Actinides (5f and 6d subshells are energetically very close).
# Modification wrt PaiNN initial implementation: added a row for Mg2+ ion
electron_config = np.array([            
  #  Z 1s 2s 2p 3s 3p    vs vp  
  [  0, 0, 0, 0, 0, 0,   0, 0], # n
  [  1, 1, 0, 0, 0, 0,   1, 0], # H
  [  2, 2, 0, 0, 0, 0,   2, 0], # He
  [  3, 2, 1, 0, 0, 0,   1, 0], # Li
  [  4, 2, 2, 0, 0, 0,   2, 0], # Be
  [  5, 2, 2, 1, 0, 0,   2, 1], # B
  [  6, 2, 2, 2, 0, 0,   2, 2], # C
  [  7, 2, 2, 3, 0, 0,   2, 3], # N
  [  8, 2, 2, 4, 0, 0,   2, 4], # O
  [  9, 2, 2, 5, 0, 0,   2, 5], # F
  [ 10, 2, 2, 6, 0, 0,   2, 6], # Ne
  [ 11, 2, 2, 6, 1, 0,   1, 0], # Na
  [ 12, 2, 2, 6, 2, 0,   2, 0], # Mg
  [ 13, 2, 2, 6, 2, 1,   2, 1], # Al
  [ 14, 2, 2, 6, 2, 2,   2, 2], # Si
  [ 15, 2, 2, 6, 2, 3,   2, 3], # P
  [ 16, 2, 2, 6, 2, 4,   2, 4], # S
  [ 12, 2, 2, 6, 0, 0,   2, 6], # Mg2+
            
], dtype=np.float32)            
# fmt: on
# normalize entries (between 0.0 and 1.0)
# normalization just for numerical reasons
electron_config = electron_config / np.max(electron_config, axis=0)


class NuclearEmbedding(nn.Module):
    """
    Embedding which maps scalar nuclear charges Z to vectors in a
    (num_features)-dimensional feature space. The embedding consists of a freely
    learnable parameter matrix [Zmax, num_features] and a learned linear mapping
    from the electron configuration to a (num_features)-dimensional vector. The
    latter part encourages alchemically meaningful representations without
    restricting the expressivity of learned embeddings.
    Using complexe nuclear embedding can have negative impact on the model
    performance, when spin charge embedding is activated
    Negative performance in regard of the duration until the model converges.
    The model will converge to a lower value, but the duration is longer.
    """

    def __init__(self, max_z: int, num_features: int, zero_init: bool = True):
        """
        Args:
        num_features: Dimensions of feature space.
        Zmax: Maximum nuclear charge of atoms. The default is 100, so all
            elements up to Fermium (Fm) (Z=100) are supported.
            Can be kept at the default value (has minimal memory impact).
        zero_init: If True, initialize the embedding with zeros. Otherwise, use
            uniform initialization.
        """
        super(NuclearEmbedding, self).__init__()
        self.num_features = num_features
        self.register_buffer("electron_config", torch.tensor(electron_config))
        self.register_parameter(
            "element_embedding", nn.Parameter(torch.Tensor(max_z, self.num_features))
        )
        self.register_buffer(
            "embedding", torch.Tensor(max_z, self.num_features), persistent=False
        )
        self.config_linear = nn.Linear(
            self.electron_config.size(1), self.num_features, bias=False
        )
        self.reset_parameters(zero_init)

    def reset_parameters(self, zero_init: bool = True) -> None:
        """Initialize parameters."""
        if zero_init:
            nn.init.zeros_(self.element_embedding)
            nn.init.zeros_(self.config_linear.weight)
        else:
            nn.init.uniform_(self.element_embedding, -math.sqrt(3), math.sqrt(3))
            nn.init.orthogonal_(self.config_linear.weight)

    def train(self, mode: bool = True) -> None:
        """Switch between training and evaluation mode."""
        super(NuclearEmbedding, self).train(mode=mode)
        if not self.training:
            with torch.no_grad():
                self.embedding = self.element_embedding + self.config_linear(
                    self.electron_config
                )

    def forward(self, particle_indices: torch.Tensor) -> torch.Tensor:
        """
        Assign corresponding embeddings to nuclear charges.

        Args:
            atomic_numbers: nuclear charges

        Returns:
            Embeddings of all atoms.

        """
        if self.training:  # during training, the embedding needs to be recomputed
            self.embedding = self.element_embedding + self.config_linear(
                self.electron_config
            )
        if self.embedding.device.type == "cpu":  # indexing is faster on CPUs
            return self.embedding[particle_indices]
        else:  # gathering is faster on GPUs
            return torch.gather(
                self.embedding,
                0,
                particle_indices.view(-1, 1).expand(-1, self.num_features),
            )


class ElectronicEmbedding(nn.Module):
    """
    Single Head self attention like block for updating atomic features through nonlocal interactions with the
    electrons.
    The embeddings are used to map the total molecular charge or molecular spin to a feature vector.
    Since those properties are not localized on a specific atom they have to be delocalized over the whole molecule.
    The delocalization is achieved by using a self attention like mechanism.
    """

    def __init__(
        self,
        property_key: str,
        num_features: int,
        is_charged: bool,
        num_residual: int = 1,
        activation: Union[Callable, nn.Module] = shifted_softplus,
        epsilon: float = 1e-8,
    ):
        """
        Args:
            property_key: key of electronic property in the spk 'inputs' dictionary
            num_features: Dimensions of feature space aka the number of features to describe atomic environments.
                This determines the size of each embedding vector
            num_residual: Number of residual blocks applied to atomic features
            activation: activation function.
            is_charged: True corresponds to building embedding for molecular charge and
                separate weights are used for positive and negative charges.
                False corresponds to building embedding for spin values,
                no seperate weights are used
            epsilon: numerical stability parameter
        """
        if _SCHNETPACK_IMPORT_ERROR is not None:
            raise ImportError(
                "ElectronicEmbedding requires schnetpack, which failed to import: "
                f"{_SCHNETPACK_IMPORT_ERROR}"
            )
        super(ElectronicEmbedding, self).__init__()
        self.property_key = property_key
        self.is_charged = is_charged
        self.linear_q = nn.Linear(num_features, num_features)
        if is_charged:  # charges are duplicated to use separate weights for +/-
            self.linear_k = nn.Linear(2, num_features, bias=False)
            self.linear_v = nn.Linear(2, num_features, bias=False)
        else:
            self.linear_k = nn.Linear(1, num_features, bias=False)
            self.linear_v = nn.Linear(1, num_features, bias=False)
        self.resblock = ResidualMLP(
            num_features,
            num_residual,
            activation=activation,
            zero_init=True,
            bias=False,
        )
        self.epsilon = epsilon
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize parameters."""
        nn.init.orthogonal_(self.linear_k.weight)
        nn.init.orthogonal_(self.linear_v.weight)
        nn.init.orthogonal_(self.linear_q.weight)
        nn.init.zeros_(self.linear_q.bias)

    def forward(
        self,
        input_embedding,
        inputs,
    ) -> torch.Tensor:
        """
        Evaluate interaction block.

        Args:
            input_embedding: embedding of nuclear charges (and other electronic embeddings)
            inputs: spk style input dictionary

        """

        num_batch = len(inputs[properties.idx])
        idx_m = inputs[properties.idx_m]
        electronic_feature = inputs[self.property_key]

        # queries (Batchsize x N_atoms, n_atom_basis)
        q = self.linear_q(input_embedding)

        # to account for negative and positive charge
        if self.is_charged:
            e = F.relu(torch.stack([electronic_feature, -electronic_feature], dim=-1))
        # +/- spin is the same => abs
        else:
            e = torch.abs(electronic_feature).unsqueeze(-1)
        enorm = torch.maximum(e, torch.ones_like(e))

        # keys (Batchsize x N_atoms, n_atom_basis), the idx_m ensures that the key is the same for all atoms belonging to the same graph
        k = self.linear_k(e / enorm)[idx_m]

        # values (Batchsize x N_atoms, n_atom_basis) the idx_m ensures that the value is the same for all atoms belonging to the same graph
        v = self.linear_v(e)[idx_m]

        # unnormalized, scaled attention weights, obtained by dot product of queries and keys (are logits)
        # scaling by square root of attention dimension
        weights = torch.sum(k * q, dim=-1) / k.shape[-1] ** 0.5

        # probability distribution of scaled unnormalized attention weights, by applying softmax function
        a = nn.functional.softmax(
            weights, dim=0
        )  # nn.functional.softplus(weights) seems to function to but softmax might be more stable
        # normalization factor for every molecular graph, by adding up attention weights of every atom in the graph
        anorm = a.new_zeros(num_batch).index_add_(0, idx_m, a)
        # make tensor filled with anorm value at the position of the corresponding molecular graph,
        # indexing faster on CPU, gather faster on GPU
        if a.device.type == "cpu":
            anorm = anorm[idx_m]
        else:
            anorm = torch.gather(anorm, 0, idx_m)
        # return probability distribution of scaled normalized attention weights, eps is added for numerical stability (sum / batchsize equals 1)
        return self.resblock((a / (anorm + self.epsilon)).unsqueeze(-1) * v)

def pairwise_distances(inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """
    Compute pair-wise distances from indices provided by a neighbor list transform.
    """
    if _SCHNETPACK_IMPORT_ERROR is not None:
        raise ImportError(
            f"pairwise_distances requires schnetpack, which failed to import: {_SCHNETPACK_IMPORT_ERROR}"
        )
    R = inputs[properties.R]
    idx_i = inputs[properties.idx_i]
    idx_j = inputs[properties.idx_j]

    # To avoid error in Windows OS
    idx_i = idx_i.long()
    idx_j = idx_j.long()

    Rij = R[idx_j] - R[idx_i]
    inputs[properties.Rij] = Rij
    return inputs
