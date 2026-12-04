# fairchem – minimal extraction for RNAcoder

Extracted from: https://github.com/atomicarchitects/equiformer_v3/tree/main/src/fairchem
License: MIT (Meta, Inc. and affiliates)

## What's included

Only the three symbols you need, plus all their transitive dependencies:

| Symbol | Source file |
|---|---|
| `registry` | `fairchem/core/common/registry.py` |
| `conditional_grad` | `fairchem/core/common/utils.py` |
| `GraphModelMixin` | `fairchem/core/models/base.py` |

### Dependency chain

```
fairchem/core/models/base.py
  └── GraphModelMixin, GraphData
      ├── fairchem/core/common/utils.py
      │     ├── conditional_grad
      │     ├── get_pbc_distances
      │     ├── radius_graph_pbc
      │     │     └── get_max_neighbors_mask
      │     │           └── sum_partitions, get_counts
      │     └── compute_neighbors
      │           └── sum_partitions, get_counts
      └── fairchem/core/common/registry.py
            └── registry  (singleton Registry instance)
```

Everything in `utils.py` and `registry.py` is self-contained (no other
fairchem imports).  `base.py` imports only from these two files plus
standard PyTorch / PyG packages.

## Drop-in location

Place this folder at:

```
RNAcoder/utils/fairchem/
```

So your imports become:

```python
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'utils'))

from fairchem.core.common.registry import registry
from fairchem.core.common.utils import conditional_grad
from fairchem.core.models.base import GraphModelMixin
```

Or, if `RNAcoder/utils/` is already on `sys.path`, just:

```python
from fairchem.core.common.registry import registry
from fairchem.core.common.utils import conditional_grad
from fairchem.core.models.base import GraphModelMixin
```

## External dependencies required

These must be installed in your environment (pip / conda):

```
torch            # PyTorch
torch_geometric  # PyG  (torch-geometric)
torch_scatter    # only needed if you call radius_graph_pbc / generate_graph
numpy
```

`conditional_grad` and `registry` have **no** external dependencies beyond
the Python standard library and `torch`.  `GraphModelMixin.generate_graph`
additionally needs `torch_geometric` and `torch_scatter`.

## What was intentionally left out

- `HydraModel`, `HeadInterface`, `BackboneInterface` – not requested
- `load_model_and_weights_from_checkpoint` – pulls in `ScaleFactor` which
  requires more of the fairchem codebase; not needed for your three symbols
- All trainer / dataset / logger code
