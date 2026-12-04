"""Encoder-only BiHiTo wrapper and checkpoint loader.

BiHiTo (github.com/RuochongZheng/BiHiTo, MIT License; paper: "BiHiTo: Biomolecular
Hierarchy-inspired Tokenization", AAAI 2026) is an all-atom structural tokenizer built on the
same bidirectional-Mamba backbone as Bio2Token, but with a 5-level
hierarchical FSQ quantizer (level 0: single global point, level 1: sparse backbone sample,
level 2: full cref/backbone-reference atoms, level 3: full backbone, level 4: all atoms) whose
five per-level embeddings are linearly mixed (`mix_levels`) back into one 128-d per-atom
embedding. This module vendors only the encoder + quantizer (encoder.py/mamba.py/fsq.py/
hierarchical_gate_fusion.py in this directory) -- the decoder and losses are not needed since
build_bihito_tokens.py only reads out that mixed "encoding" (the same thing upstream's
scripts/test_pdb.py saves as `encoding` in outputs.json), which it then mean-pools per
residue.

Config values below (d_model=128, n_layer=4, bidirectional Mamba, FSQ levels
[[4,4,4],[4,4,4,4],[4,4,4,4],[4,4,4,4,4],[4,4,4,4,4,4]]) match upstream's own
configs/model.yaml defaults, verified directly against the released BiHiTo.pt checkpoint's
state_dict tensor shapes (encoder.encoder.layers.*.mixer.* d_model=128;
quantizer.project_in_levels.{0..4} output dims 3,4,4,5,6; quantizer.mix_levels
Linear(640, 128)).

Unlike Bio2Token's encoder, this one also needs, per atom, whether it is the residue's
"reference" atom (C3', BiHiTo's RNA analogue of a protein's C-alpha) and whether it is any
backbone atom -- see encode()'s cref_mask/bb_mask args, built by build_bihito_tokens.py from
the same backbone/sidechain atom split Bio2Token uses.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor, nn

from .encoder import Encoder, EncoderConfig

_HF_REPO_ID = "wuming251/BiHiTo"
_HF_FILENAME = "BiHiTo.pt"
_CACHE_SUBDIR = "bihito"


def default_config() -> EncoderConfig:
    """EncoderConfig matching upstream configs/model.yaml's `model.encoder` block."""
    config = EncoderConfig(encoder_type="mamba", use_quantizer=True, quantizer_type="fsq")
    config.encoder.mamba.d_input = 3
    config.encoder.mamba.d_output = 128
    config.encoder.mamba.d_model = 128
    config.encoder.mamba.n_layer = 4
    config.encoder.mamba.bidirectional = True
    config.quantizer.fsq.levels = [[4, 4, 4], [4, 4, 4, 4], [4, 4, 4, 4], [4, 4, 4, 4, 4], [4, 4, 4, 4, 4, 4]]
    config.quantizer.fsq.num_codebooks = 1
    config.quantizer.fsq.d_input = 128
    return config


def _download_checkpoint(cache_dir: str | Path | None) -> Path:
    from huggingface_hub import hf_hub_download

    cache_dir = Path(cache_dir) if cache_dir is not None else Path.home() / ".cache" / "rnacoder_baselines"
    target_dir = cache_dir / _CACHE_SUBDIR
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"[bihito] Downloading {_HF_REPO_ID}/{_HF_FILENAME} to {target_dir} ...")
    return Path(hf_hub_download(repo_id=_HF_REPO_ID, filename=_HF_FILENAME, local_dir=target_dir))


class BiHiTo(nn.Module):
    """Encoder-only BiHiTo: 4-layer bidirectional Mamba (d_model=128) + 5-level hierarchical
    FSQ quantizer, linearly mixed back to a single 128-d per-atom embedding."""

    embedding_dim = 128

    def __init__(self, config: EncoderConfig | None = None) -> None:
        super().__init__()
        self.encoder = Encoder(config or default_config())

    @classmethod
    def from_pretrained(
        cls,
        checkpoint_path: str | Path | None = None,
        *,
        cache_dir: str | Path | None = None,
    ) -> "BiHiTo":
        """Load the released BiHiTo checkpoint from a local path, or download it from
        huggingface.co/wuming251/BiHiTo (and cache it under *cache_dir*, default
        ~/.cache/rnacoder_baselines/bihito/) if *checkpoint_path* is None. Requires
        huggingface_hub for the download path only."""
        resolved_path = Path(checkpoint_path) if checkpoint_path is not None else _download_checkpoint(cache_dir)
        raw_state_dict = torch.load(resolved_path, map_location="cpu", weights_only=False)["state_dict"]
        # Checkpoint keys are "model.encoder.<...>" (see Autoencoder in the upstream repo,
        # which nests this package's Encoder under self.encoder) -- strip that prefix and drop
        # every "model.decoder.*" key, since only the encoder is instantiated here.
        prefix = "model.encoder."
        encoder_state_dict = {k[len(prefix):]: v for k, v in raw_state_dict.items() if k.startswith(prefix)}
        model = cls()
        model.encoder.load_state_dict(encoder_state_dict, strict=True)
        model.eval()
        return model

    @torch.no_grad()
    def encode(self, structure: Tensor, cref_mask: Tensor, bb_mask: Tensor) -> Tensor:
        """*structure*: (B, N_atoms, 3) flat atom coordinates (residues concatenated in chain
        order, backbone-then-sidechain order per residue -- see build_bihito_tokens.py).
        *cref_mask*/*bb_mask*: (B, N_atoms) bool, True where an atom is the residue's
        reference atom (C3') / any backbone atom (including C3') respectively -- BiHiTo's
        hierarchical quantizer levels are built from these. Returns (B, N_atoms, 128), the
        continuous per-atom embedding after the 5-level FSQ quantizer + mix_levels, matching
        what upstream calls "encoding"."""
        # get_decode_level (fsq.py) indexes masks[2] (eos_pad_mask) unconditionally to count
        # non-padded atoms, so an explicit all-False mask must be supplied even though this
        # module never pads a batch (see build_bihito_tokens.py -- one chunk == one forward).
        eos_pad_mask = torch.zeros(structure.shape[:2], dtype=torch.bool, device=structure.device)
        batch = self.encoder({
            "structure": structure,
            "cref_atom_known_structure_mask": cref_mask,
            "bb_atom_known_structure_mask": bb_mask,
            "eos_pad_mask": eos_pad_mask,
            "is_mol": torch.zeros(structure.shape[0], dtype=torch.bool, device=structure.device),
        })
        return batch["encoding"]
