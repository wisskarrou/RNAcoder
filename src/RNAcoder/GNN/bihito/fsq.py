"""Vendored from github.com/RuochongZheng/BiHiTo src/BiHiTo/layers/fsq.py (MIT License, see
LICENSE in this directory), for use as an alternative per-atom embedding source in
build_bihito_tokens.py. Only the internal BiHiTo.layers.* import was rewritten to a relative
import and unused imports were removed -- everything else is unchanged, including the multi-level hierarchical quantizer
(get_decode_level / batch_farthest_point_sampling_mask) and the disabled
HierarchicalGateFusion codepath (mix_levels is a plain nn.Linear in the released checkpoint --
see FSQ.__init__ -- so HierarchicalGateFusion is never instantiated, matching upstream)."""

from dataclasses import dataclass, field
from typing import List, Optional
import torch
import torch.nn as nn
import time
from einops import rearrange, reduce
from torch import Tensor, int32
from torch.nn import Module


@dataclass
class FSQConfig:
    """
    Configuration parameters for the Finite Scalar Quantization (FSQ) module.

    Finite Scalar Quantization: VQ-VAE Made Simple - https://arxiv.org/abs/2309.15505
    Code adapted from Jax version in Appendix A.1

    Attributes:
        levels (List[int]): A list specifying the number of quantization levels per bin. Each entry in the list represents
                            the granularity of quantization for a specific bin.
        num_codebooks (int): The number of codebooks to be used in the quantization process.
        d_input (Optional[int]): The dimension of the input expected by the quantizer. If not set, it defaults to the
                                 product of num_codebooks and the length of levels, defining the effective codebook dimension.
        keep_num_codebooks_dim (Optional[bool]): Determines if the num_codebooks dimension should be retained in processes
                                                 where dimensionality may normally be reduced or altered.
    """

    levels: List[int] = field(default_factory=lambda: [4, 4, 4, 4, 4, 4])
    num_codebooks: int = 1
    d_input: Optional[int] = None
    keep_num_codebooks_dim: Optional[bool] = None


# helper functions
def default(*args):
    for arg in args:
        if arg is not None:
            return arg
    return None


class FSQ(Module):
    """
    Main class for Finite Scalar Quantization (FSQ), enabling efficient data representation through quantization.

    The FSQ class implements a quantization mechanism based on the Finite Scalar Quantization process, where data
    is quantized into a finite set of levels.

    Attributes:
        config_cls (type): The associated configuration class, set to FSQConfig.
        config (FSQConfig): An instance of FSQConfig providing parameters like number of codebooks and levels per bin.
        levels (List[int]): List indicating the number of quantization levels per bin.
        codebook_dim (int): The number of bins needed per codebook.
        num_codebooks (int): Total number of codebooks used in the quantizer.
        effective_codebook_dim (int): Combined dimensions of all codebooks.
        keep_num_codebooks_dim (bool): Flag for maintaining the num_codebooks dimension where applicable.
        d_input (int): Input dimension to the quantizer, defaults to effective codebook dimension if unspecified.
        has_projections (bool): Indicates if input projection to effective codebook dimension is necessary.
        project_in (nn.Module): Layer to project input dimensions to match effective codebook dimension. Becomes Identity if dimensions already match.
        project_out (nn.Module): Layer to project output dimensions back to d_input. Becomes Identity if dimensions already match.
        codebook_size (int): Size of the codebook, calculated as the product of all levels.

    Args:
        config (FSQConfig): Configuration object specifying quantization parameters, including levels and dimensionality settings.

    Notes:
        - The class includes input and output projection layers to adapt data to the effective codebook dimension, when needed.
    """

    config_cls = FSQConfig

    def __init__(
        self,
        config: FSQConfig,
    ):
        super(FSQ, self).__init__()
        self.config = config

        # Define quantization bins based on configuration
        self.levels = self.config.levels
        self._levels = [torch.tensor(level, dtype=int32) for level in self.levels]
        for i, _level in enumerate(self._levels):
            self.register_buffer(f"_levels_{i}", _level, persistent=False)

        # Calculate the basis for quantization operations
        self._basises = [torch.cumprod(torch.tensor([1] + level[:-1]), dim=0, dtype=int32) for level in self.levels]
        for i, _basis in enumerate(self._basises):
            self.register_buffer(f"_basis_{i}", _basis, persistent=False)

        # Determine the number of bins per codebook and overall codebook dimensions
        self.codebook_dims = [len(level) for level in self.levels]
        self.num_codebooks = self.config.num_codebooks
        self.effective_codebook_dim = self.codebook_dims * self.num_codebooks

        # Manage dimensional configurations and projections
        self.keep_num_codebooks_dim = default(self.config.keep_num_codebooks_dim, self.config.num_codebooks > 1)
        assert not (self.config.num_codebooks > 1 and not self.keep_num_codebooks_dim)

        # Determine input dimensionality and manage projections
        self.d_input = default(self.config.d_input, self.effective_codebook_dim)
        self.has_projections = self.d_input != self.effective_codebook_dim
        if self.has_projections:
            self.project_in_levels = nn.ModuleList([nn.Linear(self.d_input, effective_codebook_dim) for effective_codebook_dim in self.effective_codebook_dim])
            self.project_out_levels = nn.ModuleList([nn.Linear(effective_codebook_dim, self.d_input) for effective_codebook_dim in self.effective_codebook_dim])
        else:
            self.project_in_levels = nn.Identity()
            self.project_out_levels = nn.Identity()
        # self.mix_levels = HierarchicalGateFusion(feature_dim=128) if self.has_projections else nn.Identity()
        self.mix_levels = nn.Linear(self.d_input * len(self.levels), self.d_input) if self.has_projections else nn.Identity()
        # self.project_out_levels = nn.Linear(self.effective_codebook_dim, self.d_input) if self.has_projections else nn.Identity()

        # Calculate the total size of the codebook
        self.codebook_sizes = [level.prod().item() for level in self._levels]

    def bound(self, z: Tensor, level:int, eps: float = 1e-3) -> Tensor:
        """
        Bound the input tensor `z` to specified limits based on the number of quantization levels.

        This function applies a bounding operation to `z`, tailoring the bounds according to
        whether the number of levels is even or odd. For odd levels, the values are normalized
        using a hyperbolic tangent (tanh) function to fit between a symmetric range. For even levels,
        a shift is introduced to adjust the bounds slightly asymmetrically.

        Args:
            z (Tensor): The input tensor of shape (..., d) representing data to be bounded.
            eps (float): A small epsilon value to ensure numerical stability during computations. Defaults to 1e-3.

        Returns:
            Tensor: A tensor of the same shape as `z`, with values bounded according to the specified rules.

        Notes:
            - z is bounded by [-1, 0] for l=2, [-1, 1] for l=3, [-2, 1] for l=4, [-2, 2] for l=5, etc.
            - For odd levels:
            z_bounded = tanh(z) * (L - 1) / 2
            bounded by [-(L - 1) / 2, (L - 1) / 2]
            - For even levels:
            z_bounded = [tanh(z + 1 / (L - 1)) * (L - 1) - 1] / 2
            bounded by [-L / 2, (L - 2) / 2]
        """
        now_level = getattr(self, f"_levels_{level}")
        half_l = (now_level - 1) * (1 - eps) / 2
        offset = torch.where(now_level % 2 == 0, 0.5, 0.0)
        shift = (offset / half_l).tan()  # Why do we have a shift for even levels?
        return (z + shift).tanh() * half_l - offset

    def quantize(self, z: Tensor, level: int) -> Tensor:
        """
        Quantize the input tensor `z` into discrete levels and return the quantized output.

        This function applies a quantization process to `z`, fitting the values into specified discrete levels.
        The quantization allows the original values to be approximated in a continuous domain for backpropagation,
        even though the actual rounding during the quantization process does not support gradients.

        Args:
            z (Tensor): The input tensor to be quantized, containing continuous values that will be mapped to discrete levels.

        Returns:
            Tensor: A quantized tensor `zhat`, of the same shape as `z`, with values discretized and renormalized.

        Notes:
            - The rounding operation used in quantization is not differentiable, meaning that the gradient flow in backpropagation
            relies on a continuous approximation. This differentiable approximation takes place in the range established for `z`.
            uantizes z, returns quantized zhat, same shape as z.
            - For example, the code is discretized into {-2, -1, 0, 1} for L=4. But the gradient is associated with the continous value of z,
            which can be anything between [-2, 1].
            - After quantization, everything is renormalized to [-1, 1], i.e. {-1, -0.5, 0, 0.5} for L=4.
        """
        now_level = getattr(self, f"_levels_{level}")
        z = self.bound(z, level)
        quantized = z + (z.round() - z).detach()
        half_width = now_level // 2  # Renormalize to [-1, 1].
        return quantized / half_width

    def _scale_and_shift(self, zhat_normalized: Tensor, level) -> Tensor:
        now_level = getattr(self, f"_levels_{level}")
        half_width = now_level // 2
        return (zhat_normalized * half_width) + half_width

    def _scale_and_shift_inverse(self, zhat: Tensor) -> Tensor:
        half_width = self._levels // 2
        return (zhat - half_width) / half_width

    def codes_to_indices(self, zhat: Tensor, level: int) -> Tensor:
        """
        Convert quantized codes to indices in the codebook.

        This method transforms the quantized tensor `zhat` into indices that map to
        positions in a quantization codebook, facilitating efficient lookups and retrievals
        from quantized representations.

        Args:
            zhat (Tensor): A tensor representing quantized values, expected to have a last dimension size
                        equal to `codebook_dim`.

        Returns:
            Tensor: A tensor of indices, where each index corresponds to a position in the codebook.

        Notes:
            - The conversion utilizes scaling and shifting to appropriately map the quantized codes
            into discrete indices, supported by basis vector scaling.
            - The `codebook_dim` ensures that only the appropriate representations are converted
            for each quantization level.
        """
        now_bais = getattr(self, f"_basis_{level}")
        assert zhat.shape[-1] == self.codebook_dims[level]
        zhat = self._scale_and_shift(zhat, level)
        return (zhat * now_bais).sum(dim=-1).to(int32)

    def indices_to_codes(self, indices: Tensor, project_out=True) -> Tensor:
        """
        Convert indices from the codebook back to quantized codes.

        This method performs the inverse of `codes_to_indices`, reconstructing quantized
        codes from given indices in the codebook. The reconstructed codes can optionally
        be projected to a desired output dimension.

        Args:
            indices (Tensor): A tensor of indices corresponding to positions in the quantization codebook.
            project_out (bool): A flag indicating whether to apply output dimensionality projection
                                to the reconstructed codes. Defaults to True.

        Returns:
            Tensor: A tensor of quantized codes reconstructed from the indices, optionally projected
                    to a different dimension.

        Notes:
            - The reconstruction respects the codebook dimensionality and optionally projects
            the results using a configured linear projection.
            - Handles image or video data by appropriately rearranging dimensions to support
            batch processing and spatial formats.
            - The method applies inverse scaling and shifting to revert the indices to original code values.
        """
        is_img_or_video = indices.ndim >= (3 + int(self.keep_num_codebooks_dim))

        indices = rearrange(indices, "... -> ... 1")
        codes_non_centered = (indices // self._basis) % self._levels
        codes = self._scale_and_shift_inverse(codes_non_centered)

        if self.keep_num_codebooks_dim:
            codes = rearrange(codes, "... c d -> ... (c d)")

        if project_out:
            codes = self.project_out(codes)

        if is_img_or_video:
            codes = rearrange(codes, "b ... d -> b d ...")

        return codes

    def concat_with_index(self, mol_input, not_mol_input, index_mol, index_not_mol):
        if mol_input is None:
            return not_mol_input
        elif not_mol_input is None:
            return mol_input
        else:
            out = torch.cat([mol_input, not_mol_input], dim=0)
            out[index_mol] = mol_input
            out[index_not_mol] = not_mol_input
            return out

    def quentize_level1(self, z: Tensor, level: int, coords, masks) -> Tensor:
        z_proj = self.project_in_levels[-1](z)
        z_proj = self.get_decode_level(z_proj, coords, masks, level)
        z_proj = rearrange(z_proj, "b n (c d) -> b n c d", c=self.num_codebooks)
        codes = self.quantize(z_proj, len(self.levels)-1)
        indices = self.codes_to_indices(codes, len(self.levels)-1)
        codes = rearrange(codes, "b n c d -> b n (c d)")
        out = self.project_out_levels[-1](codes)
        return out, indices, codes
    
    def quentize_level(self, z: Tensor, level: int, coords, masks) -> Tensor:
        z_proj = self.project_in_levels[level](z)
        if level < len(self.levels) - 1:
            z_proj = self.get_decode_level(z_proj, coords, masks, level)
        z_proj = rearrange(z_proj, "b n (c d) -> b n c d", c=self.num_codebooks)
        codes = self.quantize(z_proj, level)
        indices = self.codes_to_indices(codes, level)
        codes = rearrange(codes, "b n c d -> b n (c d)")
        out = self.project_out_levels[level](codes)
        return out, indices, codes
    
    def forward(self, z: Tensor, masks: Tensor, coords: Tensor, is_mol: Tensor, with_hidden_codes: bool = False) -> Tensor:
        """
        Perform the forward pass to quantize input tensors and return the quantized output.

        This method processes the input tensor `z`, applying dimensional transformations, quantization,
        and codebook indexing. It optionally supports handling multi-dimensional image or video data,
        reformulating them for batch processing, and returns the quantized outputs along with indices,
        and optionally the hidden codes.

        Args:
            z (Tensor): The input tensor with dimensions corresponding to batch, sequence (or spatial),
                        and feature dimensions.
            masks (Tensor): Mask tensor for padding, backbone atoms, and alpha carbon atoms
            with_hidden_codes (bool): Flag indicating whether to return the latent quantized codes in addition
                                    to the final output and indices. Defaults to False.

        Returns:
            Tensor: The quantized output after passing through the quantization and projection layers.
            Tensor: Indices representing positions in the codebook corresponding to the quantized values.
            Tensor (optional): The latent quantized codes, provided if `with_hidden_codes` is True.

        Notes:
            - Handles input reshaping for image or video data to standardize processing.
            - Ensures import dimensions match expected input dimensions, adapting as necessary.
            - Uses Einstein notation for tensor manipulation, where:
            b - batch size
            n - sequence length or flattened spatial dimensions
            d - feature dimension or log2(codebook size)
            c - number of codebook dimensions
        """
        assert z.shape[-1] == self.d_input, f"expected dimension of {self.d_input} but found dimension of {z.shape[-1]}"

        is_mol_index, not_mol_index = torch.where(is_mol)[0], torch.where(~is_mol)[0]
        z_mol, z_not_mol = z[is_mol_index], z[not_mol_index]
        out_mol, out_not_mol, indices_mol, codes_mol, indices_not_mol, code_not_mol = None, None, None, None, None, None
        masks_is_mol = [masks[i][is_mol_index] for i in range(len(masks))] if is_mol_index.numel() > 0 else []
        masks_not_mol = [masks[i][not_mol_index] for i in range(len(masks))] if not_mol_index.numel() > 0 else []
        if len(z_mol) > 0:
            out_mol, indices_mol, codes_mol = self.quentize_level(z_mol, len(self.levels)-1, coords[is_mol_index], masks_is_mol)
        if len(z_not_mol) > 0:
            output_levels = []
            for level in range(len(self.levels)):
                out_not_mol_level, indices_not_mol, code_not_mol = self.quentize_level(z_not_mol, level, coords[not_mol_index], masks_not_mol)
                output_levels.append(out_not_mol_level)
            out_not_mol = self.mix_levels(torch.cat(output_levels, dim=-1))
        
        out, indices, codes = self.concat_with_index(out_mol, out_not_mol, is_mol_index, not_mol_index), \
            self.concat_with_index(indices_mol, indices_not_mol, is_mol_index, not_mol_index), \
            self.concat_with_index(codes_mol, code_not_mol, is_mol_index, not_mol_index)

        return out, indices, output_levels

    def forward1(self, z: Tensor, masks: Tensor, coords: Tensor, is_mol: Tensor, with_hidden_codes: bool = False) -> Tensor:
        """
        Perform the forward pass with timing measurements.
        """
        timings = {}
        start_time = time.time()

        not_mol_index = torch.arange(z.shape[0], device=z.device, dtype=torch.int64)
        is_mol_index = torch.tensor([], device=z.device, dtype=torch.int64)
        timings['index'] = time.time() - start_time
        z_mol, z_not_mol = z[is_mol_index], z[not_mol_index]
        timings['z_split'] = time.time() - start_time
        out_mol, out_not_mol, indices_mol, codes_mol, indices_not_mol, code_not_mol = None, None, None, None, None, None
        masks_is_mol = [masks[i][is_mol_index] for i in range(len(masks))] if is_mol_index.numel() > 0 else []
        masks_not_mol = [masks[i][not_mol_index] for i in range(len(masks))] if not_mol_index.numel() > 0 else []
        timings['mask'] = time.time() - start_time

        timings['data_split'] = time.time() - start_time
        
        mol_time = 0
        if len(z_mol) > 0:
            start_time = time.time()
            out_mol, indices_mol, codes_mol = self.quentize_level(z_mol, len(self.levels)-1, coords[is_mol_index], masks_is_mol)
            mol_time = time.time() - start_time
        timings['mol_processing'] = mol_time
        
        not_mol_time = 0
        if len(z_not_mol) > 0:
            start_time = time.time()
            output_levels = []
            level_times = []
            for level in range(len(self.levels)):
                level_start = time.time()
                out_not_mol_level, indices_not_mol, code_not_mol = self.quentize_level(
                    z_not_mol, level, coords[not_mol_index], masks_not_mol)
                level_times.append(time.time() - level_start)
                output_levels.append(out_not_mol_level)
            
            mix_start = time.time()
            out_not_mol = self.mix_levels(torch.cat(output_levels, dim=-1))
            mix_time = time.time() - mix_start
            
            not_mol_time = time.time() - start_time
            timings['not_mol_levels'] = level_times
            timings['not_mol_mixing'] = mix_time
        timings['not_mol_processing'] = not_mol_time
        
        start_time = time.time()
        out, indices, code = self.concat_with_index(out_mol, out_not_mol, is_mol_index, not_mol_index), \
            self.concat_with_index(indices_mol, indices_not_mol, is_mol_index, not_mol_index), \
            self.concat_with_index(codes_mol, code_not_mol, is_mol_index, not_mol_index)
        timings['result_merge'] = time.time() - start_time
        
        print("\n=== Time Measurements ===")
        for key, value in timings.items():
            if isinstance(value, list):
                print(f"{key}:")
                for i, t in enumerate(value):
                    print(f"  Level {i}: {t*1000:.2f}ms")
            else:
                print(f"{key}: {value*1000:.2f}ms")
        
        total_time = sum(v if not isinstance(v, list) else sum(v) for v in timings.values())
        print(f"\nTotal forward time: {total_time*1000:.2f}ms")
        
        return out, indices
    
    def get_decode_level(self, z, coords: Tensor, masks: list, level: int) -> Tensor:
        alpha_carbons_mask, bb_atom_mask, all_atom_mask = masks[0], masks[1], masks[2]
        atom_num = all_atom_mask.shape[1] - torch.sum(all_atom_mask, dim=-1)
        alpha_carbons_num = torch.sum(alpha_carbons_mask, dim=-1)
        if level == 0:
            sample_num = 1
            z_sum = torch.mean(z, dim=[1,2])
            z_sum = torch.abs(reduce(z, 'b n d -> b n', 'sum'))
            z_sum[all_atom_mask] = 0
            indices = torch.argmax(z_sum, dim=-1)
            sample_result = torch.stack([z[i, indices[i]] for i in range(z.shape[0])]).unsqueeze(1)
            upsample_factors = (atom_num / sample_num).to(torch.int32) + 1
        elif level == 1:
            sample_result = []
            sample_num = (alpha_carbons_num / 2).to(torch.int32)
            upsample_factors = (atom_num / sample_num).to(torch.int32) + 1
            sample_index = torch.argmax(z, dim=-1)
            for i in range(z.shape[0]):
                sample_index = torch.where(alpha_carbons_mask[i])[0]
                sample_result.append(z[i][sample_index][1::2])
        else:
            sample_num = masks[level-1].sum(dim=-1)
            sample_result, upsample_factors = [], []
            for i in range(z.shape[0]):
                row_mask = masks[level - 2][i]
                non_masked = z[i][row_mask]
                sample_result.append(non_masked)
                upsample_factors.append(torch.ceil(atom_num[i] / torch.sum(row_mask).item()).to(torch.int32))
        upsampled = [torch.repeat_interleave(sample_result[i], repeats=upsample_factors[i], dim=0)[:atom_num[i]] for i in range(len(upsample_factors))]
        for i in range(z.shape[0]):
            n_i = upsampled[i].shape[0]
            z[i, :n_i] = upsampled[i][:n_i]
        
        return z

    def batch_farthest_point_sampling_mask(
        self,
        points: torch.Tensor,
        n_samples: int | list[int],
        mask: torch.Tensor,
        start_idx: int | list[int] = None,
    ) -> torch.Tensor:
        """
        Batch farthest point sampling with mask (parallelized implementation)
        
        Args:
            points: Input point cloud, shape (B, N, 3)
            n_samples: Number of samples per batch (int or list)
            mask: Valid point mask, shape (B, N), True means can be sampled
            start_idx: Starting point index (int or list)
        
        Returns:
            Sampled point indices, shape (B, max_n_samples)
        """
        device = points.device
        B, N, _ = points.shape
        
        if isinstance(n_samples, int):
            n_samples = [n_samples] * B
        max_n_samples = max(n_samples)
        
        if start_idx is None:
            start_idx = [None] * B
        elif isinstance(start_idx, int):
            start_idx = [start_idx] * B
        
        indices = torch.zeros((B, max_n_samples), dtype=torch.long, device=device)
        distances = torch.full((B, N), float('inf'), device=device)
        
        for b in range(B):
            if start_idx[b] is not None:
                if mask[b, start_idx[b]]:
                    indices[b, 0] = start_idx[b]
                else:
                    valid_indices = torch.nonzero(mask[b], as_tuple=True)[0]
                    idx_diff = torch.abs(valid_indices - start_idx[b])
                    nearest_idx = valid_indices[torch.argmin(idx_diff)]
                    indices[b, 0] = nearest_idx
            else:
                valid_indices = torch.nonzero(mask[b], as_tuple=True)[0]
                indices[b, 0] = valid_indices[torch.randint(len(valid_indices), (1,))]
        
        for i in range(1, max_n_samples):
            new_points = points[torch.arange(B), indices[:, i-1]]
            new_distances = torch.norm(points - new_points.unsqueeze(1), dim=2)
            
            distances = torch.minimum(distances, new_distances)
            
            for b in range(B):
                if i >= n_samples[b]:
                    continue
                    
                selected = indices[b, :i]
                valid_mask = mask[b].clone()
                valid_mask[selected] = False
                valid_indices = torch.nonzero(valid_mask, as_tuple=True)[0]
                
                if len(valid_indices) == 0:
                    raise RuntimeError(f"Batch {b}: No more points available under mask.")
                
                best_idx = valid_indices[torch.argmax(distances[b, valid_indices])]
                indices[b, i] = best_idx
        return indices
