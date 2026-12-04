import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# SwiGLU feed-forward block
# ---------------------------------------------------------------------------
 
class _SwiGLUFFN(nn.Module):
    """SwiGLU feed-forward block (Shazeer 2020).
 
    Replaces the standard ``Linear → activation → Linear`` FFN with:
        gate   = SiLU(x W₁)       # (*, dim_feedforward)
        value  = x W₂             # (*, dim_feedforward)
        output = W₃(gate ⊙ value) # (*, d_model)
 
    :param d_model: Input/output width.
    :param dim_feedforward: Width of the two parallel gate/value projections.
    :param dropout: Dropout applied after the gating operation.
    """
 
    def __init__(self, d_model: int, dim_feedforward: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, dim_feedforward, bias=False)
        self.w2 = nn.Linear(d_model, dim_feedforward, bias=False)
        self.w3 = nn.Linear(dim_feedforward, d_model)
 
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # No dropout here — applied at the residual connection in _TransformerLayer
        return self.w3(F.silu(self.w1(x)) * self.w2(x))
 
 
# ---------------------------------------------------------------------------
# Custom TransformerEncoderLayer with pluggable FFN
# ---------------------------------------------------------------------------
 
class _TransformerLayer(nn.Module):
    """Pre-LN TransformerEncoderLayer with pluggable FFN (GELU or SwiGLU).
 
    :param d_model: Model width.
    :param nhead: Number of attention heads.
    :param ffn: Feed-forward module (already instantiated).
    :param dropout: Dropout on attention weights.
    :param norm_first: Pre-LN (True, default) vs post-LN (False).
    """
 
    def __init__(
        self,
        d_model: int,
        nhead: int,
        ffn: nn.Module,
        dropout: float = 0.0,
        norm_first: bool = True,
    ):
        super().__init__()
        self.norm_first = norm_first
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout,
                                          batch_first=True)
        self.ffn  = ffn
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop  = nn.Dropout(dropout)
 
    def forward(
        self,
        x: torch.Tensor,
        src_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.norm_first:
            x = x + self._attn_block(self.norm1(x), src_key_padding_mask)
            x = x + self.drop(self.ffn(self.norm2(x)))
        else:
            x = self.norm1(x + self._attn_block(x, src_key_padding_mask))
            x = self.norm2(x + self.drop(self.ffn(x)))
        return x
 
    def _attn_block(self, x, mask):
        # need_weights=False avoids allocating the (B, nhead, S, S) attention matrix
        out, _ = self.attn(x, x, x, key_padding_mask=mask, need_weights=False)
        return self.drop(out)