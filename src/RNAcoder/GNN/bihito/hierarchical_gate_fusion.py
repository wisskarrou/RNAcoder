"""Vendored verbatim from github.com/RuochongZheng/BiHiTo
src/BiHiTo/layers/hierarchical_gate_fusion.py (MIT License, see LICENSE in this directory).
Imported by fsq.py but never instantiated in the released checkpoint (mix_levels is a plain
nn.Linear there -- see fsq.py's header note); kept only so that import doesn't fail."""

import torch
import torch.nn as nn

class HierarchicalGateFusion(nn.Module):
    """
    Hierarchical Gated Feature Fusion Module
    Input: List of features from 5 levels, each with shape (B, N, 128)
    Output: Fused features with shape (B, N, 128)
    """
    def __init__(self, feature_dim=128):
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Linear(5 * feature_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 5),
            nn.Softmax(dim=-1)
        )
        
    def forward(self, features):
        """
        Forward pass
        Args:
            features: Features with shape (B, N, 128*5) containing 5 levels [feat_l1, feat_l2, feat_l3, feat_l4, feat_l5]
                    
        Returns:
            Fused features with shape (B, N, 128)
        """
        concat_features = torch.cat(features, dim=-1)
        gate_weights = self.gate_net(concat_features)
        
        stacked_features = torch.stack(features, dim=2)
        
        fused_feature = torch.sum(
            stacked_features * gate_weights.unsqueeze(-1), 
            dim=2
        )
        
        return fused_feature
