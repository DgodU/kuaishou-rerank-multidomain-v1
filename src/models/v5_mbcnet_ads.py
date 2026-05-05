import math
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.v4_transformer_ads import V4TransformerADSModel


class V5MBCNetADSModel(V4TransformerADSModel):
    def __init__(
        self,
        num_items: int,
        num_domains: int,
        base_dim: int,
        seq_dim: int,
        item_emb_dim: int,
        psrg_hidden_dim: int,
        pcrg_num_queries: int,
        hidden_units: List[int],
        dropout: float,
        transformer_layers: int,
        transformer_heads: int,
        transformer_ff_dim: int,
        mbc_group_num: int,
        mbc_cross_layers: int,
        mbc_cross_rank: int,
        mbc_branch_dim: int,
        extra_mbc_input_dim: int = 0,
        pcrg_hidden_dim: int | None = None,
        psrg_eta: float = 2.0,
    ):
        super().__init__(
            num_items=num_items,
            num_domains=num_domains,
            base_dim=base_dim,
            seq_dim=seq_dim,
            item_emb_dim=item_emb_dim,
            psrg_hidden_dim=psrg_hidden_dim,
            pcrg_num_queries=pcrg_num_queries,
            hidden_units=hidden_units,
            dropout=dropout,
            transformer_layers=transformer_layers,
            transformer_heads=transformer_heads,
            transformer_ff_dim=transformer_ff_dim,
            pcrg_hidden_dim=pcrg_hidden_dim,
            psrg_eta=psrg_eta,
        )
        self.feature_dim = self.feature_dim + extra_mbc_input_dim
        self.mbc_input_dim = self.feature_dim
        self.group_num = max(1, int(mbc_group_num))
        self.group_width = math.ceil(self.mbc_input_dim / self.group_num)
        self.group_mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(self.group_width, mbc_branch_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                )
                for _ in range(self.group_num)
            ]
        )
        self.cross_u = nn.ParameterList(
            [nn.Parameter(torch.randn(self.mbc_input_dim, mbc_cross_rank) * 0.02) for _ in range(mbc_cross_layers)]
        )
        self.cross_v = nn.ParameterList(
            [nn.Parameter(torch.randn(self.mbc_input_dim, mbc_cross_rank) * 0.02) for _ in range(mbc_cross_layers)]
        )
        self.cross_b = nn.ParameterList(
            [nn.Parameter(torch.zeros(self.mbc_input_dim)) for _ in range(mbc_cross_layers)]
        )
        deep_layers: List[nn.Module] = []
        in_dim = self.mbc_input_dim
        for h in hidden_units:
            deep_layers.extend([nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(dropout)])
            in_dim = h
        self.deep_branch = nn.Sequential(*deep_layers)
        deep_out_dim = hidden_units[-1] if hidden_units else self.mbc_input_dim
        cross_out_dim = self.mbc_input_dim
        group_out_dim = self.group_num * mbc_branch_dim
        self.fusion = nn.Sequential(
            nn.Linear(cross_out_dim + group_out_dim + deep_out_dim, max(64, mbc_branch_dim)),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(max(64, mbc_branch_dim), 1),
        )

    def apply_mbc_head(self, final_input: torch.Tensor) -> torch.Tensor:
        x0 = final_input
        x_cross = x0
        for u, v, b in zip(self.cross_u, self.cross_v, self.cross_b):
            proj = torch.matmul(x_cross, v)
            proj = torch.matmul(proj, u.T)
            x_cross = x_cross + x0 * (proj + b)

        pad_width = self.group_num * self.group_width - self.mbc_input_dim
        if pad_width > 0:
            x_group_in = F.pad(final_input, (0, pad_width))
        else:
            x_group_in = final_input
        x_group_in = x_group_in.view(final_input.size(0), self.group_num, self.group_width)
        x_group_parts = [mlp(x_group_in[:, i, :]) for i, mlp in enumerate(self.group_mlps)]
        x_group = torch.cat(x_group_parts, dim=1)
        x_deep = self.deep_branch(final_input)
        fused = torch.cat([x_cross, x_group, x_deep], dim=1)
        return self.fusion(fused).squeeze(1)

    def forward(
        self,
        base_feat: torch.Tensor,
        seq_stats: torch.Tensor,
        cur_item_idx: torch.Tensor,
        cur_domain_idx: torch.Tensor,
        hist_item_idx: torch.Tensor,
        hist_click: torch.Tensor,
        hist_mask: torch.Tensor,
    ) -> torch.Tensor:
        features = self.extract_v4_features(
            base_feat,
            seq_stats,
            cur_item_idx,
            cur_domain_idx,
            hist_item_idx,
            hist_click,
            hist_mask,
        )
        return self.apply_mbc_head(features["final_input"])
