from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.v5_mbcnet_ads import V5MBCNetADSModel


class V6MultimodalSimTierModel(V5MBCNetADSModel):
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
        multimodal_matrix: np.ndarray,
        multimodal_scale: float,
        multimodal_trainable: bool,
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
            mbc_group_num=mbc_group_num,
            mbc_cross_layers=mbc_cross_layers,
            mbc_cross_rank=mbc_cross_rank,
            mbc_branch_dim=mbc_branch_dim,
            extra_mbc_input_dim=mbc_branch_dim,
            pcrg_hidden_dim=pcrg_hidden_dim,
            psrg_eta=psrg_eta,
        )
        self.multimodal_scale = float(multimodal_scale)
        self.multimodal_output_dim = mbc_branch_dim
        self.multimodal_embedding = nn.Embedding.from_pretrained(
            torch.from_numpy(multimodal_matrix).float(),
            freeze=not multimodal_trainable,
            padding_idx=0,
        )
        mm_dim = multimodal_matrix.shape[1]
        self.multimodal_fusion = nn.Sequential(
            nn.Linear(mm_dim * 3 + 2, mbc_branch_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mbc_branch_dim, mbc_branch_dim),
            nn.ReLU(),
        )

    def build_multimodal_feature(
        self,
        cur_item_idx: torch.Tensor,
        hist_item_idx: torch.Tensor,
        hist_mask: torch.Tensor,
    ) -> torch.Tensor:
        mm_cur = self.multimodal_embedding(cur_item_idx)
        mm_hist = self.multimodal_embedding(hist_item_idx)
        mm_sim = F.cosine_similarity(mm_hist, mm_cur.unsqueeze(1), dim=-1)
        mm_sim = mm_sim.masked_fill(hist_mask <= 0.0, -1e4)
        mm_att = torch.softmax(mm_sim, dim=1)
        mm_att = mm_att * hist_mask
        mm_att = mm_att / mm_att.sum(dim=1, keepdim=True).clamp_min(1e-8)
        mm_user = torch.sum(mm_att.unsqueeze(-1) * mm_hist, dim=1)
        mm_gap = torch.abs(mm_user - mm_cur)
        mm_sim_mean = (mm_att * torch.clamp(mm_sim, min=-1.0, max=1.0)).sum(dim=1, keepdim=True)
        mm_sim_max = torch.max(torch.clamp(mm_sim, min=-1.0, max=1.0), dim=1).values.unsqueeze(1)
        mm_feat = self.multimodal_fusion(torch.cat([mm_cur, mm_user, mm_gap, mm_sim_mean, mm_sim_max], dim=1))
        return mm_feat * self.multimodal_scale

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
        mm_feat = self.build_multimodal_feature(cur_item_idx, hist_item_idx, hist_mask)
        final_input = torch.cat([features["final_input"], mm_feat], dim=1)
        return self.apply_mbc_head(final_input)
