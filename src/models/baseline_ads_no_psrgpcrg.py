from typing import Dict, List

import torch
import torch.nn as nn


class BaselineADSNoPSRGPCRGModel(nn.Module):
    """作为 V3 的前一版基线：保留 ADS 主干，但去掉 PSRG/PCRG。"""

    def __init__(
        self,
        num_items: int,
        num_domains: int,
        base_dim: int,
        seq_dim: int,
        item_emb_dim: int,
        hidden_units: List[int],
        dropout: float,
    ):
        super().__init__()
        self.item_emb_dim = int(item_emb_dim)
        self.total_queries = 1
        self.item_embedding = nn.Embedding(num_items, self.item_emb_dim, padding_idx=0)
        self.domain_embedding = nn.Embedding(num_domains, self.item_emb_dim, padding_idx=0)
        self.ads_feature_dim = self.total_queries * self.item_emb_dim + self.total_queries * 4 + 1
        self.feature_dim = int(base_dim) + int(seq_dim) + self.ads_feature_dim
        self.head = self.build_mlp(self.feature_dim, hidden_units, dropout)

    @staticmethod
    def build_mlp(input_dim: int, hidden_units: List[int], dropout: float) -> nn.Sequential:
        layers: List[nn.Module] = []
        in_dim = input_dim
        for h in hidden_units:
            layers.extend([nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(dropout)])
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        return nn.Sequential(*layers)

    def embed_inputs(
        self,
        cur_item_idx: torch.Tensor,
        cur_domain_idx: torch.Tensor,
        hist_item_idx: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        return {
            "cur_item_vec": self.item_embedding(cur_item_idx),
            "cur_domain_vec": self.domain_embedding(cur_domain_idx),
            "hist_item_vec": self.item_embedding(hist_item_idx),
        }

    def build_personalized_history(
        self,
        cur_domain_vec: torch.Tensor,
        seq_stats: torch.Tensor,
        hist_item_vec: torch.Tensor,
        hist_item_idx: torch.Tensor,
        hist_mask: torch.Tensor,
    ) -> torch.Tensor:
        del cur_domain_vec, seq_stats, hist_item_idx
        return hist_item_vec * hist_mask.unsqueeze(-1)

    def build_queries(
        self,
        cur_item_vec: torch.Tensor,
        cur_domain_vec: torch.Tensor,
    ) -> torch.Tensor:
        del cur_domain_vec
        return cur_item_vec.unsqueeze(1)

    def build_ads_features(
        self,
        cur_item_vec: torch.Tensor,
        cur_domain_vec: torch.Tensor,
        remap_hist: torch.Tensor,
        hist_click: torch.Tensor,
        hist_mask: torch.Tensor,
    ) -> torch.Tensor:
        del cur_domain_vec
        queries = self.build_queries(cur_item_vec, cur_item_vec)
        logits = torch.bmm(queries, remap_hist.transpose(1, 2)) / (float(self.item_emb_dim) ** 0.5)
        logits = logits.masked_fill(hist_mask.unsqueeze(1) <= 0.0, -1e4)
        att = torch.softmax(logits, dim=-1)
        att = att * hist_mask.unsqueeze(1)
        att = att / att.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        attended = torch.bmm(att, remap_hist)
        repeated_item = cur_item_vec.unsqueeze(1).expand_as(attended)
        interactions = torch.sum(attended * repeated_item, dim=-1)
        att_max = att.max(dim=-1).values
        entropy = -(att * torch.log(att.clamp_min(1e-8))).sum(dim=-1)
        click_weight = hist_click.unsqueeze(1) * hist_mask.unsqueeze(1)
        click_support = (att * click_weight).sum(dim=-1)
        query_var = torch.var(interactions, dim=1, unbiased=False, keepdim=True)
        ads_summary = torch.cat([interactions, att_max, entropy, click_support, query_var], dim=1)
        return torch.cat([attended.flatten(start_dim=1), ads_summary], dim=1)

    def extract_v3_features(
        self,
        base_feat: torch.Tensor,
        seq_stats: torch.Tensor,
        cur_item_idx: torch.Tensor,
        cur_domain_idx: torch.Tensor,
        hist_item_idx: torch.Tensor,
        hist_click: torch.Tensor,
        hist_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        embeddings = self.embed_inputs(cur_item_idx, cur_domain_idx, hist_item_idx)
        remap_hist = self.build_personalized_history(
            embeddings["cur_domain_vec"],
            seq_stats,
            embeddings["hist_item_vec"],
            hist_item_idx,
            hist_mask,
        )
        ads_feat = self.build_ads_features(
            embeddings["cur_item_vec"],
            embeddings["cur_domain_vec"],
            remap_hist,
            hist_click,
            hist_mask,
        )
        final_input = torch.cat([base_feat, seq_stats, ads_feat], dim=1)
        return {
            **embeddings,
            "remap_hist": remap_hist,
            "ads_feat": ads_feat,
            "final_input": final_input,
        }

    def score_logits(self, final_input: torch.Tensor) -> torch.Tensor:
        return self.head(final_input).squeeze(1)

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
        features = self.extract_v3_features(
            base_feat,
            seq_stats,
            cur_item_idx,
            cur_domain_idx,
            hist_item_idx,
            hist_click,
            hist_mask,
        )
        return self.score_logits(features["final_input"])
