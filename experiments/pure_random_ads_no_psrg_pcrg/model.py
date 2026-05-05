from typing import Dict, List

import torch
import torch.nn as nn


class ADSNoPSRGPCRGBaseline(nn.Module):
    def __init__(
        self,
        num_dense_fields: int,
        num_categorical_fields: int,
        num_items: int,
        num_domains: int,
        item_emb_dim: int,
        domain_emb_dim: int,
        seq_stat_dim: int,
        seq_emb_dim: int,
        attention_hidden_units: List[int],
        hidden_units: List[int],
        dropout: float,
    ):
        super().__init__()
        self.item_emb_dim = int(item_emb_dim)
        self.domain_emb_dim = int(domain_emb_dim)
        self.num_dense_fields = int(num_dense_fields)
        self.num_categorical_fields = int(num_categorical_fields)
        self.item_embedding = nn.Embedding(num_items, self.item_emb_dim, padding_idx=0)
        self.domain_embedding = nn.Embedding(num_domains, self.domain_emb_dim, padding_idx=0)
        self.domain_to_item = nn.Linear(self.domain_emb_dim, self.item_emb_dim)

        att_layers: List[nn.Module] = []
        att_in_dim = self.item_emb_dim * 4
        for h in attention_hidden_units:
            att_layers.extend([nn.Linear(att_in_dim, h), nn.ReLU(), nn.Dropout(dropout)])
            att_in_dim = h
        att_layers.append(nn.Linear(att_in_dim, 1))
        self.attention = nn.Sequential(*att_layers)

        tabular_dim = self.num_dense_fields + self.num_categorical_fields
        self.ads_feature_dim = self.item_emb_dim * 3 + 4
        self.feature_dim = tabular_dim + int(seq_stat_dim) + int(seq_emb_dim) + self.ads_feature_dim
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

    def build_tabular_features(self, dense_values: torch.Tensor, categorical_values: torch.Tensor) -> torch.Tensor:
        parts = []
        if dense_values is not None and dense_values.numel() > 0:
            parts.append(dense_values.float())
        if categorical_values is not None and categorical_values.numel() > 0:
            parts.append(categorical_values.float())
        if not parts:
            batch_size = 0
            if dense_values is not None:
                batch_size = dense_values.size(0)
            elif categorical_values is not None:
                batch_size = categorical_values.size(0)
            device = dense_values.device if dense_values is not None else categorical_values.device
            return torch.zeros((batch_size, 0), dtype=torch.float32, device=device)
        return torch.cat(parts, dim=1)

    def build_ads_interest(
        self,
        cur_item_vec: torch.Tensor,
        cur_domain_vec: torch.Tensor,
        hist_item_vec: torch.Tensor,
        hist_click: torch.Tensor,
        hist_mask: torch.Tensor,
    ) -> torch.Tensor:
        target_vec = cur_item_vec + self.domain_to_item(cur_domain_vec)
        target_expand = target_vec.unsqueeze(1).expand_as(hist_item_vec)
        att_input = torch.cat(
            [
                hist_item_vec,
                target_expand,
                hist_item_vec - target_expand,
                hist_item_vec * target_expand,
            ],
            dim=-1,
        )
        att_logits = self.attention(att_input).squeeze(-1)
        att_logits = att_logits.masked_fill(hist_mask <= 0.0, -1e4)
        att_weight = torch.softmax(att_logits, dim=-1)
        att_weight = att_weight * hist_mask
        att_weight = att_weight / att_weight.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        interest_vec = torch.sum(hist_item_vec * att_weight.unsqueeze(-1), dim=1)
        interaction = torch.sum(interest_vec * target_vec, dim=-1, keepdim=True)
        att_max = att_weight.max(dim=-1, keepdim=True).values
        entropy = -(att_weight * torch.log(att_weight.clamp_min(1e-8))).sum(dim=-1, keepdim=True)
        click_support = (att_weight * hist_click * hist_mask).sum(dim=-1, keepdim=True)
        return torch.cat([cur_item_vec, target_vec, interest_vec, interaction, att_max, entropy, click_support], dim=1)

    def forward(
        self,
        dense_values: torch.Tensor,
        categorical_values: torch.Tensor,
        seq_stats: torch.Tensor,
        seq_emb: torch.Tensor,
        cur_item_idx: torch.Tensor,
        cur_domain_idx: torch.Tensor,
        hist_item_idx: torch.Tensor,
        hist_click: torch.Tensor,
        hist_mask: torch.Tensor,
    ) -> torch.Tensor:
        tabular_feat = self.build_tabular_features(dense_values, categorical_values)
        cur_item_vec = self.item_embedding(cur_item_idx)
        cur_domain_vec = self.domain_embedding(cur_domain_idx)
        hist_item_vec = self.item_embedding(hist_item_idx)
        ads_feat = self.build_ads_interest(cur_item_vec, cur_domain_vec, hist_item_vec, hist_click, hist_mask)
        final_input = torch.cat([tabular_feat, seq_stats, seq_emb, ads_feat], dim=1)
        return self.head(final_input).squeeze(1)
