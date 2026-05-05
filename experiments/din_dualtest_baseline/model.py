from typing import List

import torch
import torch.nn as nn


class DINBaselineModel(nn.Module):
    def __init__(
        self,
        base_dim: int,
        seq_stat_dim: int,
        seq_emb_dim: int,
        num_items: int,
        num_domains: int,
        item_emb_dim: int,
        domain_emb_dim: int,
        att_hidden_units: List[int],
        hidden_units: List[int],
        dropout: float,
    ):
        super().__init__()
        self.item_emb_dim = int(item_emb_dim)
        self.item_embedding = nn.Embedding(int(num_items), self.item_emb_dim, padding_idx=0)
        self.domain_embedding = nn.Embedding(int(num_domains), int(domain_emb_dim), padding_idx=0)
        self.domain_to_item = nn.Linear(int(domain_emb_dim), self.item_emb_dim)

        att_layers: List[nn.Module] = []
        att_in_dim = self.item_emb_dim * 4
        for h in att_hidden_units:
            att_layers.extend([nn.Linear(att_in_dim, int(h)), nn.ReLU(), nn.Dropout(float(dropout))])
            att_in_dim = int(h)
        att_layers.append(nn.Linear(att_in_dim, 1))
        self.attention = nn.Sequential(*att_layers)

        final_dim = int(base_dim) + int(seq_stat_dim) + int(seq_emb_dim) + self.item_emb_dim * 2 + 3
        self.feature_dim = final_dim
        self.head = self._build_mlp(final_dim, hidden_units, dropout)

    @staticmethod
    def _build_mlp(input_dim: int, hidden_units: List[int], dropout: float) -> nn.Sequential:
        layers: List[nn.Module] = []
        in_dim = int(input_dim)
        for h in hidden_units:
            layers.extend([nn.Linear(in_dim, int(h)), nn.ReLU(), nn.Dropout(float(dropout))])
            in_dim = int(h)
        layers.append(nn.Linear(in_dim, 1))
        return nn.Sequential(*layers)

    def _build_din_interest(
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
        click_support = (att_weight * hist_click * hist_mask).sum(dim=-1, keepdim=True)
        return torch.cat([target_vec, interest_vec, interaction, att_max, click_support], dim=1)

    def forward(
        self,
        base_feat: torch.Tensor,
        seq_stats: torch.Tensor,
        seq_emb: torch.Tensor,
        cur_item_idx: torch.Tensor,
        cur_domain_idx: torch.Tensor,
        hist_item_idx: torch.Tensor,
        hist_click: torch.Tensor,
        hist_mask: torch.Tensor,
    ) -> torch.Tensor:
        cur_item_vec = self.item_embedding(cur_item_idx)
        cur_domain_vec = self.domain_embedding(cur_domain_idx)
        hist_item_vec = self.item_embedding(hist_item_idx)
        din_feat = self._build_din_interest(cur_item_vec, cur_domain_vec, hist_item_vec, hist_click, hist_mask)
        final_input = torch.cat([base_feat, seq_stats, seq_emb, din_feat], dim=1)
        return self.head(final_input).squeeze(1)
