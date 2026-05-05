import math
from typing import Dict, List, Optional

import torch
import torch.nn as nn


class ADSStyleModel(nn.Module):
    """V3 ADS 风格基础模型，后续 V4/V5/V6 在此基础上增量扩展。"""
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
        pcrg_hidden_dim: Optional[int] = None,
        psrg_eta: float = 2.0,
    ):
        super().__init__()
        self.item_emb_dim = item_emb_dim
        self.pcrg_num_queries = max(1, int(pcrg_num_queries))
        self.pcrg_private_queries = max(0, self.pcrg_num_queries - 1)
        self.total_queries = self.pcrg_num_queries
        self.psrg_eta = float(psrg_eta)
        self.item_embedding = nn.Embedding(num_items, item_emb_dim, padding_idx=0)
        self.domain_embedding = nn.Embedding(num_domains, item_emb_dim, padding_idx=0)
        query_hidden_dim = int(pcrg_hidden_dim or psrg_hidden_dim)
        self.psrg_shared_weight = nn.Parameter(torch.empty(item_emb_dim, item_emb_dim))
        nn.init.xavier_uniform_(self.psrg_shared_weight)
        self.sequence_weight_gen = nn.Sequential(
            nn.Linear(item_emb_dim, psrg_hidden_dim),
            nn.ReLU(),
            nn.Linear(psrg_hidden_dim, item_emb_dim * item_emb_dim),
            nn.Sigmoid(),
        )
        self.sequence_bias_gen = nn.Sequential(
            nn.Linear(item_emb_dim, psrg_hidden_dim),
            nn.ReLU(),
            nn.Linear(psrg_hidden_dim, item_emb_dim),
        )
        self.shared_query_proj = nn.Linear(item_emb_dim, item_emb_dim)
        self.query_gen = None
        if self.pcrg_private_queries > 0:
            self.query_gen = nn.Sequential(
                nn.Linear(item_emb_dim * 2, query_hidden_dim),
                nn.ReLU(),
                nn.Linear(query_hidden_dim, self.pcrg_private_queries * item_emb_dim),
                nn.Sigmoid(),
            )
        self.sqrt_item_dim = math.sqrt(float(item_emb_dim))
        self.ads_feature_dim = self.total_queries * item_emb_dim + self.total_queries * 4 + 1
        self.feature_dim = base_dim + seq_dim + self.ads_feature_dim
        self.head = self.build_mlp(self.feature_dim, hidden_units, dropout)

    @staticmethod
    def build_mlp(input_dim: int, hidden_units: List[int], dropout: float) -> nn.Sequential:
        """构建最终点击率预测用的 MLP 头部。"""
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
        """将当前 item、当前 domain 与历史 item 索引映射为 embedding。"""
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
        del seq_stats, hist_item_idx
        batch_size = hist_item_vec.size(0)
        private_weight = self.sequence_weight_gen(cur_domain_vec).view(batch_size, self.item_emb_dim, self.item_emb_dim)
        generated_weight = self.psrg_eta * self.psrg_shared_weight.unsqueeze(0) * private_weight
        generated_bias = self.sequence_bias_gen(cur_domain_vec)
        personalized_seq = torch.bmm(hist_item_vec, generated_weight.transpose(1, 2)) + generated_bias.unsqueeze(1)
        return personalized_seq * hist_mask.unsqueeze(-1)

    def build_queries(
        self,
        cur_item_vec: torch.Tensor,
        cur_domain_vec: torch.Tensor,
    ) -> torch.Tensor:
        shared_query = self.shared_query_proj(cur_item_vec).unsqueeze(1)
        if self.query_gen is None:
            return shared_query
        private_query = self.query_gen(torch.cat([cur_item_vec, cur_domain_vec], dim=1))
        private_query = private_query.view(cur_item_vec.size(0), self.pcrg_private_queries, self.item_emb_dim)
        return torch.cat([shared_query, private_query], dim=1)

    def build_ads_features(
        self,
        cur_item_vec: torch.Tensor,
        cur_domain_vec: torch.Tensor,
        remap_hist: torch.Tensor,
        hist_click: torch.Tensor,
        hist_mask: torch.Tensor,
    ) -> torch.Tensor:
        queries = self.build_queries(cur_item_vec, cur_domain_vec)
        logits = torch.bmm(queries, remap_hist.transpose(1, 2)) / self.sqrt_item_dim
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
        """产出 V3 层的完整特征块，供当前版本或后续版本继续拼接。"""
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
        """将最终拼接好的特征送入头部网络得到 logits。"""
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
