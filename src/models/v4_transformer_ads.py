from typing import Dict, List

import torch
import torch.nn as nn

from src.models.v3_ads import ADSStyleModel


class V4TransformerADSModel(ADSStyleModel):
    """V4 在 V3 的 ADS 基础上增加 Transformer 兴趣编码与目标注意力。"""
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
            pcrg_hidden_dim=pcrg_hidden_dim,
            psrg_eta=psrg_eta,
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=item_emb_dim,
            nhead=transformer_heads,
            dim_feedforward=transformer_ff_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.interest_encoder = nn.TransformerEncoder(encoder_layer, num_layers=transformer_layers)
        self.target_attn = nn.MultiheadAttention(
            embed_dim=item_emb_dim,
            num_heads=transformer_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.interest_ffn = nn.Sequential(
            nn.Linear(item_emb_dim, item_emb_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(item_emb_dim * 2, item_emb_dim),
            nn.ReLU(),
        )
        self.feature_dim = self.feature_dim + item_emb_dim * 2
        self.head = self.build_mlp(self.feature_dim, hidden_units, dropout)

    def build_interest_features(
        self,
        cur_item_vec: torch.Tensor,
        cur_domain_vec: torch.Tensor,
        remap_hist: torch.Tensor,
        hist_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """对个性化历史序列做 Transformer 编码，并抽取目标兴趣特征。"""
        hist_mask_unsq = hist_mask.unsqueeze(-1)
        hist_padding_mask = hist_mask <= 0.0
        encoded_hist = self.interest_encoder(remap_hist, src_key_padding_mask=hist_padding_mask)
        encoded_hist = encoded_hist * hist_mask_unsq
        target_query = (cur_item_vec + cur_domain_vec).unsqueeze(1)
        attn_out, _ = self.target_attn(
            query=target_query,
            key=encoded_hist,
            value=encoded_hist,
            key_padding_mask=hist_padding_mask,
            need_weights=False,
        )
        target_interest = attn_out.squeeze(1)
        refined_interest = self.interest_ffn(target_interest)
        return {
            "encoded_hist": encoded_hist,
            "target_interest": target_interest,
            "refined_interest": refined_interest,
        }

    def extract_v4_features(
        self,
        base_feat: torch.Tensor,
        seq_stats: torch.Tensor,
        cur_item_idx: torch.Tensor,
        cur_domain_idx: torch.Tensor,
        hist_item_idx: torch.Tensor,
        hist_click: torch.Tensor,
        hist_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """在 V3 特征块之上拼接 V4 新增的目标兴趣与精炼兴趣表示。"""
        features = self.extract_v3_features(
            base_feat,
            seq_stats,
            cur_item_idx,
            cur_domain_idx,
            hist_item_idx,
            hist_click,
            hist_mask,
        )
        interest = self.build_interest_features(
            features["cur_item_vec"],
            features["cur_domain_vec"],
            features["remap_hist"],
            hist_mask,
        )
        final_input = torch.cat(
            [features["final_input"], interest["target_interest"], interest["refined_interest"]],
            dim=1,
        )
        features.update(interest)
        features["final_input"] = final_input
        return features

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
        return self.score_logits(features["final_input"])
