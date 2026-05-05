import torch

from src.models.v6_multimodal_simtier import V6MultimodalSimTierModel
from src.training.ads_runner import run_ads_family_training
from src.training.feature_blocks import build_item_multimodal_matrix


def build_model(config, device, base_train, seq_train_pack, item_to_idx, domain_to_idx, train_df, valid_df):
    ads_cfg = config["ads"]
    mm_cfg = config.get("multimodal", {})
    mm_matrix = build_item_multimodal_matrix(
        train_df,
        valid_df,
        config["features"]["item_id_col"],
        item_to_idx,
        int(mm_cfg.get("hash_dim", 2048)),
        int(mm_cfg.get("svd_dim", 24)),
        list(mm_cfg.get("text_cols", ["tag", "music_id", "music_type", "video_type", "upload_type"])),
    )
    return V6MultimodalSimTierModel(
        num_items=len(item_to_idx),
        num_domains=len(domain_to_idx),
        base_dim=base_train.shape[1],
        seq_dim=seq_train_pack["seq_stats"].shape[1],
        item_emb_dim=int(ads_cfg["item_emb_dim"]),
        psrg_hidden_dim=int(ads_cfg["psrg_hidden_dim"]),
        pcrg_num_queries=int(ads_cfg.get("pcrg_private_queries", max(0, int(ads_cfg["pcrg_num_queries"]) - 1)) + 1),
        hidden_units=list(config["model"]["hidden_units"]),
        dropout=float(config["model"].get("dropout", 0.1)),
        transformer_layers=int(config["model"].get("transformer_layers", 2)),
        transformer_heads=int(config["model"].get("transformer_heads", 4)),
        transformer_ff_dim=int(config["model"].get("transformer_ff_dim", 128)),
        mbc_group_num=int(config["model"].get("mbc_group_num", 8)),
        mbc_cross_layers=int(config["model"].get("mbc_cross_layers", 2)),
        mbc_cross_rank=int(config["model"].get("mbc_cross_rank", 16)),
        mbc_branch_dim=int(config["model"].get("mbc_branch_dim", 32)),
        multimodal_matrix=mm_matrix,
        multimodal_scale=float(mm_cfg.get("scale", 1.0)),
        multimodal_trainable=bool(mm_cfg.get("trainable", False)),
        pcrg_hidden_dim=int(ads_cfg.get("pcrg_hidden_dim", ads_cfg["psrg_hidden_dim"])),
        psrg_eta=float(ads_cfg.get("psrg_eta", 2.0)),
    ).to(device)


def extra_metrics(context):
    model = context["model"]
    return {
        "ads_feature_dim": int(model.ads_feature_dim),
        "feature_dim": int(model.feature_dim),
        "mbc_input_dim": int(model.mbc_input_dim),
        "multimodal_feature_dim": int(model.multimodal_output_dim),
    }


def main() -> None:
    run_ads_family_training(
        script_name="train_v6_multimodal_simtier_torch",
        start_message="[start] V6 Multimodal-SimTier PyTorch training started",
        model_builder=build_model,
        extra_metric_builder=extra_metrics,
    )


if __name__ == "__main__":
    main()
