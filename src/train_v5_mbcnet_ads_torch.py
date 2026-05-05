import torch

from src.models.v5_mbcnet_ads import V5MBCNetADSModel
from src.training.ads_runner import run_ads_family_training


def build_model(config, device, base_train, seq_train_pack, item_to_idx, domain_to_idx, train_df, valid_df):
    ads_cfg = config["ads"]
    return V5MBCNetADSModel(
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
        pcrg_hidden_dim=int(ads_cfg.get("pcrg_hidden_dim", ads_cfg["psrg_hidden_dim"])),
        psrg_eta=float(ads_cfg.get("psrg_eta", 2.0)),
    ).to(device)


def extra_metrics(context):
    model = context["model"]
    return {
        "ads_feature_dim": int(model.ads_feature_dim),
        "feature_dim": int(model.feature_dim),
        "mbc_input_dim": int(model.mbc_input_dim),
    }


def main() -> None:
    run_ads_family_training(
        script_name="train_v5_mbcnet_ads_torch",
        start_message="[start] V5 MBCNet-ADS PyTorch training started",
        model_builder=build_model,
        extra_metric_builder=extra_metrics,
    )


if __name__ == "__main__":
    main()
