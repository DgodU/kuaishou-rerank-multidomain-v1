import torch

from src.models.baseline_ads_no_psrgpcrg import BaselineADSNoPSRGPCRGModel
from src.training.ads_runner import run_ads_family_training


def build_model(config, device, base_train, seq_train_pack, item_to_idx, domain_to_idx, train_df, valid_df):
    del train_df, valid_df
    ads_cfg = config["ads"]
    return BaselineADSNoPSRGPCRGModel(
        num_items=len(item_to_idx),
        num_domains=len(domain_to_idx),
        base_dim=base_train.shape[1],
        seq_dim=seq_train_pack["seq_stats"].shape[1],
        item_emb_dim=int(ads_cfg["item_emb_dim"]),
        hidden_units=list(config["model"]["hidden_units"]),
        dropout=float(config["model"].get("dropout", 0.1)),
    ).to(device)


def extra_metrics(context):
    model = context["model"]
    return {
        "ads_feature_dim": int(model.ads_feature_dim),
        "ads_total_queries": int(model.total_queries),
    }


def main() -> None:
    run_ads_family_training(
        script_name="train_baseline_no_seqemb_torch",
        start_message="[start] Baseline No-SeqEmb (No-PSRG/PCRG, no Hash+SVD seq embedding) PyTorch training started",
        model_builder=build_model,
        extra_metric_builder=extra_metrics,
    )


if __name__ == "__main__":
    main()
