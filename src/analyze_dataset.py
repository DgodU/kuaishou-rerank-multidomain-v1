import argparse
import time
from typing import Dict

from src.data.kuairand_loader import KuaiRandDataLoader
from src.utils.config import load_config
from src.utils.io import write_json
from src.utils.logger import setup_logger


def build_summary(loader: KuaiRandDataLoader, sample_rows: int) -> Dict:
    tables = loader.load_raw_tables(sample_rows=sample_rows)
    train_log = tables["train_log"]
    valid_log = tables["valid_log"]
    user_features = tables["user_features"]
    item_features_basic = tables["item_features_basic"]
    item_features_stat = tables["item_features_stat"]
    dense_cols, categorical_cols = loader.get_feature_columns()
    summary = {
        "train_log_shape": list(train_log.shape),
        "valid_log_shape": list(valid_log.shape),
        "user_features_shape": list(user_features.shape),
        "item_features_basic_shape": list(item_features_basic.shape),
        "item_features_stat_shape": list(item_features_stat.shape),
        "train_log_columns": train_log.columns.tolist(),
        "user_feature_columns": user_features.columns.tolist(),
        "item_basic_columns": item_features_basic.columns.tolist(),
        "item_stat_columns": item_features_stat.columns.tolist(),
        "target_distribution_train": train_log[loader.target_col].value_counts(dropna=False).to_dict(),
        "target_distribution_valid": valid_log[loader.target_col].value_counts(dropna=False).to_dict(),
        "domain_distribution_train": train_log[loader.domain_col].value_counts(dropna=False).head(20).to_dict(),
        "dense_feature_count": len(dense_cols),
        "categorical_feature_count": len(categorical_cols),
        "configured_dense_features": dense_cols,
        "configured_categorical_features": categorical_cols,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--log-file", default=None)
    parser.add_argument("--sample-rows", type=int, default=None)
    args = parser.parse_args()

    logger = setup_logger("analyze_dataset", log_file=args.log_file)
    t0 = time.time()
    logger.info("[start] data analysis started")
    logger.info("[config] config path: %s", args.config)

    config = load_config(args.config)
    sample_rows = args.sample_rows if args.sample_rows is not None else config["data"].get("sample_rows")
    logger.info("[config] sample_rows=%s", sample_rows)

    loader = KuaiRandDataLoader(config, logger=logger)
    logger.info("[data] loading tables for summary ...")
    summary = build_summary(loader, sample_rows=sample_rows)

    write_json(summary, config["output"]["analysis_path"])
    logger.info("[result] analysis saved to: %s", config["output"]["analysis_path"])
    logger.info(
        "[result] train_shape=%s, valid_shape=%s, dense=%d, categorical=%d",
        summary["train_log_shape"],
        summary["valid_log_shape"],
        summary["dense_feature_count"],
        summary["categorical_feature_count"],
    )
    logger.info("[done] total elapsed=%.2fs", time.time() - t0)
    print(summary)


if __name__ == "__main__":
    main()
