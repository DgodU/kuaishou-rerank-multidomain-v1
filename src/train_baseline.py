import argparse
import random
import time
from datetime import datetime

import numpy as np
import pandas as pd
from src.data.kuairand_loader import KuaiRandDataLoader
from src.models.baseline import build_baseline_model
from src.training.metrics import evaluate_binary_classification
from src.training.preprocess import prepare_frame
from src.utils.cache import build_cache_path, digest_index_like, load_frame, make_cache_key, save_frame, save_json_metadata
from src.utils.config import load_config
from src.utils.io import write_json
from src.utils.logger import setup_logger


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--log-file", default=None)
    args = parser.parse_args()

    logger = setup_logger("train_baseline", log_file=args.log_file)
    t0 = time.time()
    logger.info("[start] baseline training started")
    logger.info("[config] config path: %s", args.config)

    config = load_config(args.config)
    time_col = config["features"].get("time_col", "time_ms")
    data_cfg = config["data"]
    train_logs = data_cfg.get("train_logs") or ([] if not data_cfg.get("train_log") else [data_cfg["train_log"]])
    valid_logs = data_cfg.get("valid_logs") or ([] if not data_cfg.get("valid_log") else [data_cfg["valid_log"]])
    test_logs = data_cfg.get("test_logs") or ([] if not data_cfg.get("test_log") else [data_cfg["test_log"]])
    explicit_split = bool(train_logs and valid_logs and test_logs)
    logger.info(
        "[config] max_train_rows=%s, max_valid_rows=%s, test_size=%s",
        config["training"]["max_train_rows"],
        config["training"]["max_valid_rows"],
        config["training"]["test_size"],
    )

    set_seed(config["seed"])
    logger.info("[seed] seed set to %s", config["seed"])

    loader = KuaiRandDataLoader(config, logger=logger)
    dense_cols, categorical_cols = loader.get_feature_columns()
    logger.info("[feature] configured dense=%d, categorical=%d", len(dense_cols), len(categorical_cols))

    load_t0 = time.time()
    if explicit_split:
        logger.info("[data] loading explicit train/valid/test frames ...")
        train_df = loader.build_model_frame_from_logs(train_logs, max_rows=config["training"].get("max_train_rows"))
        valid_df = loader.build_model_frame_from_logs(valid_logs, max_rows=config["training"].get("max_valid_rows"))
        test_df = loader.build_model_frame_from_logs(test_logs, max_rows=config["training"].get("max_test_rows"))

        valid_split_cfg = data_cfg.get("explicit_valid_date_split", {})
        if bool(valid_split_cfg.get("enabled", False)):
            split_date_col = str(valid_split_cfg.get("date_col", "date"))
            train_end = int(valid_split_cfg["train_end"])
            valid_start = int(valid_split_cfg["valid_start"])
            if split_date_col not in valid_df.columns:
                raise ValueError(f"split_date_col={split_date_col} not found in valid_df columns")
            valid_dates = pd.to_numeric(valid_df[split_date_col], errors="coerce").fillna(0).astype(np.int64)
            valid_train_df = valid_df.loc[valid_dates <= train_end].copy()
            valid_eval_df = valid_df.loc[valid_dates >= valid_start].copy()
            logger.info(
                "[split] explicit valid-by-date split using %s: append_train_rows=%d, final_valid_rows=%d, train_end=%d, valid_start=%d",
                split_date_col,
                len(valid_train_df),
                len(valid_eval_df),
                train_end,
                valid_start,
            )
            train_df = pd.concat([train_df, valid_train_df], ignore_index=True)
            valid_df = valid_eval_df

        train_raw_df = train_df.copy()
        valid_raw_df = valid_df.copy()
        test_raw_df = test_df.copy()
        for frame in [train_raw_df, valid_raw_df, test_raw_df]:
            frame[time_col] = pd.to_numeric(frame[time_col], errors="coerce").fillna(0)
        logger.info(
            "[split] explicit train_rows=%d, valid_rows=%d, test_rows=%d",
            len(train_raw_df),
            len(valid_raw_df),
            len(test_raw_df),
        )
    else:
        logger.info("[data] loading train-only frame ...")
        train_df = loader.build_model_frame(
            data_cfg["train_log"],
            max_rows=config["training"]["max_train_rows"],
        )
        logger.info("[data] train frame ready, shape=%s, elapsed=%.2fs", train_df.shape, time.time() - load_t0)

        logger.info("[split] splitting train into train/eval by %s ...", time_col)
        split_df = train_df.copy()
        split_df[time_col] = pd.to_numeric(split_df[time_col], errors="coerce").fillna(0)
        time_values = split_df[time_col].values
        sorted_idx = np.argsort(time_values)
        split_pos = int(len(sorted_idx) * (1.0 - config["training"]["test_size"]))
        train_raw_df = split_df.iloc[sorted_idx[:split_pos]].copy()
        valid_raw_df = split_df.iloc[sorted_idx[split_pos:]].copy()
        test_raw_df = None
        logger.info(
            "[split] train_rows=%d, eval_rows=%d, valid_rows=%d",
            len(train_raw_df),
            len(valid_raw_df),
            0,
        )

    cache_cfg = config.get("cache", {})
    use_cache = bool(cache_cfg.get("enabled", True))
    feature_cache_key = make_cache_key(
        "baseline_features",
        {
            "train_logs": train_logs,
            "valid_logs": valid_logs,
            "test_logs": test_logs,
            "train_log": config["data"].get("train_log"),
            "max_train_rows": config["training"].get("max_train_rows"),
            "max_valid_rows": config["training"].get("max_valid_rows"),
            "max_test_rows": config["training"].get("max_test_rows"),
            "test_size": config["training"]["test_size"],
            "dense_cols": dense_cols,
            "categorical_cols": categorical_cols,
            "time_col": time_col,
            "target_col": loader.target_col,
            "seed": config["seed"],
            "train_idx_digest": digest_index_like(train_raw_df.index),
            "valid_idx_digest": digest_index_like(valid_raw_df.index),
            "test_idx_digest": digest_index_like(test_raw_df.index if test_raw_df is not None else []),
        },
    )
    train_frame_path = build_cache_path(config, "baseline", feature_cache_key + "_train_frame", ".csv.gz")
    valid_frame_path = build_cache_path(config, "baseline", feature_cache_key + "_valid_frame", ".csv.gz")
    test_frame_path = build_cache_path(config, "baseline", feature_cache_key + "_test_frame", ".csv.gz")
    meta_path = build_cache_path(config, "baseline", feature_cache_key + "_meta", ".json")

    cache_ready = use_cache and train_frame_path.exists() and valid_frame_path.exists() and (not explicit_split or test_frame_path.exists())
    if cache_ready:
        logger.info("[cache] loading baseline frames: %s", feature_cache_key)
        train_frame = load_frame(train_frame_path)
        valid_frame = load_frame(valid_frame_path)
        test_frame = load_frame(test_frame_path) if explicit_split and test_frame_path.exists() else None
        dense_cols = [col for col in dense_cols if col in train_frame.columns]
        categorical_cols = [col for col in categorical_cols if col in train_frame.columns]
    else:
        logger.info("[preprocess] preparing train/valid/test frames ...")
        train_frame, dense_cols, categorical_cols = prepare_frame(
            train_raw_df,
            loader.target_col,
            dense_cols,
            categorical_cols,
        )
        valid_frame, _, _ = prepare_frame(
            valid_raw_df,
            loader.target_col,
            dense_cols,
            categorical_cols,
        )
        if explicit_split:
            test_frame, _, _ = prepare_frame(
                test_raw_df,
                loader.target_col,
                dense_cols,
                categorical_cols,
            )
        else:
            test_frame = None
        if use_cache:
            save_frame(train_frame, train_frame_path)
            save_frame(valid_frame, valid_frame_path)
            if explicit_split and test_frame is not None:
                save_frame(test_frame, test_frame_path)
            save_json_metadata(
                meta_path,
                {
                    "feature_cache_key": feature_cache_key,
                    "train_rows": int(len(train_frame)),
                    "valid_rows": int(len(valid_frame)),
                    "test_rows": int(len(test_frame)) if test_frame is not None else 0,
                    "dense_cols": dense_cols,
                    "categorical_cols": categorical_cols,
                },
            )
            logger.info("[cache] saved baseline frames: %s", feature_cache_key)
    logger.info(
        "[preprocess] train prepared shape=%s, valid prepared shape=%s, test prepared shape=%s",
        train_frame.shape,
        valid_frame.shape,
        test_frame.shape if test_frame is not None else None,
    )
    logger.info("[feature] available dense=%d, categorical=%d", len(dense_cols), len(categorical_cols))

    feature_cols = dense_cols + categorical_cols
    model = build_baseline_model(
        dense_cols,
        categorical_cols,
        random_state=config["training"]["random_state"],
        class_weight=config["training"]["class_weight"],
        verbose=config["training"].get("verbose", 0),
    )

    logger.info("[train] model fitting started ...")
    train_t0 = time.time()
    model.fit(train_frame[feature_cols], train_frame[loader.target_col])
    logger.info("[train] model fitting done, elapsed=%.2fs", time.time() - train_t0)

    logger.info("[eval] predicting probabilities ...")
    valid_probs = model.predict_proba(valid_frame[feature_cols])[:, 1]
    test_probs = model.predict_proba(test_frame[feature_cols])[:, 1] if test_frame is not None else None

    logger.info("[eval] computing metrics ...")
    valid_metrics = evaluate_binary_classification(
        valid_frame[loader.target_col].to_numpy(),
        valid_probs,
        valid_raw_df.loc[valid_frame.index, loader.user_id_col].to_numpy(),
    )
    eval_metrics = None
    if test_frame is not None and test_probs is not None:
        eval_metrics = evaluate_binary_classification(
            test_frame[loader.target_col].to_numpy(),
            test_probs,
            test_raw_df.loc[test_frame.index, loader.user_id_col].to_numpy(),
        )
    metrics = {
        "run_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "train_rows": int(len(train_frame)),
        "test_rows": int(len(test_frame)) if test_frame is not None else 0,
        "valid_rows": int(len(valid_frame)),
        "test_metrics": eval_metrics,
        "valid_metrics": valid_metrics,
        "feature_count": len(feature_cols),
        "dense_feature_count": len(dense_cols),
        "categorical_feature_count": len(categorical_cols),
        "total_elapsed_sec": round(time.time() - t0, 2),
    }

    write_json(metrics, config["output"]["metrics_path"])
    logger.info("[result] metrics saved to: %s", config["output"]["metrics_path"])
    logger.info("[result] test=%s", metrics["test_metrics"])
    logger.info("[result] valid=%s", metrics["valid_metrics"])
    logger.info("[done] total elapsed=%.2fs", time.time() - t0)
    print(metrics)


if __name__ == "__main__":
    main()
