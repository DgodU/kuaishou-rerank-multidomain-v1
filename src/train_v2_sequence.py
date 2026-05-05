import argparse
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier

from src.data.kuairand_loader import KuaiRandDataLoader
from src.training.common import set_random_seed, time_based_split_indices
from src.training.feature_blocks import available_columns, build_sequence_features, fit_hash_svd_embeddings, prepare_tabular_features
from src.training.metrics import evaluate_binary_classification
from src.utils.cache import build_cache_path, digest_index_like, load_array_bundle, load_frame, make_cache_key, save_array_bundle, save_frame, save_json_metadata
from src.utils.config import load_config
from src.utils.io import write_json
from src.utils.logger import setup_logger


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--log-file", default=None)
    args = parser.parse_args()

    logger = setup_logger("train_v2_sequence", log_file=args.log_file)
    t0 = time.time()
    logger.info("[start] V2 sequence training started")

    config = load_config(args.config)
    set_random_seed(int(config["seed"]), include_torch=False)

    user_col = config["features"]["user_id_col"]
    item_col = config["features"]["item_id_col"]
    domain_col = config["features"]["domain_col"]
    time_col = config["features"].get("time_col", "time_ms")
    target_col = config["data"]["target"]
    data_cfg = config["data"]
    train_logs = data_cfg.get("train_logs") or ([] if not data_cfg.get("train_log") else [data_cfg["train_log"]])
    valid_logs = data_cfg.get("valid_logs") or ([] if not data_cfg.get("valid_log") else [data_cfg["valid_log"]])
    test_logs = data_cfg.get("test_logs") or ([] if not data_cfg.get("test_log") else [data_cfg["test_log"]])
    explicit_split = bool(train_logs and valid_logs and test_logs)

    loader = KuaiRandDataLoader(config, logger=logger)
    dense_cols, categorical_cols = loader.get_feature_columns()
    required_cols = [user_col, item_col, domain_col, time_col, target_col]
    if explicit_split:
        logger.info("[data] loading explicit train/valid/test merged tables ...")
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

        logger.info("[data] train_shape=%s, valid_shape=%s, test_shape=%s", train_df.shape, valid_df.shape, test_df.shape)
        feature_cols = available_columns(train_df, dense_cols + categorical_cols)
        train_raw_core = train_df[list(dict.fromkeys(required_cols + feature_cols))].dropna(subset=[target_col]).copy()
        valid_raw_core = valid_df[list(dict.fromkeys(required_cols + feature_cols))].dropna(subset=[target_col]).copy()
        test_raw_core = test_df[list(dict.fromkeys(required_cols + feature_cols))].dropna(subset=[target_col]).copy()
        for frame in [train_raw_core, valid_raw_core, test_raw_core]:
            frame[time_col] = pd.to_numeric(frame[time_col], errors="coerce").fillna(0)
        logger.info("[split] explicit train_rows=%d, valid_rows=%d, test_rows=%d", len(train_raw_core), len(valid_raw_core), len(test_raw_core))
    else:
        logger.info("[data] loading train-only merged table ...")
        train_df = loader.build_model_frame(data_cfg["train_log"], max_rows=config["training"]["max_train_rows"])
        logger.info("[data] train_shape=%s", train_df.shape)

        feature_cols = available_columns(train_df, dense_cols + categorical_cols)
        full_core = train_df[list(dict.fromkeys(required_cols + feature_cols))].dropna(subset=[target_col]).copy()
        full_core[time_col] = pd.to_numeric(full_core[time_col], errors="coerce").fillna(0)
        train_idx, eval_idx = time_based_split_indices(full_core[time_col].to_numpy(), float(config["training"]["test_size"]))
        train_raw_core = full_core.iloc[train_idx].copy()
        valid_raw_core = full_core.iloc[eval_idx].copy()
        test_raw_core = None
        logger.info("[split] train_rows=%d, eval_rows=%d, valid_rows=%d", len(train_raw_core), len(valid_raw_core), 0)

    hash_dim = int(config["model"]["hash_dim"])
    svd_dim = int(config["model"]["svd_dim"])
    cache_cfg = config.get("cache", {})
    use_cache = bool(cache_cfg.get("enabled", True))
    feature_cache_key = make_cache_key(
        "v2_features",
        {
            "cache_schema_version": 2,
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
            "target_col": target_col,
            "max_seq_len": config["sequence"]["max_seq_len"],
            "hash_dim": hash_dim,
            "svd_dim": svd_dim,
            "seed": config["seed"],
            "train_idx_digest": digest_index_like(train_raw_core.index),
            "valid_idx_digest": digest_index_like(valid_raw_core.index),
            "test_idx_digest": digest_index_like(test_raw_core.index if test_raw_core is not None else []),
        },
    )
    train_core_path = build_cache_path(config, "v2", feature_cache_key + "_train_core", ".csv.gz")
    valid_core_path = build_cache_path(config, "v2", feature_cache_key + "_valid_core", ".csv.gz")
    test_core_path = build_cache_path(config, "v2", feature_cache_key + "_test_core", ".csv.gz")
    base_path = build_cache_path(config, "v2", feature_cache_key + "_base", ".npz")
    seq_path = build_cache_path(config, "v2", feature_cache_key + "_seq", ".npz")
    emb_path = build_cache_path(config, "v2", feature_cache_key + "_emb", ".npz")
    meta_path = build_cache_path(config, "v2", feature_cache_key + "_meta", ".json")

    cache_ready = use_cache and all(path.exists() for path in [train_core_path, valid_core_path, base_path, seq_path, emb_path]) and (not explicit_split or test_core_path.exists())
    if cache_ready:
        logger.info("[cache] loading V2 features: %s", feature_cache_key)
        train_core = load_frame(train_core_path)
        valid_core = load_frame(valid_core_path)
        test_core = load_frame(test_core_path) if explicit_split and test_core_path.exists() else None
        base_bundle = load_array_bundle(base_path)
        seq_bundle = load_array_bundle(seq_path)
        emb_bundle = load_array_bundle(emb_path)
        base_train = base_bundle["base_train"]
        base_valid = base_bundle["base_valid"]
        base_test = base_bundle.get("base_test") if explicit_split else None
        seq_train = seq_bundle["seq_train"]
        seq_valid = seq_bundle["seq_valid"]
        seq_test = seq_bundle.get("seq_test") if explicit_split else None
        emb_train = emb_bundle["emb_train"]
        emb_valid = emb_bundle["emb_valid"]
        emb_test = emb_bundle.get("emb_test") if explicit_split else None
        dense_used = available_columns(train_core, dense_cols)
        cat_used = available_columns(train_core, categorical_cols)
    else:
        train_core, valid_core, base_train, base_valid, dense_used, cat_used = prepare_tabular_features(
            train_raw_core,
            valid_raw_core,
            dense_cols,
            categorical_cols,
            target_col,
            passthrough_cols=[user_col, item_col, domain_col, time_col],
        )
        if explicit_split:
            _, test_core, _, base_test, _, _ = prepare_tabular_features(
                train_raw_core,
                test_raw_core,
                dense_cols,
                categorical_cols,
                target_col,
                passthrough_cols=[user_col, item_col, domain_col, time_col],
            )
        else:
            test_core = None
            base_test = None

        max_seq_len = int(config["sequence"]["max_seq_len"])
        logger.info("[sequence] building history features (max_seq_len=%d) ...", max_seq_len)
        seq_train, text_train, state = build_sequence_features(train_core, user_col, item_col, domain_col, time_col, target_col, max_seq_len=max_seq_len)
        seq_valid, text_valid, state_after_valid = build_sequence_features(valid_core, user_col, item_col, domain_col, time_col, target_col, max_seq_len=max_seq_len, history_state=state)
        if explicit_split:
            seq_test, text_test, _ = build_sequence_features(test_core, user_col, item_col, domain_col, time_col, target_col, max_seq_len=max_seq_len, history_state=state_after_valid)
        else:
            seq_test = None
            text_test = None
        logger.info("[sequence] avg_hist_len train=%.2f, valid=%.2f, test=%.2f", float(seq_train[:, 0].mean()) if len(seq_train) else 0.0, float(seq_valid[:, 0].mean()) if len(seq_valid) else 0.0, float(seq_test[:, 0].mean()) if seq_test is not None and len(seq_test) else 0.0)

        logger.info("[feature] fitting train-only HashingVectorizer/SVD, hash_dim=%d, svd_dim=%d", hash_dim, svd_dim)
        emb_train, emb_valid = fit_hash_svd_embeddings(text_train, text_valid, hash_dim, svd_dim, int(config["seed"]))
        if explicit_split:
            _, emb_test = fit_hash_svd_embeddings(text_train, text_test, hash_dim, svd_dim, int(config["seed"]))
        else:
            emb_test = None
        if use_cache:
            save_frame(train_core, train_core_path)
            save_frame(valid_core, valid_core_path)
            if explicit_split and test_core is not None:
                save_frame(test_core, test_core_path)
            if explicit_split and base_test is not None:
                save_array_bundle(base_path, base_train=base_train, base_valid=base_valid, base_test=base_test)
            else:
                save_array_bundle(base_path, base_train=base_train, base_valid=base_valid)
            if explicit_split and seq_test is not None:
                save_array_bundle(seq_path, seq_train=seq_train, seq_valid=seq_valid, seq_test=seq_test)
            else:
                save_array_bundle(seq_path, seq_train=seq_train, seq_valid=seq_valid)
            if explicit_split and emb_test is not None:
                save_array_bundle(emb_path, emb_train=emb_train, emb_valid=emb_valid, emb_test=emb_test)
            else:
                save_array_bundle(emb_path, emb_train=emb_train, emb_valid=emb_valid)
            save_json_metadata(
                meta_path,
                {
                    "feature_cache_key": feature_cache_key,
                    "train_rows": int(len(train_core)),
                    "valid_rows": int(len(valid_core)),
                    "test_rows": int(len(test_core)) if test_core is not None else 0,
                    "hash_dim": hash_dim,
                    "svd_dim": svd_dim,
                },
            )
            logger.info("[cache] saved V2 features: %s", feature_cache_key)

    x_train_all = np.concatenate([base_train, seq_train, emb_train], axis=1).astype(np.float32)
    x_valid = np.concatenate([base_valid, seq_valid, emb_valid], axis=1).astype(np.float32)
    x_test = np.concatenate([base_test, seq_test, emb_test], axis=1).astype(np.float32) if explicit_split and base_test is not None and seq_test is not None and emb_test is not None else None

    y_train = train_core[target_col].to_numpy(dtype=np.int32)
    y_valid = valid_core[target_col].to_numpy(dtype=np.int32)
    y_test = test_core[target_col].to_numpy(dtype=np.int32) if test_core is not None else None
    train_users = train_core[user_col].to_numpy()
    valid_users = valid_core[user_col].to_numpy()
    test_users = test_core[user_col].to_numpy() if test_core is not None else None

    logger.info("[train] rows train=%d, valid=%d, test=%d, feature_dim=%d", len(y_train), len(y_valid), len(y_test) if y_test is not None else 0, x_train_all.shape[1])
    hidden_units = tuple(config["model"]["hidden_units"])
    model = MLPClassifier(
        hidden_layer_sizes=hidden_units,
        activation="relu",
        learning_rate_init=float(config["model"]["learning_rate_init"]),
        batch_size=int(config["model"]["batch_size"]),
        max_iter=int(config["model"]["max_iter"]),
        early_stopping=bool(config["model"]["early_stopping"]),
        n_iter_no_change=int(config["model"]["n_iter_no_change"]),
        random_state=int(config["seed"]),
        verbose=False,
    )
    train_t0 = time.time()
    model.fit(x_train_all, y_train)
    logger.info("[train] model fitting done, elapsed=%.2fs, n_iter=%d", time.time() - train_t0, model.n_iter_)

    valid_prob = model.predict_proba(x_valid)[:, 1]
    test_prob = model.predict_proba(x_test)[:, 1] if x_test is not None else None
    metrics = {
        "run_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model": config["model"]["name"],
        "train_rows": int(len(y_train)),
        "test_rows": int(len(y_test)) if y_test is not None else 0,
        "valid_rows": int(len(y_valid)),
        "feature_dim": int(x_train_all.shape[1]),
        "dense_feature_count": len(dense_used),
        "categorical_feature_count": len(cat_used),
        "sequence_stat_dim": int(seq_train.shape[1]),
        "sequence_embedding_dim": int(emb_train.shape[1]),
        "test_metrics": evaluate_binary_classification(y_test, test_prob, test_users) if y_test is not None and test_prob is not None and test_users is not None else None,
        "valid_metrics": evaluate_binary_classification(y_valid, valid_prob, valid_users),
        "total_elapsed_sec": round(time.time() - t0, 2),
    }
    write_json(metrics, config["output"]["metrics_path"])
    logger.info("[result] metrics saved to: %s", config["output"]["metrics_path"])
    logger.info("[result] test=%s", metrics["test_metrics"])
    logger.info("[result] valid=%s", metrics["valid_metrics"])
    logger.info("[done] total elapsed=%.2fs", time.time() - t0)


if __name__ == "__main__":
    main()
