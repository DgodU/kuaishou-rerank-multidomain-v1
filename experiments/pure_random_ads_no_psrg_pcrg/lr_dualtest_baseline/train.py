import argparse
import random
import time
from datetime import datetime
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.data.kuairand_loader import KuaiRandDataLoader
from src.models.baseline import build_baseline_model
from src.training.common import time_based_split_indices
from src.training.metrics import evaluate_binary_classification
from src.training.preprocess import prepare_frame
from src.utils.config import load_config
from src.utils.io import write_json
from src.utils.logger import setup_logger


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def _as_log_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value if str(v).strip()]
    return [str(value)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--log-file", default=None)
    args = parser.parse_args()

    logger = setup_logger("pure_random_lr_dualtest", log_file=args.log_file)
    t0 = time.time()
    logger.info("[start] pure_random_lr_dualtest training started")
    logger.info("[config] config path: %s", args.config)

    config: Dict[str, Any] = load_config(args.config)
    set_seed(int(config["seed"]))

    data_cfg = config["data"]
    time_col = config["features"].get("time_col", "time_ms")
    train_logs = _as_log_list(data_cfg.get("train_logs") or data_cfg.get("train_log"))
    standard_test_logs = _as_log_list(data_cfg.get("standard_test_logs") or data_cfg.get("standard_test_log"))
    random_test_logs = _as_log_list(data_cfg.get("random_test_logs") or data_cfg.get("random_test_log"))
    if not train_logs or not standard_test_logs or not random_test_logs:
        raise ValueError("train_logs, standard_test_log(s), random_test_log(s) must all be provided")

    loader = KuaiRandDataLoader(config, logger=logger)
    dense_cols, categorical_cols = loader.get_feature_columns()

    logger.info("[data] loading dual-test merged frames ...")
    train_df = loader.build_model_frame_from_logs(train_logs, max_rows=config["training"].get("max_train_rows"))
    standard_test_df = loader.build_model_frame_from_logs(
        standard_test_logs,
        max_rows=config["training"].get("max_standard_test_rows"),
    )
    random_test_df = loader.build_model_frame_from_logs(
        random_test_logs,
        max_rows=config["training"].get("max_random_test_rows"),
    )

    train_core = train_df.copy()
    train_core[time_col] = pd.to_numeric(train_core[time_col], errors="coerce").fillna(0)
    train_idx, valid_idx = time_based_split_indices(
        train_core[time_col].to_numpy(),
        float(config["training"]["test_size"]),
    )
    train_raw = train_core.iloc[train_idx].copy().reset_index(drop=True)
    valid_raw = train_core.iloc[valid_idx].copy().reset_index(drop=True)
    standard_test_raw = standard_test_df.copy().reset_index(drop=True)
    random_test_raw = random_test_df.copy().reset_index(drop=True)

    logger.info(
        "[split] train_rows=%d, valid_rows=%d, standard_test_rows=%d, random_test_rows=%d",
        len(train_raw),
        len(valid_raw),
        len(standard_test_raw),
        len(random_test_raw),
    )

    train_frame, dense_cols, categorical_cols = prepare_frame(
        train_raw,
        loader.target_col,
        dense_cols,
        categorical_cols,
    )
    valid_frame, _, _ = prepare_frame(
        valid_raw,
        loader.target_col,
        dense_cols,
        categorical_cols,
    )
    standard_test_frame, _, _ = prepare_frame(
        standard_test_raw,
        loader.target_col,
        dense_cols,
        categorical_cols,
    )
    random_test_frame, _, _ = prepare_frame(
        random_test_raw,
        loader.target_col,
        dense_cols,
        categorical_cols,
    )

    feature_cols = dense_cols + categorical_cols
    model = build_baseline_model(
        dense_cols,
        categorical_cols,
        random_state=int(config["training"]["random_state"]),
        class_weight=config["training"].get("class_weight"),
        verbose=int(config["training"].get("verbose", 0)),
    )

    logger.info("[train] model fitting started ...")
    train_t0 = time.time()
    model.fit(train_frame[feature_cols], train_frame[loader.target_col])
    logger.info("[train] model fitting done, elapsed=%.2fs", time.time() - train_t0)

    valid_probs = model.predict_proba(valid_frame[feature_cols])[:, 1]
    standard_test_probs = model.predict_proba(standard_test_frame[feature_cols])[:, 1]
    random_test_probs = model.predict_proba(random_test_frame[feature_cols])[:, 1]

    valid_metrics = evaluate_binary_classification(
        valid_frame[loader.target_col].to_numpy(),
        valid_probs,
        valid_raw.loc[valid_frame.index, loader.user_id_col].to_numpy(),
    )
    standard_test_metrics = evaluate_binary_classification(
        standard_test_frame[loader.target_col].to_numpy(),
        standard_test_probs,
        standard_test_raw.loc[standard_test_frame.index, loader.user_id_col].to_numpy(),
    )
    random_test_metrics = evaluate_binary_classification(
        random_test_frame[loader.target_col].to_numpy(),
        random_test_probs,
        random_test_raw.loc[random_test_frame.index, loader.user_id_col].to_numpy(),
    )

    metrics = {
        "run_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model": "lr_dualtest_baseline",
        "train_rows": int(len(train_frame)),
        "valid_rows": int(len(valid_frame)),
        "standard_test_rows": int(len(standard_test_frame)),
        "random_test_rows": int(len(random_test_frame)),
        "feature_count": len(feature_cols),
        "dense_feature_count": len(dense_cols),
        "categorical_feature_count": len(categorical_cols),
        "valid_metrics": valid_metrics,
        "standard_test_metrics": standard_test_metrics,
        "random_test_metrics": random_test_metrics,
        "total_elapsed_sec": round(time.time() - t0, 2),
    }

    write_json(metrics, config["output"]["metrics_path"])
    logger.info("[result] metrics saved to: %s", config["output"]["metrics_path"])
    logger.info("[result] valid=%s", valid_metrics)
    logger.info("[result] standard_test=%s", standard_test_metrics)
    logger.info("[result] random_test=%s", random_test_metrics)
    logger.info("[done] total elapsed=%.2fs", time.time() - t0)


if __name__ == "__main__":
    main()
