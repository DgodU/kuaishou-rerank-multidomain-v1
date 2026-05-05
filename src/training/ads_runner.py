from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from contextlib import nullcontext
from typing import Any, Callable, Dict, List, Optional, Tuple

import copy
import gc

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.data.kuairand_loader import KuaiRandDataLoader
from src.training.common import build_loss_bundle, build_scheduler_bundle, resolve_device, set_random_seed, time_based_split_indices
from src.training.feature_blocks import (
    available_columns,
    build_train_only_id_map,
    build_sequence_tensors,
    fit_hash_svd_embeddings,
    prepare_tabular_features,
    slice_sequence_pack,
)
from src.training.metrics import evaluate_binary_classification
from src.utils.cache import (
    build_cache_path,
    default_checkpoint_path,
    digest_index_like,
    load_array_bundle,
    load_frame,
    load_torch_checkpoint,
    make_cache_key,
    save_array_bundle,
    save_frame,
    save_json_metadata,
    save_torch_checkpoint,
)
from src.utils.checkpoint_chain import finalize_checkpoint_chain, prepare_checkpoint_chain
from src.utils.config import load_config
from src.utils.io import write_json
from src.utils.logger import setup_logger


class ADSDataset(Dataset):
    """ADS 系列通用数据集，将 numpy 特征块封装为训练 batch。"""
    def __init__(
        self,
        base_feat: np.ndarray,
        seq_stats: np.ndarray,
        cur_item_idx: np.ndarray,
        cur_domain_idx: np.ndarray,
        hist_item_idx: np.ndarray,
        hist_click: np.ndarray,
        hist_mask: np.ndarray,
        labels: np.ndarray,
        users: np.ndarray,
    ):
        self.base_feat = torch.from_numpy(base_feat).float()
        self.seq_stats = torch.from_numpy(seq_stats).float()
        self.cur_item_idx = torch.from_numpy(cur_item_idx).long()
        self.cur_domain_idx = torch.from_numpy(cur_domain_idx).long()
        self.hist_item_idx = torch.from_numpy(hist_item_idx).long()
        self.hist_click = torch.from_numpy(hist_click).float()
        self.hist_mask = torch.from_numpy(hist_mask).float()
        self.labels = torch.from_numpy(labels).float()
        self.users = users

    def __len__(self) -> int:
        return self.labels.shape[0]

    def __getitem__(self, idx: int):
        return {
            "base_feat": self.base_feat[idx],
            "seq_stats": self.seq_stats[idx],
            "cur_item_idx": self.cur_item_idx[idx],
            "cur_domain_idx": self.cur_domain_idx[idx],
            "hist_item_idx": self.hist_item_idx[idx],
            "hist_click": self.hist_click[idx],
            "hist_mask": self.hist_mask[idx],
            "label": self.labels[idx],
            "user": self.users[idx],
        }


@dataclass
class ADSRunArtifacts:
    config: Dict[str, Any]
    device: torch.device
    model: nn.Module
    metrics: Dict[str, Any]
    logger: Any


def configure_runtime(training_cfg: Dict[str, Any], device: torch.device, logger=None) -> None:
    if device.type != "cuda":
        return
    allow_tf32 = bool(training_cfg.get("allow_tf32", True))
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32
    cudnn_benchmark = bool(training_cfg.get("cudnn_benchmark", True))
    torch.backends.cudnn.benchmark = cudnn_benchmark
    matmul_precision = str(training_cfg.get("float32_matmul_precision", "high"))
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision(matmul_precision)
    if logger is not None:
        logger.info(
            "[runtime] cuda strategy: allow_tf32=%s, cudnn_benchmark=%s, float32_matmul_precision=%s",
            allow_tf32,
            cudnn_benchmark,
            matmul_precision,
        )


def resolve_amp_dtype(training_cfg: Dict[str, Any]) -> torch.dtype:
    amp_dtype = str(training_cfg.get("amp_dtype", "float16")).lower()
    if amp_dtype == "bfloat16":
        return torch.bfloat16
    return torch.float16


def to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    """将 batch 中除 user 外的张量移动到目标设备。"""
    out: Dict[str, torch.Tensor] = {}
    for k, v in batch.items():
        out[k] = v if k == "user" else v.to(device, non_blocking=True)
    return out


def compute_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    loss_type: str,
    criterion: Optional[nn.Module],
    focal_alpha: float,
    focal_gamma: float,
) -> torch.Tensor:
    """统一封装 BCE / Focal 两类二分类损失的计算逻辑。"""
    if loss_type == "focal":
        bce = nn.functional.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        probs = torch.sigmoid(logits)
        pt = labels * probs + (1.0 - labels) * (1.0 - probs)
        alpha_t = labels * focal_alpha + (1.0 - labels) * (1.0 - focal_alpha)
        return (alpha_t * ((1.0 - pt) ** focal_gamma) * bce).mean()
    if criterion is None:
        raise ValueError("criterion must not be None for non-focal loss")
    return criterion(logits, labels)


@torch.no_grad()
def predict_with_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """用统一推理流程收集 labels、预测概率与用户 id。"""
    model.eval()
    amp_enabled = bool(device.type == "cuda" and getattr(loader, "amp_enabled", False))
    amp_dtype = getattr(loader, "amp_dtype", torch.float16)
    probs = []
    labels = []
    users = []
    for batch in loader:
        batch = to_device(batch, device)
        amp_ctx = torch.autocast(device_type=device.type, dtype=amp_dtype) if amp_enabled else nullcontext()
        with amp_ctx:
            logits = model(
                batch["base_feat"],
                batch["seq_stats"],
                batch["cur_item_idx"],
                batch["cur_domain_idx"],
                batch["hist_item_idx"],
                batch["hist_click"],
                batch["hist_mask"],
            )
        probs.append(torch.sigmoid(logits).detach().cpu().numpy())
        labels.append(batch["label"].detach().cpu().numpy())
        users.append(np.asarray(batch["user"]))
    return np.concatenate(labels), np.concatenate(probs), np.concatenate(users)


def _as_log_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v) for v in value if str(v)]
    if isinstance(value, str) and value:
        return [value]
    return []


def run_ads_family_training(
    script_name: str,
    start_message: str,
    model_builder: Callable[..., nn.Module],
    extra_metric_builder: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
) -> ADSRunArtifacts:
    """执行 ADS 家族版本共享的数据准备、训练、评估与指标落盘流程。"""
    import argparse
    import time

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--log-file", default=None)
    args = parser.parse_args()

    logger = setup_logger(script_name, log_file=args.log_file)
    t0 = time.time()
    logger.info(start_message)
    config = load_config(args.config)
    if script_name == "train_baseline_no_seqemb_torch":
        config.setdefault("cache", {})["enabled"] = False
        logger.info("[cache] disabled for %s, forcing from-scratch feature/sequence rebuild", script_name)
    set_random_seed(int(config["seed"]))
    checkpoint_state = prepare_checkpoint_chain(config, logger=logger)

    user_col = config["features"]["user_id_col"]
    item_col = config["features"]["item_id_col"]
    domain_col = config["features"]["domain_col"]
    time_col = config["features"].get("time_col", "time_ms")
    target_col = config["data"]["target"]
    device = resolve_device(config["training"], logger=logger)
    configure_runtime(config["training"], device, logger=logger)

    loader = KuaiRandDataLoader(config, logger=logger)
    dense_cols, categorical_cols = loader.get_feature_columns()
    cache_cfg = config.get("cache", {})
    use_cache = bool(cache_cfg.get("enabled", True))
    data_cfg = config["data"]
    train_logs = _as_log_list(data_cfg.get("train_logs"))
    if not train_logs and data_cfg.get("train_log"):
        train_logs = [str(data_cfg["train_log"])]
    valid_logs = _as_log_list(data_cfg.get("valid_logs") or data_cfg.get("valid_log"))
    test_logs = _as_log_list(data_cfg.get("test_logs") or data_cfg.get("test_log"))
    standard_test_logs = _as_log_list(data_cfg.get("standard_test_logs") or data_cfg.get("standard_test_log"))
    random_test_logs = _as_log_list(data_cfg.get("random_test_logs") or data_cfg.get("random_test_log"))
    if not random_test_logs:
        random_test_logs = list(test_logs)

    standard_test_df = None
    random_test_df = None

    dual_test_split = bool(train_logs and standard_test_logs and random_test_logs)
    explicit_split = bool(train_logs and valid_logs and test_logs and not dual_test_split)
    if dual_test_split:
        logger.info("[data] loading train + standard_test + random_test merged tables ...")
        train_df = loader.build_model_frame_from_logs(train_logs, max_rows=config["training"].get("max_train_rows"))
        standard_test_df = loader.build_model_frame_from_logs(standard_test_logs, max_rows=config["training"].get("max_test_rows"))
        random_test_df = loader.build_model_frame_from_logs(random_test_logs, max_rows=config["training"].get("max_test_rows"))
        valid_df = None
        test_df = random_test_df

        required_cols = [user_col, item_col, domain_col, time_col, target_col]
        feature_cols = available_columns(train_df, dense_cols + categorical_cols)
        full_core = train_df[list(dict.fromkeys(required_cols + feature_cols))].dropna(subset=[target_col]).copy()
        full_core[time_col] = pd.to_numeric(full_core[time_col], errors="coerce").fillna(0)
        train_idx, valid_idx = time_based_split_indices(full_core[time_col].to_numpy(), float(config["training"]["test_size"]))
        train_raw_core = full_core.iloc[train_idx].copy()
        valid_raw_core = full_core.iloc[valid_idx].copy()
        standard_test_raw_core = standard_test_df[list(dict.fromkeys(required_cols + feature_cols))].dropna(subset=[target_col]).copy()
        random_test_raw_core = random_test_df[list(dict.fromkeys(required_cols + feature_cols))].dropna(subset=[target_col]).copy()
        for frame in [train_raw_core, valid_raw_core, standard_test_raw_core, random_test_raw_core]:
            frame[time_col] = pd.to_numeric(frame[time_col], errors="coerce").fillna(0)
        test_raw_core = random_test_raw_core
        logger.info(
            "[split] train_rows=%d, valid_rows=%d, standard_test_rows=%d, random_test_rows=%d",
            len(train_raw_core),
            len(valid_raw_core),
            len(standard_test_raw_core),
            len(random_test_raw_core),
        )
    elif explicit_split:
        logger.info("[data] loading explicit train/valid/test merged tables ...")
        train_df = loader.build_model_frame_from_logs(train_logs, max_rows=config["training"].get("max_train_rows"))
        valid_df = loader.build_model_frame_from_logs(valid_logs, max_rows=config["training"].get("max_valid_rows"))
        test_df = loader.build_model_frame_from_logs(test_logs, max_rows=config["training"].get("max_test_rows"))
        standard_test_df = None
        random_test_df = test_df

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

        required_cols = [user_col, item_col, domain_col, time_col, target_col]
        feature_cols = available_columns(train_df, dense_cols + categorical_cols)
        train_raw_core = train_df[list(dict.fromkeys(required_cols + feature_cols))].dropna(subset=[target_col]).copy()
        valid_raw_core = valid_df[list(dict.fromkeys(required_cols + feature_cols))].dropna(subset=[target_col]).copy()
        test_raw_core = test_df[list(dict.fromkeys(required_cols + feature_cols))].dropna(subset=[target_col]).copy()
        standard_test_raw_core = None
        random_test_raw_core = test_raw_core
        for frame in [train_raw_core, valid_raw_core, test_raw_core]:
            frame[time_col] = pd.to_numeric(frame[time_col], errors="coerce").fillna(0)
        logger.info("[split] explicit train_rows=%d, valid_rows=%d, random_test_rows=%d", len(train_raw_core), len(valid_raw_core), len(test_raw_core))
    else:
        logger.info("[data] loading train-only merged table ...")
        train_df = loader.build_model_frame(data_cfg["train_log"], max_rows=config["training"]["max_train_rows"])
        valid_df = None
        test_df = None
        standard_test_df = None
        random_test_df = None
        logger.info("[data] train_shape=%s", train_df.shape)

        required_cols = [user_col, item_col, domain_col, time_col, target_col]
        feature_cols = available_columns(train_df, dense_cols + categorical_cols)
        full_core = train_df[list(dict.fromkeys(required_cols + feature_cols))].dropna(subset=[target_col]).copy()
        full_core[time_col] = pd.to_numeric(full_core[time_col], errors="coerce").fillna(0)
        train_idx, eval_idx = time_based_split_indices(full_core[time_col].to_numpy(), float(config["training"]["test_size"]))
        train_raw_core = full_core.iloc[train_idx].copy()
        valid_raw_core = full_core.iloc[eval_idx].copy()
        test_raw_core = None
        standard_test_raw_core = None
        random_test_raw_core = None
        logger.info("[split] train_rows=%d, eval_rows=%d, standard_test_rows=0, random_test_rows=0", len(train_raw_core), len(valid_raw_core))

    hash_dim = int(config["model"].get("hash_dim", 4096))
    svd_dim = int(config["model"].get("svd_dim", 64))
    disable_seq_embedding = bool(config["model"].get("disable_seq_embedding", False))
    if disable_seq_embedding:
        logger.info("[feature] disable_seq_embedding=True, skipping HashingVectorizer+SVD on sequence texts")
    feature_cache_key = make_cache_key(
        "ads_family_features",
        {
            "cache_schema_version": 4,
            "train_logs": train_logs,
            "valid_logs": valid_logs,
            "test_logs": test_logs,
            "standard_test_logs": standard_test_logs,
            "random_test_logs": random_test_logs,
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
            "progress_log_every": config["sequence"].get("progress_log_every", 200000),
            "hash_dim": hash_dim,
            "svd_dim": svd_dim,
            "disable_seq_embedding": disable_seq_embedding,
            "seed": config["seed"],
            "train_idx_digest": digest_index_like(train_raw_core.index),
            "valid_idx_digest": digest_index_like(valid_raw_core.index),
            "standard_test_idx_digest": digest_index_like(standard_test_raw_core.index if standard_test_raw_core is not None else []),
            "random_test_idx_digest": digest_index_like(random_test_raw_core.index if random_test_raw_core is not None else []),
        },
    )
    train_core_path = build_cache_path(config, "ads_family", feature_cache_key + "_train_core", ".csv.gz")
    valid_core_path = build_cache_path(config, "ads_family", feature_cache_key + "_valid_core", ".csv.gz")
    standard_test_core_path = build_cache_path(config, "ads_family", feature_cache_key + "_standard_test_core", ".csv.gz")
    random_test_core_path = build_cache_path(config, "ads_family", feature_cache_key + "_random_test_core", ".csv.gz")
    base_path = build_cache_path(config, "ads_family", feature_cache_key + "_base", ".npz")
    seq_train_path = build_cache_path(config, "ads_family", feature_cache_key + "_seq_train", ".npz")
    seq_valid_path = build_cache_path(config, "ads_family", feature_cache_key + "_seq_valid", ".npz")
    seq_standard_test_path = build_cache_path(config, "ads_family", feature_cache_key + "_seq_standard_test", ".npz")
    seq_random_test_path = build_cache_path(config, "ads_family", feature_cache_key + "_seq_random_test", ".npz")
    emb_path = build_cache_path(config, "ads_family", feature_cache_key + "_emb", ".npz")
    meta_path = build_cache_path(config, "ads_family", feature_cache_key + "_meta", ".json")

    required_cache_paths = [train_core_path, valid_core_path, base_path, seq_train_path, seq_valid_path]
    if standard_test_raw_core is not None:
        required_cache_paths.extend([standard_test_core_path, seq_standard_test_path])
    if random_test_raw_core is not None:
        required_cache_paths.extend([random_test_core_path, seq_random_test_path])
    if not disable_seq_embedding:
        required_cache_paths.append(emb_path)
    cache_ready = use_cache and all(path.exists() for path in required_cache_paths)
    if cache_ready:
        try:
            logger.info("[cache] loading ads family features: %s", feature_cache_key)
            train_core = load_frame(train_core_path)
            valid_core = load_frame(valid_core_path)
            standard_test_core = load_frame(standard_test_core_path) if standard_test_core_path.exists() else None
            random_test_core = load_frame(random_test_core_path) if random_test_core_path.exists() else None
            test_core = random_test_core
            base_bundle = load_array_bundle(base_path)
            seq_train_pack = load_array_bundle(seq_train_path)
            seq_valid_pack = load_array_bundle(seq_valid_path)
            seq_standard_test_pack = load_array_bundle(seq_standard_test_path) if seq_standard_test_path.exists() else None
            seq_random_test_pack = load_array_bundle(seq_random_test_path) if seq_random_test_path.exists() else None
            seq_test_pack = seq_random_test_pack
            base_train = base_bundle["base_train"]
            base_valid = base_bundle["base_valid"]
            base_standard_test = base_bundle.get("base_standard_test")
            base_random_test = base_bundle.get("base_random_test")
            base_test = base_random_test
            if disable_seq_embedding:
                emb_train = None
                emb_valid = None
                emb_standard_test = None
                emb_random_test = None
                emb_test = None
            else:
                emb_bundle = load_array_bundle(emb_path)
                emb_train = emb_bundle["emb_train"]
                emb_valid = emb_bundle["emb_valid"]
                emb_standard_test = emb_bundle.get("emb_standard_test")
                emb_random_test = emb_bundle.get("emb_random_test")
                emb_test = emb_random_test
            dense_used = available_columns(train_core, dense_cols)
            cat_used = available_columns(train_core, categorical_cols)
            if not explicit_split:
                del full_core
            del train_raw_core, valid_raw_core, standard_test_raw_core, random_test_raw_core, test_raw_core
            gc.collect()
        except Exception as exc:
            logger.warning("[cache] failed to load ads family features, will rebuild: %s, error=%s", feature_cache_key, exc)
            for path in [train_core_path, valid_core_path, standard_test_core_path, random_test_core_path, base_path, seq_train_path, seq_valid_path, seq_standard_test_path, seq_random_test_path, emb_path, meta_path]:
                path.unlink(missing_ok=True)
            cache_ready = False
    if not cache_ready:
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
            standard_test_core = None
            random_test_core = test_core
            base_standard_test = None
            base_random_test = base_test
        elif dual_test_split:
            _, standard_test_core, _, base_standard_test, _, _ = prepare_tabular_features(
                train_raw_core,
                standard_test_raw_core,
                dense_cols,
                categorical_cols,
                target_col,
                passthrough_cols=[user_col, item_col, domain_col, time_col],
            )
            _, random_test_core, _, base_random_test, _, _ = prepare_tabular_features(
                train_raw_core,
                random_test_raw_core,
                dense_cols,
                categorical_cols,
                target_col,
                passthrough_cols=[user_col, item_col, domain_col, time_col],
            )
            test_core = random_test_core
            base_test = base_random_test
        else:
            test_core = None
            standard_test_core = None
            random_test_core = None
            base_test = None
            base_standard_test = None
            base_random_test = None
        if not explicit_split:
            del full_core
        del train_raw_core, valid_raw_core, standard_test_raw_core, random_test_raw_core, test_raw_core
        gc.collect()
        item_to_idx = build_train_only_id_map(train_core, item_col)
        domain_to_idx = build_train_only_id_map(train_core, domain_col)
        logger.info("[ads] train-only item_vocab=%d, domain_vocab=%d", len(item_to_idx), len(domain_to_idx))
        max_seq_len = int(config["sequence"]["max_seq_len"])
        progress_every = int(config["sequence"].get("progress_log_every", 200000))
        logger.info("[sequence] building train/valid/standard_test/random_test sequence tensors (max_seq_len=%d) ...", max_seq_len)
        seq_train_pack, history_state = build_sequence_tensors(
            train_core,
            user_col,
            item_col,
            domain_col,
            time_col,
            target_col,
            max_seq_len,
            item_to_idx,
            domain_to_idx,
            logger,
            progress_every,
        )
        seq_valid_pack, history_after_valid = build_sequence_tensors(
            valid_core,
            user_col,
            item_col,
            domain_col,
            time_col,
            target_col,
            max_seq_len,
            item_to_idx,
            domain_to_idx,
            logger,
            progress_every,
            history_state=history_state,
        )
        if explicit_split:
            seq_random_test_pack, _ = build_sequence_tensors(
                test_core,
                user_col,
                item_col,
                domain_col,
                time_col,
                target_col,
                max_seq_len,
                item_to_idx,
                domain_to_idx,
                logger,
                progress_every,
                history_state=history_after_valid,
            )
            seq_standard_test_pack = None
            seq_test_pack = seq_random_test_pack
        elif dual_test_split:
            seq_standard_test_pack, _ = build_sequence_tensors(
                standard_test_core,
                user_col,
                item_col,
                domain_col,
                time_col,
                target_col,
                max_seq_len,
                item_to_idx,
                domain_to_idx,
                logger,
                progress_every,
                history_state=copy.deepcopy(history_after_valid),
            )
            seq_random_test_pack, _ = build_sequence_tensors(
                random_test_core,
                user_col,
                item_col,
                domain_col,
                time_col,
                target_col,
                max_seq_len,
                item_to_idx,
                domain_to_idx,
                logger,
                progress_every,
                history_state=copy.deepcopy(history_after_valid),
            )
            seq_test_pack = seq_random_test_pack
        else:
            seq_standard_test_pack = None
            seq_random_test_pack = None
            seq_test_pack = None
        del history_state, history_after_valid
        gc.collect()
        if disable_seq_embedding:
            logger.info("[feature] skipping HashingVectorizer/SVD because disable_seq_embedding=True")
            emb_train = None
            emb_valid = None
            emb_standard_test = None
            emb_random_test = None
            emb_test = None
            base_train = base_train.astype(np.float32)
            base_valid = base_valid.astype(np.float32)
            if base_standard_test is not None:
                base_standard_test = base_standard_test.astype(np.float32)
            if base_random_test is not None:
                base_random_test = base_random_test.astype(np.float32)
            if base_test is not None:
                base_test = base_test.astype(np.float32)
        else:
            logger.info("[feature] fitting train-only HashingVectorizer/SVD, hash_dim=%d, svd_dim=%d", hash_dim, svd_dim)
            emb_train, emb_valid = fit_hash_svd_embeddings(seq_train_pack["seq_texts"], seq_valid_pack["seq_texts"], hash_dim, svd_dim, int(config["seed"]))
            base_train = np.concatenate([base_train, emb_train], axis=1).astype(np.float32)
            base_valid = np.concatenate([base_valid, emb_valid], axis=1).astype(np.float32)
            if seq_standard_test_pack is not None and base_standard_test is not None:
                _, emb_standard_test = fit_hash_svd_embeddings(seq_train_pack["seq_texts"], seq_standard_test_pack["seq_texts"], hash_dim, svd_dim, int(config["seed"]))
                base_standard_test = np.concatenate([base_standard_test, emb_standard_test], axis=1).astype(np.float32)
            else:
                emb_standard_test = None
            if seq_random_test_pack is not None and base_random_test is not None:
                _, emb_random_test = fit_hash_svd_embeddings(seq_train_pack["seq_texts"], seq_random_test_pack["seq_texts"], hash_dim, svd_dim, int(config["seed"]))
                base_random_test = np.concatenate([base_random_test, emb_random_test], axis=1).astype(np.float32)
            else:
                emb_random_test = None
            emb_test = emb_random_test
            base_test = base_random_test
        if use_cache:
            save_frame(train_core, train_core_path)
            save_frame(valid_core, valid_core_path)
            if standard_test_core is not None:
                save_frame(standard_test_core, standard_test_core_path)
            if random_test_core is not None:
                save_frame(random_test_core, random_test_core_path)
            save_array_bundle(
                base_path,
                base_train=base_train,
                base_valid=base_valid,
                **({"base_standard_test": base_standard_test} if base_standard_test is not None else {}),
                **({"base_random_test": base_random_test} if base_random_test is not None else {}),
            )
            save_array_bundle(seq_train_path, **{k: v for k, v in seq_train_pack.items() if k != "seq_texts"})
            save_array_bundle(seq_valid_path, **{k: v for k, v in seq_valid_pack.items() if k != "seq_texts"})
            if seq_standard_test_pack is not None:
                save_array_bundle(seq_standard_test_path, **{k: v for k, v in seq_standard_test_pack.items() if k != "seq_texts"})
            if seq_random_test_pack is not None:
                save_array_bundle(seq_random_test_path, **{k: v for k, v in seq_random_test_pack.items() if k != "seq_texts"})
            if not disable_seq_embedding:
                save_array_bundle(
                    emb_path,
                    emb_train=emb_train,
                    emb_valid=emb_valid,
                    **({"emb_standard_test": emb_standard_test} if emb_standard_test is not None else {}),
                    **({"emb_random_test": emb_random_test} if emb_random_test is not None else {}),
                )
            save_json_metadata(
                meta_path,
                {
                    "feature_cache_key": feature_cache_key,
                    "train_rows": int(len(train_core)),
                    "valid_rows": int(len(valid_core)),
                    "standard_test_rows": int(len(standard_test_core)) if standard_test_core is not None else 0,
                    "random_test_rows": int(len(random_test_core)) if random_test_core is not None else 0,
                    "hash_dim": hash_dim,
                    "svd_dim": svd_dim,
                },
            )
            logger.info("[cache] saved ads family features: %s", feature_cache_key)

    item_to_idx = build_train_only_id_map(train_core, item_col)
    domain_to_idx = build_train_only_id_map(train_core, domain_col)
    logger.info("[ads] train-only item_vocab=%d, domain_vocab=%d", len(item_to_idx), len(domain_to_idx))

    y_train = train_core[target_col].to_numpy(dtype=np.float32)
    y_valid = valid_core[target_col].to_numpy(dtype=np.float32)
    y_standard_test = standard_test_core[target_col].to_numpy(dtype=np.float32) if standard_test_core is not None else None
    y_random_test = random_test_core[target_col].to_numpy(dtype=np.float32) if random_test_core is not None else None
    y_test = y_random_test
    train_users = train_core[user_col].to_numpy()
    valid_users = valid_core[user_col].to_numpy()
    standard_test_users = standard_test_core[user_col].to_numpy() if standard_test_core is not None else None
    random_test_users = random_test_core[user_col].to_numpy() if random_test_core is not None else None
    test_users = random_test_users
    train_pack = slice_sequence_pack(seq_train_pack)
    valid_pack = slice_sequence_pack(seq_valid_pack)
    standard_test_pack = slice_sequence_pack(seq_standard_test_pack) if seq_standard_test_pack is not None else None
    random_test_pack = slice_sequence_pack(seq_random_test_pack) if seq_random_test_pack is not None else None
    test_pack = random_test_pack

    train_dataset = ADSDataset(base_train, train_pack["seq_stats"], train_pack["cur_item_idx"], train_pack["cur_domain_idx"], train_pack["hist_item_idx"], train_pack["hist_click"], train_pack["hist_mask"], y_train, train_users)
    valid_dataset = ADSDataset(base_valid, valid_pack["seq_stats"], valid_pack["cur_item_idx"], valid_pack["cur_domain_idx"], valid_pack["hist_item_idx"], valid_pack["hist_click"], valid_pack["hist_mask"], y_valid, valid_users)
    standard_test_dataset = ADSDataset(base_standard_test, standard_test_pack["seq_stats"], standard_test_pack["cur_item_idx"], standard_test_pack["cur_domain_idx"], standard_test_pack["hist_item_idx"], standard_test_pack["hist_click"], standard_test_pack["hist_mask"], y_standard_test, standard_test_users) if standard_test_pack is not None and base_standard_test is not None and y_standard_test is not None and standard_test_users is not None else None
    random_test_dataset = ADSDataset(base_random_test, random_test_pack["seq_stats"], random_test_pack["cur_item_idx"], random_test_pack["cur_domain_idx"], random_test_pack["hist_item_idx"], random_test_pack["hist_click"], random_test_pack["hist_mask"], y_random_test, random_test_users) if random_test_pack is not None and base_random_test is not None and y_random_test is not None and random_test_users is not None else None
    test_dataset = random_test_dataset

    batch_size = int(config["training"].get("batch_size", 2048))
    eval_batch_size = int(config["training"].get("eval_batch_size", batch_size))
    num_workers = int(config["training"].get("num_workers", 4))
    pin_memory = bool(device.type == "cuda")
    persistent_workers = bool(num_workers > 0 and config["training"].get("persistent_workers", True))
    prefetch_factor = int(config["training"].get("prefetch_factor", 4))
    loader_kwargs = {
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = persistent_workers
        loader_kwargs["prefetch_factor"] = prefetch_factor
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, **loader_kwargs)
    valid_loader = DataLoader(valid_dataset, batch_size=eval_batch_size, shuffle=False, **loader_kwargs)
    standard_test_loader = DataLoader(standard_test_dataset, batch_size=eval_batch_size, shuffle=False, **loader_kwargs) if standard_test_dataset is not None else None
    random_test_loader = DataLoader(random_test_dataset, batch_size=eval_batch_size, shuffle=False, **loader_kwargs) if random_test_dataset is not None else None
    test_loader = random_test_loader
    amp_enabled = bool(device.type == "cuda" and config["training"].get("amp", False))
    amp_dtype = resolve_amp_dtype(config["training"])
    train_loader.amp_enabled = amp_enabled
    train_loader.amp_dtype = amp_dtype
    valid_loader.amp_enabled = amp_enabled
    valid_loader.amp_dtype = amp_dtype
    if standard_test_loader is not None:
        standard_test_loader.amp_enabled = amp_enabled
        standard_test_loader.amp_dtype = amp_dtype
    if random_test_loader is not None:
        random_test_loader.amp_enabled = amp_enabled
        random_test_loader.amp_dtype = amp_dtype
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    train_source_df = None
    valid_source_df = None
    if "multimodal" in config:
        mm_cfg = config.get("multimodal", {})
        mm_text_cols = [c for c in mm_cfg.get("text_cols", ["tag", "music_id", "music_type", "video_type", "upload_type"]) if c in train_df.columns]
        mm_keep_cols = list(dict.fromkeys([item_col] + mm_text_cols))
        train_source_df = train_df.loc[train_core.index, mm_keep_cols].copy()
        if valid_df is not None:
            valid_source_df = valid_df.loc[valid_core.index, mm_keep_cols].copy()
        else:
            valid_source_df = train_df.loc[valid_core.index, mm_keep_cols].copy()
    del train_df
    if valid_df is not None:
        del valid_df
    if test_df is not None:
        del test_df
    gc.collect()
    model = model_builder(config=config, device=device, base_train=base_train, seq_train_pack=seq_train_pack, item_to_idx=item_to_idx, domain_to_idx=domain_to_idx, train_df=train_source_df, valid_df=valid_source_df)
    init_checkpoint = checkpoint_state.get("resolved_init_checkpoint")
    if init_checkpoint:
        load_torch_checkpoint(model, Path(init_checkpoint), device, logger=logger)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["model"].get("learning_rate", 8e-4)), weight_decay=float(config["model"].get("weight_decay", 1e-4)))
    loss_bundle = build_loss_bundle(config.get("loss", {}), float(np.mean(y_train)), device)
    scheduler_bundle = build_scheduler_bundle(optimizer, config["training"], len(train_loader))
    max_grad_norm = float(config["training"].get("max_grad_norm", 0.0))
    max_epochs = int(config["training"].get("max_epochs", 10))
    early_stop_patience = int(config["training"].get("early_stop_patience", 3))

    logger.info(
        "[train] rows train=%d, valid=%d, standard_test=%d, random_test=%d, base_dim=%d, seq_dim=%d, batch_size=%d, eval_batch_size=%d, num_workers=%d, persistent_workers=%s, prefetch_factor=%s, amp=%s, amp_dtype=%s",
        len(train_dataset),
        len(valid_dataset),
        len(standard_test_dataset) if standard_test_dataset is not None else 0,
        len(random_test_dataset) if random_test_dataset is not None else 0,
        base_train.shape[1],
        seq_train_pack["seq_stats"].shape[1],
        batch_size,
        eval_batch_size,
        num_workers,
        persistent_workers,
        prefetch_factor if num_workers > 0 else None,
        amp_enabled,
        str(amp_dtype).replace("torch.", ""),
    )
    best_eval_auc = -1.0
    best_state = None
    no_improve = 0
    train_t0 = time.time()
    for epoch in range(1, max_epochs + 1):
        model.train()
        epoch_loss = 0.0
        total = 0
        for batch in train_loader:
            batch = to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            amp_ctx = torch.autocast(device_type=device.type, dtype=amp_dtype) if amp_enabled else nullcontext()
            with amp_ctx:
                logits = model(batch["base_feat"], batch["seq_stats"], batch["cur_item_idx"], batch["cur_domain_idx"], batch["hist_item_idx"], batch["hist_click"], batch["hist_mask"])
                loss = compute_loss(logits, batch["label"], loss_bundle.loss_type, loss_bundle.criterion, loss_bundle.focal_alpha, loss_bundle.focal_gamma)
            scaler.scale(loss).backward()
            if max_grad_norm > 0.0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            if scheduler_bundle.scheduler is not None:
                scheduler_bundle.scheduler.step()
            bs = batch["label"].shape[0]
            epoch_loss += float(loss.item()) * bs
            total += bs
        valid_y_pred, valid_prob_pred, valid_user_pred = predict_with_loader(model, valid_loader, device)
        valid_metrics = evaluate_binary_classification(valid_y_pred, valid_prob_pred, valid_user_pred)
        logger.info("[train] epoch=%d/%d loss=%.6f valid_auc=%.6f valid_gauc=%.6f valid_logloss=%.6f", epoch, max_epochs, epoch_loss / max(1, total), valid_metrics["auc"], valid_metrics["gauc"], valid_metrics["logloss"])
        if valid_metrics["auc"] > best_eval_auc:
            best_eval_auc = valid_metrics["auc"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= early_stop_patience:
                logger.info("[train] early stopping triggered at epoch=%d", epoch)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    logger.info("[train] model fitting done, elapsed=%.2fs", time.time() - train_t0)
    valid_y_pred, valid_prob_pred, valid_user_pred = predict_with_loader(model, valid_loader, device)
    final_valid_metrics = evaluate_binary_classification(valid_y_pred, valid_prob_pred, valid_user_pred)
    final_standard_test_metrics = None
    if standard_test_loader is not None:
        standard_test_y_pred, standard_test_prob_pred, standard_test_user_pred = predict_with_loader(model, standard_test_loader, device)
        final_standard_test_metrics = evaluate_binary_classification(standard_test_y_pred, standard_test_prob_pred, standard_test_user_pred)
    final_random_test_metrics = None
    if random_test_loader is not None:
        random_test_y_pred, random_test_prob_pred, random_test_user_pred = predict_with_loader(model, random_test_loader, device)
        final_random_test_metrics = evaluate_binary_classification(random_test_y_pred, random_test_prob_pred, random_test_user_pred)

    checkpoint_path = Path(checkpoint_state.get("checkpoint_path") or default_checkpoint_path(config))
    save_torch_checkpoint(
        model,
        checkpoint_path,
        metadata={
            "model": config["model"]["name"],
            "best_valid_auc": float(best_eval_auc),
            "dataset_signature": checkpoint_state.get("dataset_signature"),
            "chain_group": checkpoint_state.get("chain_group"),
            "chain_stage": checkpoint_state.get("chain_stage"),
        },
    )
    checkpoint_state["checkpoint_path"] = checkpoint_path
    finalize_checkpoint_chain(checkpoint_state, logger=logger)
    logger.info("[result] checkpoint saved to: %s", checkpoint_path)

    metrics = {
        "run_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model": config["model"]["name"],
        "device": str(device),
        "train_rows": int(len(train_dataset)),
        "valid_rows": int(len(valid_dataset)),
        "standard_test_rows": int(len(standard_test_dataset)) if standard_test_dataset is not None else 0,
        "random_test_rows": int(len(random_test_dataset)) if random_test_dataset is not None else 0,
        "feature_dim": int(getattr(model, "feature_dim", base_train.shape[1] + seq_train_pack["seq_stats"].shape[1])),
        "dense_feature_count": len(dense_used),
        "categorical_feature_count": len(cat_used),
        "sequence_stat_dim": int(seq_train_pack["seq_stats"].shape[1]),
        "sequence_embedding_dim": 0 if disable_seq_embedding else int(svd_dim),
        "disable_seq_embedding": bool(disable_seq_embedding),
        "item_vocab_size": int(len(item_to_idx)),
        "domain_vocab_size": int(len(domain_to_idx)),
        "loss_type": loss_bundle.loss_type,
        "pos_weight": float(loss_bundle.pos_weight_value),
        "scheduler": scheduler_bundle.name,
        "max_grad_norm": float(max_grad_norm),
        "batch_size": int(batch_size),
        "eval_batch_size": int(eval_batch_size),
        "num_workers": int(num_workers),
        "persistent_workers": bool(persistent_workers),
        "prefetch_factor": int(prefetch_factor) if num_workers > 0 else None,
        "amp": bool(amp_enabled),
        "amp_dtype": str(amp_dtype).replace("torch.", "") if amp_enabled else None,
        "best_valid_auc": float(best_eval_auc),
        "init_checkpoint": str(init_checkpoint) if init_checkpoint else None,
        "checkpoint_path": str(checkpoint_path),
        "dataset_signature": checkpoint_state.get("dataset_signature"),
        "valid_metrics": final_valid_metrics,
        "standard_test_metrics": final_standard_test_metrics,
        "random_test_metrics": final_random_test_metrics,
        "total_elapsed_sec": round(time.time() - t0, 2),
    }
    context = {
        "config": config,
        "device": device,
        "model": model,
        "base_train": base_train,
        "seq_train_pack": seq_train_pack,
        "item_to_idx": item_to_idx,
        "domain_to_idx": domain_to_idx,
        "dense_used": dense_used,
        "cat_used": cat_used,
    }
    if extra_metric_builder is not None:
        metrics.update(extra_metric_builder(context))
    write_json(metrics, config["output"]["metrics_path"])
    logger.info("[result] metrics saved to: %s", config["output"]["metrics_path"])
    logger.info("[result] standard_test=%s", metrics["standard_test_metrics"])
    logger.info("[result] random_test=%s", metrics["random_test_metrics"])
    logger.info("[result] valid=%s", metrics["valid_metrics"])
    logger.info("[done] total elapsed=%.2fs", time.time() - t0)
    return ADSRunArtifacts(config=config, device=device, model=model, metrics=metrics, logger=logger)
