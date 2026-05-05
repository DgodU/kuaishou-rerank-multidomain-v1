import argparse
import copy
import gc
import sys
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.din_dualtest_baseline.model import DINBaselineModel
from src.data.kuairand_loader import KuaiRandDataLoader
from src.training.common import build_loss_bundle, build_scheduler_bundle, resolve_device, set_random_seed, time_based_split_indices
from src.training.feature_blocks import available_columns, build_sequence_tensors, build_train_only_id_map, fit_hash_svd_embeddings, prepare_tabular_features
from src.training.metrics import evaluate_binary_classification
from src.utils.config import load_config
from src.utils.io import write_json
from src.utils.logger import setup_logger


class DINDataset(Dataset):
    def __init__(self, base_feat, seq_stats, seq_emb, seq_pack, labels, users):
        self.base_feat = torch.from_numpy(base_feat.astype(np.float32))
        self.seq_stats = torch.from_numpy(seq_stats.astype(np.float32))
        self.seq_emb = torch.from_numpy(seq_emb.astype(np.float32))
        self.cur_item_idx = torch.from_numpy(seq_pack["cur_item_idx"].astype(np.int64))
        self.cur_domain_idx = torch.from_numpy(seq_pack["cur_domain_idx"].astype(np.int64))
        self.hist_item_idx = torch.from_numpy(seq_pack["hist_item_idx"].astype(np.int64))
        self.hist_click = torch.from_numpy(seq_pack["hist_click"].astype(np.float32))
        self.hist_mask = torch.from_numpy(seq_pack["hist_mask"].astype(np.float32))
        self.labels = torch.from_numpy(labels.astype(np.float32))
        self.users = np.asarray(users)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "base_feat": self.base_feat[idx],
            "seq_stats": self.seq_stats[idx],
            "seq_emb": self.seq_emb[idx],
            "cur_item_idx": self.cur_item_idx[idx],
            "cur_domain_idx": self.cur_domain_idx[idx],
            "hist_item_idx": self.hist_item_idx[idx],
            "hist_click": self.hist_click[idx],
            "hist_mask": self.hist_mask[idx],
            "label": self.labels[idx],
            "user": self.users[idx],
        }


def to_device(batch, device):
    out = {}
    for k, v in batch.items():
        if k == "user":
            out[k] = v
        else:
            out[k] = v.to(device, non_blocking=True) if torch.is_tensor(v) else v
    return out


def compute_loss(logits, labels, loss_bundle):
    if loss_bundle.loss_type == "focal":
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        prob = torch.sigmoid(logits)
        pt = torch.where(labels > 0.5, prob, 1.0 - prob)
        alpha = torch.where(labels > 0.5, loss_bundle.focal_alpha, 1.0 - loss_bundle.focal_alpha)
        return (alpha * (1.0 - pt).pow(loss_bundle.focal_gamma) * bce).mean()
    return loss_bundle.criterion(logits, labels)


def predict(model, loader, device, amp_enabled, amp_dtype):
    model.eval()
    labels = []
    probs = []
    users = []
    with torch.inference_mode():
        for batch in loader:
            batch = to_device(batch, device)
            ctx = torch.autocast(device_type=device.type, dtype=amp_dtype) if amp_enabled else nullcontext()
            with ctx:
                logits = model(
                    batch["base_feat"],
                    batch["seq_stats"],
                    batch["seq_emb"],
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


def configure_runtime(training_cfg: Dict, device: torch.device, logger):
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = bool(training_cfg.get("allow_tf32", True))
        torch.backends.cudnn.allow_tf32 = bool(training_cfg.get("allow_tf32", True))
        torch.backends.cudnn.benchmark = bool(training_cfg.get("cudnn_benchmark", True))
        precision = training_cfg.get("float32_matmul_precision")
        if precision:
            torch.set_float32_matmul_precision(str(precision))
        logger.info("[runtime] cuda allow_tf32=%s cudnn_benchmark=%s", torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.benchmark)


def resolve_amp_dtype(training_cfg: Dict):
    dtype = str(training_cfg.get("amp_dtype", "float16")).lower()
    if dtype in {"bf16", "bfloat16"}:
        return torch.bfloat16
    return torch.float16


def _as_log_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value if str(v).strip()]
    return [str(value)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")))
    parser.add_argument("--log-file", default=None)
    args = parser.parse_args()

    logger = setup_logger("train_din_dualtest", log_file=args.log_file)
    t0 = time.time()
    config = load_config(args.config)
    set_random_seed(int(config["seed"]))
    device = resolve_device(config["training"], logger=logger)
    configure_runtime(config["training"], device, logger)

    data_cfg = config["data"]
    user_col = config["features"]["user_id_col"]
    item_col = config["features"]["item_id_col"]
    domain_col = config["features"]["domain_col"]
    time_col = config["features"].get("time_col", "time_ms")
    target_col = data_cfg["target"]

    train_logs = _as_log_list(data_cfg.get("train_logs") or data_cfg.get("train_log"))
    standard_test_logs = _as_log_list(data_cfg.get("standard_test_logs") or data_cfg.get("standard_test_log"))
    random_test_logs = _as_log_list(data_cfg.get("random_test_logs") or data_cfg.get("random_test_log"))
    if not train_logs or not standard_test_logs or not random_test_logs:
        raise ValueError("train_logs, standard_test_log(s), random_test_log(s) must all be provided")

    loader = KuaiRandDataLoader(config, logger=logger)
    dense_cols, categorical_cols = loader.get_feature_columns()

    logger.info("[data] loading train + standard_test + random_test merged tables ...")
    train_df = loader.build_model_frame_from_logs(train_logs, max_rows=config["training"].get("max_train_rows"))
    standard_test_df = loader.build_model_frame_from_logs(standard_test_logs, max_rows=config["training"].get("max_standard_test_rows"))
    random_test_df = loader.build_model_frame_from_logs(random_test_logs, max_rows=config["training"].get("max_random_test_rows"))

    required_cols = [user_col, item_col, domain_col, time_col, target_col]
    feature_cols = available_columns(train_df, dense_cols + categorical_cols)
    full_core = train_df[list(dict.fromkeys(required_cols + feature_cols))].dropna(subset=[target_col]).copy()
    full_core[time_col] = pd.to_numeric(full_core[time_col], errors="coerce").fillna(0)

    train_idx, valid_idx = time_based_split_indices(full_core[time_col].to_numpy(), float(config["training"]["test_size"]))
    train_raw_core = full_core.iloc[train_idx].copy().reset_index(drop=True)
    valid_raw_core = full_core.iloc[valid_idx].copy().reset_index(drop=True)
    standard_test_raw_core = standard_test_df[list(dict.fromkeys(required_cols + feature_cols))].dropna(subset=[target_col]).copy().reset_index(drop=True)
    random_test_raw_core = random_test_df[list(dict.fromkeys(required_cols + feature_cols))].dropna(subset=[target_col]).copy().reset_index(drop=True)

    logger.info(
        "[split] train_rows=%d, valid_rows=%d, standard_test_rows=%d, random_test_rows=%d",
        len(train_raw_core),
        len(valid_raw_core),
        len(standard_test_raw_core),
        len(random_test_raw_core),
    )

    train_core, valid_core, base_train, base_valid, dense_used, cat_used = prepare_tabular_features(
        train_raw_core,
        valid_raw_core,
        dense_cols,
        categorical_cols,
        target_col,
        passthrough_cols=[user_col, item_col, domain_col, time_col],
    )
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

    item_to_idx = build_train_only_id_map(train_core, item_col)
    domain_to_idx = build_train_only_id_map(train_core, domain_col)

    max_seq_len = int(config["sequence"]["max_seq_len"])
    progress_every = int(config["sequence"].get("progress_log_every", 200000))
    logger.info("[sequence] building train/valid/standard_test/random_test tensors max_seq_len=%d", max_seq_len)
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
    del history_state, history_after_valid
    gc.collect()

    hash_dim = int(config["model"].get("hash_dim", 4096))
    svd_dim = int(config["model"].get("svd_dim", 64))
    logger.info("[feature] fitting train-only HashingVectorizer/SVD hash_dim=%d svd_dim=%d", hash_dim, svd_dim)
    emb_train, emb_valid = fit_hash_svd_embeddings(seq_train_pack["seq_texts"], seq_valid_pack["seq_texts"], hash_dim, svd_dim, int(config["seed"]))
    _, emb_standard_test = fit_hash_svd_embeddings(seq_train_pack["seq_texts"], seq_standard_test_pack["seq_texts"], hash_dim, svd_dim, int(config["seed"]))
    _, emb_random_test = fit_hash_svd_embeddings(seq_train_pack["seq_texts"], seq_random_test_pack["seq_texts"], hash_dim, svd_dim, int(config["seed"]))

    seq_train_pack = {k: v for k, v in seq_train_pack.items() if k != "seq_texts"}
    seq_valid_pack = {k: v for k, v in seq_valid_pack.items() if k != "seq_texts"}
    seq_standard_test_pack = {k: v for k, v in seq_standard_test_pack.items() if k != "seq_texts"}
    seq_random_test_pack = {k: v for k, v in seq_random_test_pack.items() if k != "seq_texts"}

    y_train = train_core[target_col].to_numpy(dtype=np.float32)
    y_valid = valid_core[target_col].to_numpy(dtype=np.float32)
    y_standard_test = standard_test_core[target_col].to_numpy(dtype=np.float32)
    y_random_test = random_test_core[target_col].to_numpy(dtype=np.float32)

    train_dataset = DINDataset(base_train, seq_train_pack["seq_stats"], emb_train, seq_train_pack, y_train, train_core[user_col].to_numpy())
    valid_dataset = DINDataset(base_valid, seq_valid_pack["seq_stats"], emb_valid, seq_valid_pack, y_valid, valid_core[user_col].to_numpy())
    standard_test_dataset = DINDataset(base_standard_test, seq_standard_test_pack["seq_stats"], emb_standard_test, seq_standard_test_pack, y_standard_test, standard_test_core[user_col].to_numpy())
    random_test_dataset = DINDataset(base_random_test, seq_random_test_pack["seq_stats"], emb_random_test, seq_random_test_pack, y_random_test, random_test_core[user_col].to_numpy())

    batch_size = int(config["training"].get("batch_size", 2048))
    eval_batch_size = int(config["training"].get("eval_batch_size", batch_size))
    num_workers = int(config["training"].get("num_workers", 4))
    loader_kwargs = {"num_workers": num_workers, "pin_memory": bool(device.type == "cuda")}
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = bool(config["training"].get("persistent_workers", True))
        loader_kwargs["prefetch_factor"] = int(config["training"].get("prefetch_factor", 4))

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, **loader_kwargs)
    valid_loader = DataLoader(valid_dataset, batch_size=eval_batch_size, shuffle=False, **loader_kwargs)
    standard_test_loader = DataLoader(standard_test_dataset, batch_size=eval_batch_size, shuffle=False, **loader_kwargs)
    random_test_loader = DataLoader(random_test_dataset, batch_size=eval_batch_size, shuffle=False, **loader_kwargs)

    model = DINBaselineModel(
        base_dim=int(base_train.shape[1]),
        seq_stat_dim=int(seq_train_pack["seq_stats"].shape[1]),
        seq_emb_dim=int(emb_train.shape[1]),
        num_items=len(item_to_idx),
        num_domains=len(domain_to_idx),
        item_emb_dim=int(config["model"].get("item_emb_dim", 64)),
        domain_emb_dim=int(config["model"].get("domain_emb_dim", 16)),
        att_hidden_units=list(config["model"].get("att_hidden_units", [128, 64])),
        hidden_units=list(config["model"].get("hidden_units", [512, 256, 128])),
        dropout=float(config["model"].get("dropout", 0.1)),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["model"].get("learning_rate", 8e-4)),
        weight_decay=float(config["model"].get("weight_decay", 1e-4)),
    )
    loss_bundle = build_loss_bundle(config.get("loss", {}), float(np.mean(y_train)), device)
    scheduler_bundle = build_scheduler_bundle(optimizer, config["training"], len(train_loader))
    max_grad_norm = float(config["training"].get("max_grad_norm", 1.0))
    max_epochs = int(config["training"].get("max_epochs", 8))
    early_stop_patience = int(config["training"].get("early_stop_patience", 2))
    amp_enabled = bool(device.type == "cuda" and config["training"].get("amp", False))
    amp_dtype = resolve_amp_dtype(config["training"])
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    best_valid_auc = -1.0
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
            ctx = torch.autocast(device_type=device.type, dtype=amp_dtype) if amp_enabled else nullcontext()
            with ctx:
                logits = model(
                    batch["base_feat"],
                    batch["seq_stats"],
                    batch["seq_emb"],
                    batch["cur_item_idx"],
                    batch["cur_domain_idx"],
                    batch["hist_item_idx"],
                    batch["hist_click"],
                    batch["hist_mask"],
                )
                loss = compute_loss(logits, batch["label"], loss_bundle)
            scaler.scale(loss).backward()
            if max_grad_norm > 0.0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            if scheduler_bundle.scheduler is not None:
                scheduler_bundle.scheduler.step()
            bs = int(batch["label"].shape[0])
            epoch_loss += float(loss.item()) * bs
            total += bs

        valid_y, valid_prob, valid_users = predict(model, valid_loader, device, amp_enabled, amp_dtype)
        valid_metrics = evaluate_binary_classification(valid_y, valid_prob, valid_users)
        logger.info(
            "[train] epoch=%d/%d loss=%.6f valid_auc=%.6f valid_gauc=%.6f valid_logloss=%.6f",
            epoch,
            max_epochs,
            epoch_loss / max(1, total),
            valid_metrics["auc"],
            valid_metrics["gauc"],
            valid_metrics["logloss"],
        )
        if valid_metrics["auc"] > best_valid_auc:
            best_valid_auc = valid_metrics["auc"]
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
    valid_y, valid_prob, valid_users = predict(model, valid_loader, device, amp_enabled, amp_dtype)
    standard_test_y, standard_test_prob, standard_test_users = predict(model, standard_test_loader, device, amp_enabled, amp_dtype)
    random_test_y, random_test_prob, random_test_users = predict(model, random_test_loader, device, amp_enabled, amp_dtype)

    final_valid_metrics = evaluate_binary_classification(valid_y, valid_prob, valid_users)
    final_standard_test_metrics = evaluate_binary_classification(standard_test_y, standard_test_prob, standard_test_users)
    final_random_test_metrics = evaluate_binary_classification(random_test_y, random_test_prob, random_test_users)

    checkpoint_path = Path(config["output"]["checkpoint_path"])
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "config": config}, checkpoint_path)

    metrics = {
        "run_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model": config["model"]["name"],
        "device": str(device),
        "train_rows": int(len(train_dataset)),
        "valid_rows": int(len(valid_dataset)),
        "standard_test_rows": int(len(standard_test_dataset)),
        "random_test_rows": int(len(random_test_dataset)),
        "feature_dim": int(model.feature_dim),
        "dense_feature_count": len(dense_used),
        "categorical_feature_count": len(cat_used),
        "sequence_stat_dim": int(seq_train_pack["seq_stats"].shape[1]),
        "sequence_embedding_dim": int(emb_train.shape[1]),
        "item_vocab_size": int(len(item_to_idx)),
        "domain_vocab_size": int(len(domain_to_idx)),
        "best_valid_auc": float(best_valid_auc),
        "valid_metrics": final_valid_metrics,
        "standard_test_metrics": final_standard_test_metrics,
        "random_test_metrics": final_random_test_metrics,
        "checkpoint_path": str(checkpoint_path),
        "total_elapsed_sec": round(time.time() - t0, 2),
    }

    write_json(metrics, config["output"]["metrics_path"])
    logger.info("[result] metrics saved to: %s", config["output"]["metrics_path"])
    logger.info("[result] valid=%s", final_valid_metrics)
    logger.info("[result] standard_test=%s", final_standard_test_metrics)
    logger.info("[result] random_test=%s", final_random_test_metrics)
    logger.info("[done] total elapsed=%.2fs", time.time() - t0)


if __name__ == "__main__":
    main()
