import argparse
import gc
import sys
import time
from collections import defaultdict, deque
from datetime import datetime
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.pure_random_ads_no_psrg_pcrg.model import ADSNoPSRGPCRGBaseline
from src.data.kuairand_loader import KuaiRandDataLoader
from src.training.common import build_loss_bundle, build_scheduler_bundle, resolve_device, set_random_seed, time_based_split_indices
from src.training.feature_blocks import available_columns, build_sequence_tensors, build_train_only_id_map, fit_hash_svd_embeddings, prepare_tabular_features
from src.training.metrics import evaluate_binary_classification
from src.utils.config import load_config
from src.utils.io import write_json
from src.utils.logger import setup_logger


class PureRandomADSDataset(Dataset):
    def __init__(self, dense_values, categorical_values, seq_stats, seq_emb, seq_pack, labels, users):
        self.dense_values = torch.from_numpy(dense_values.astype(np.float32))
        self.categorical_values = torch.from_numpy(categorical_values.astype(np.float32))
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
            "dense_values": self.dense_values[idx],
            "categorical_values": self.categorical_values[idx],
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
                    batch["dense_values"],
                    batch["categorical_values"],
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
            if torch.is_tensor(batch["user"]):
                users.append(batch["user"].numpy())
            else:
                users.append(np.asarray(batch["user"]))
    return np.concatenate(labels), np.concatenate(probs), np.concatenate(users)


def configure_runtime(training_cfg: Dict, device: torch.device, logger):
    cpu_threads = training_cfg.get("cpu_threads")
    if cpu_threads is not None:
        torch.set_num_threads(int(cpu_threads))
    interop_threads = training_cfg.get("cpu_interop_threads")
    if interop_threads is not None:
        torch.set_num_interop_threads(int(interop_threads))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = bool(training_cfg.get("allow_tf32", True))
        torch.backends.cudnn.allow_tf32 = bool(training_cfg.get("allow_tf32", True))
        torch.backends.cudnn.benchmark = bool(training_cfg.get("cudnn_benchmark", True))
        precision = training_cfg.get("float32_matmul_precision")
        if precision:
            torch.set_float32_matmul_precision(str(precision))
        logger.info("[runtime] cuda allow_tf32=%s cudnn_benchmark=%s", torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.benchmark)
    logger.info("[runtime] torch_num_threads=%d torch_num_interop_threads=%d", torch.get_num_threads(), torch.get_num_interop_threads())


def resolve_amp_dtype(training_cfg: Dict):
    dtype = str(training_cfg.get("amp_dtype", "float16")).lower()
    if dtype in {"bf16", "bfloat16"}:
        return torch.bfloat16
    return torch.float16


def build_field_dimensions(cols: List[str], important_cols: List[str], important_dim: int, default_dim: int) -> Dict[str, int]:
    important = set(important_cols)
    return {col: int(important_dim if col in important else default_dim) for col in cols}


def fit_dense_fields(train_df: pd.DataFrame, eval_df: pd.DataFrame, dense_cols: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    del train_df, eval_df, dense_cols
    raise NotImplementedError("Use prepare_tabular_features for V1-V6 aligned preprocessing.")


def fit_categorical_fields(train_df: pd.DataFrame, eval_df: pd.DataFrame, categorical_cols: List[str]):
    del train_df, eval_df, categorical_cols
    raise NotImplementedError("Use prepare_tabular_features for V1-V6 aligned preprocessing.")


def week_based_split_indices(times: np.ndarray, train_weeks: int = 3, total_weeks: int = 4):
    times = pd.to_numeric(pd.Series(times), errors="coerce").fillna(0).to_numpy(dtype=np.float64)
    if len(times) == 0:
        return np.asarray([], dtype=np.int64), np.asarray([], dtype=np.int64)
    min_ts = float(times.min())
    week_ms = 7 * 24 * 60 * 60 * 1000.0
    split_ts = min_ts + float(train_weeks) * week_ms
    train_idx = np.where(times < split_ts)[0]
    eval_idx = np.where(times >= split_ts)[0]
    if len(train_idx) == 0 or len(eval_idx) == 0:
        fallback_split = int(max(1, min(len(times) - 1, round(len(times) * train_weeks / max(total_weeks, 1)))))
        order = np.argsort(times, kind="mergesort")
        train_idx = order[:fallback_split]
        eval_idx = order[fallback_split:]
    return train_idx.astype(np.int64), eval_idx.astype(np.int64)


def safe_log1p_series(df: pd.DataFrame, col: str) -> np.ndarray:
    if col not in df.columns:
        return np.zeros((len(df),), dtype=np.float32)
    values = pd.to_numeric(df[col], errors="coerce").fillna(0).to_numpy(dtype=np.float32)
    values = np.clip(values, a_min=0.0, a_max=None)
    return np.log1p(values).astype(np.float32)


def build_recent_cross_features(
    df: pd.DataFrame,
    user_col: str,
    item_col: str,
    domain_col: str,
    time_col: str,
    target_col: str,
    windows: List[int],
    selected_recent_features: List[str],
    history_state=None,
):
    if history_state is None:
        history_state = defaultdict(lambda: deque(maxlen=max(windows)))

    core = df[[user_col, item_col, domain_col, time_col, target_col]].copy()
    core[item_col] = core[item_col].fillna("__UNK__").astype(str)
    core[domain_col] = core[domain_col].fillna("__UNK__").astype(str)
    core[time_col] = pd.to_numeric(core[time_col], errors="coerce").fillna(0)
    core["_row_id"] = np.arange(len(core), dtype=np.int64)
    sorted_core = core.sort_values([user_col, time_col], kind="mergesort")

    selected_recent_features = list(selected_recent_features)
    feature_names: List[str] = []
    for window in windows:
        for feat in selected_recent_features:
            feature_names.append(f"recent_{window}_{feat}")

    feat_mat = np.zeros((len(core), len(feature_names)), dtype=np.float32)
    feature_offset = {window: idx * len(selected_recent_features) for idx, window in enumerate(windows)}

    for row in sorted_core.itertuples(index=False):
        user_id = row[0]
        item_id = row[1]
        domain = row[2]
        label = int(row[4])
        row_id = int(row[5])
        hist = history_state[user_id]
        hist_list = list(hist)
        for window in windows:
            recent = hist_list[-window:]
            off = feature_offset[window]
            recent_len = len(recent)
            feature_values = {feat: 0.0 for feat in selected_recent_features}
            if recent_len > 0:
                click_count = float(sum(h_click for _h_item, _h_domain, h_click in recent))
                unique_item_count = float(len({h_item for h_item, _h_domain, _h_click in recent}))
                unique_tab_count = float(len({h_domain for _h_item, h_domain, _h_click in recent}))
                same_tab_count = 0.0
                same_tab_click_count = 0.0
                same_item_count = 0.0
                for h_item, h_domain, h_click in recent:
                    if h_domain == domain:
                        same_tab_count += 1.0
                        same_tab_click_count += float(h_click)
                    if h_item == item_id:
                        same_item_count += 1.0
                feature_values.update(
                    {
                        "impression_count": float(recent_len),
                        "click_count": click_count,
                        "click_rate": click_count / max(float(recent_len), 1.0),
                        "unique_item_count": unique_item_count,
                        "unique_tab_count": unique_tab_count,
                        "same_tab_count": same_tab_count,
                        "same_tab_click_count": same_tab_click_count,
                        "same_item_count": same_item_count,
                    }
                )
            for feat_idx, feat_name in enumerate(selected_recent_features):
                feat_mat[row_id, off + feat_idx] = float(feature_values.get(feat_name, 0.0))
        hist.append((item_id, domain, label))

    return feat_mat, feature_names, history_state


def append_recent_cross_features(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    user_col: str,
    item_col: str,
    domain_col: str,
    time_col: str,
    target_col: str,
    dense_cols: List[str],
    logger,
    cross_cfg: Dict,
):
    if not cross_cfg.get("enabled", True):
        return train_df, eval_df, dense_cols

    windows = [int(w) for w in cross_cfg.get("windows", [20, 50])]
    windows = [w for w in windows if w > 0]
    selected_recent_features = list(
        cross_cfg.get(
            "recent_features",
            ["click_rate", "same_tab_count", "same_tab_click_count", "same_item_count"],
        )
    )
    if not windows:
        return train_df, eval_df, dense_cols
    if not selected_recent_features:
        return train_df, eval_df, dense_cols

    logger.info("[cross] building recent cross features, windows=%s recent_features=%s", windows, selected_recent_features)
    train_recent, recent_feature_names, history_state = build_recent_cross_features(
        train_df,
        user_col,
        item_col,
        domain_col,
        time_col,
        target_col,
        windows,
        selected_recent_features,
    )
    eval_recent, _recent_feature_names_eval, _ = build_recent_cross_features(
        eval_df,
        user_col,
        item_col,
        domain_col,
        time_col,
        target_col,
        windows,
        selected_recent_features,
        history_state=history_state,
    )

    train_out = train_df.copy()
    eval_out = eval_df.copy()
    for idx, feat_name in enumerate(recent_feature_names):
        train_out[feat_name] = train_recent[:, idx]
        eval_out[feat_name] = eval_recent[:, idx]

    user_value_sources = {
        "follow": safe_log1p_series(train_out, "follow_user_num"),
        "fans": safe_log1p_series(train_out, "fans_user_num"),
        "friend": safe_log1p_series(train_out, "friend_user_num"),
        "register_days": safe_log1p_series(train_out, "register_days"),
    }
    eval_user_value_sources = {
        "follow": safe_log1p_series(eval_out, "follow_user_num"),
        "fans": safe_log1p_series(eval_out, "fans_user_num"),
        "friend": safe_log1p_series(eval_out, "friend_user_num"),
        "register_days": safe_log1p_series(eval_out, "register_days"),
    }

    cross_templates = list(
        cross_cfg.get(
            "cross_templates",
            [
                {"name": "cross_friend_recent_{window}_same_tab", "user_key": "friend", "base_feat": "recent_{window}_same_tab_count"},
                {"name": "cross_follow_recent_{window}_same_tab_click", "user_key": "follow", "base_feat": "recent_{window}_same_tab_click_count"},
            ],
        )
    )
    cross_specs = []
    for window in windows:
        for tmpl in cross_templates:
            feat_name = str(tmpl["name"]).replace("{window}", str(window))
            base_feat = str(tmpl["base_feat"]).replace("{window}", str(window))
            cross_specs.append((feat_name, str(tmpl["user_key"]), base_feat))

    for feat_name, user_key, base_feat in cross_specs:
        if base_feat not in train_out.columns:
            continue
        train_out[feat_name] = user_value_sources[user_key] * train_out[base_feat].to_numpy(dtype=np.float32)
        eval_out[feat_name] = eval_user_value_sources[user_key] * eval_out[base_feat].to_numpy(dtype=np.float32)

    realized_cross_cols = [spec[0] for spec in cross_specs if spec[0] in train_out.columns]
    new_dense_cols = dense_cols + recent_feature_names + realized_cross_cols
    logger.info("[cross] added recent features=%d, crossed features=%d", len(recent_feature_names), len(realized_cross_cols))
    return train_out, eval_out, new_dense_cols


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")))
    parser.add_argument("--log-file", default=None)
    args = parser.parse_args()

    logger = setup_logger("pure_random_ads_no_psrg_pcrg", log_file=args.log_file)
    t0 = time.time()
    config = load_config(args.config)
    set_random_seed(int(config["seed"]))
    device = resolve_device(config["training"], logger=logger)
    configure_runtime(config["training"], device, logger)

    user_col = config["features"]["user_id_col"]
    item_col = config["features"]["item_id_col"]
    domain_col = config["features"]["domain_col"]
    time_col = config["features"].get("time_col", "time_ms")
    target_col = config["data"]["target"]

    loader = KuaiRandDataLoader(config, logger=logger)
    dense_cols, categorical_cols = loader.get_feature_columns()
    logger.info("[data] loading random policy frame ...")
    df = loader.build_model_frame(config["data"]["train_log"], max_rows=config["training"].get("max_train_rows"))
    logger.info("[data] merged frame shape=%s", df.shape)

    required_cols = [user_col, item_col, domain_col, time_col, target_col]
    dense_cols = available_columns(df, dense_cols)
    categorical_cols = available_columns(df, categorical_cols)
    keep_cols = list(dict.fromkeys(required_cols + dense_cols + categorical_cols))
    full = df[keep_cols].dropna(subset=[target_col]).copy()
    full[time_col] = pd.to_numeric(full[time_col], errors="coerce").fillna(0)
    split_cfg = config["training"].get("split", {})
    split_mode = str(split_cfg.get("mode", "time_ratio")).lower()
    if split_mode == "week_holdout":
        train_weeks = int(split_cfg.get("train_weeks", 3))
        total_weeks = int(split_cfg.get("total_weeks", 4))
        train_idx, eval_idx = week_based_split_indices(full[time_col].to_numpy(), train_weeks=train_weeks, total_weeks=total_weeks)
        split_desc = f"week_holdout_{train_weeks}w_train_{max(total_weeks - train_weeks, 1)}w_eval"
        logger.info("[split] mode=week_holdout train_weeks=%d total_weeks=%d", train_weeks, total_weeks)
    else:
        train_idx, eval_idx = time_based_split_indices(full[time_col].to_numpy(), float(config["training"]["test_size"]))
        split_desc = f"time_based_{int(round((1.0 - float(config['training']['test_size'])) * 100))}_{int(round(float(config['training']['test_size']) * 100))}"
        logger.info("[split] mode=time_ratio test_size=%.3f", float(config["training"]["test_size"]))
    train_core = full.iloc[train_idx].copy().reset_index(drop=True)
    eval_core = full.iloc[eval_idx].copy().reset_index(drop=True)
    logger.info("[split] train_rows=%d eval_rows=%d", len(train_core), len(eval_core))

    train_core, eval_core, dense_cols = append_recent_cross_features(
        train_core,
        eval_core,
        user_col,
        item_col,
        domain_col,
        time_col,
        target_col,
        dense_cols,
        logger,
        config.get("cross_features", {}),
    )

    train_core, eval_core, base_train, base_eval, dense_used, cat_used = prepare_tabular_features(
        train_core,
        eval_core,
        dense_cols,
        categorical_cols,
        target_col,
        passthrough_cols=[user_col, item_col, domain_col, time_col],
    )
    dense_cols = dense_used
    categorical_cols = cat_used
    dense_train = base_train[:, : len(dense_cols)].astype(np.float32) if len(dense_cols) > 0 else np.zeros((len(train_core), 0), dtype=np.float32)
    dense_eval = base_eval[:, : len(dense_cols)].astype(np.float32) if len(dense_cols) > 0 else np.zeros((len(eval_core), 0), dtype=np.float32)
    cat_train = base_train[:, len(dense_cols) :].astype(np.float32) if len(categorical_cols) > 0 else np.zeros((len(train_core), 0), dtype=np.float32)
    cat_eval = base_eval[:, len(dense_cols) :].astype(np.float32) if len(categorical_cols) > 0 else np.zeros((len(eval_core), 0), dtype=np.float32)
    item_to_idx = build_train_only_id_map(train_core, item_col)
    domain_to_idx = build_train_only_id_map(train_core, domain_col)
    logger.info("[vocab] categorical_fields=%d item_vocab=%d domain_vocab=%d", len(categorical_cols), len(item_to_idx), len(domain_to_idx))

    max_seq_len = int(config["sequence"]["max_seq_len"])
    progress_every = int(config["sequence"].get("progress_log_every", 200000))
    logger.info("[sequence] building train/eval tensors max_seq_len=%d", max_seq_len)
    seq_train, history_state = build_sequence_tensors(
        train_core, user_col, item_col, domain_col, time_col, target_col, max_seq_len, item_to_idx, domain_to_idx, logger, progress_every
    )
    seq_eval, _ = build_sequence_tensors(
        eval_core, user_col, item_col, domain_col, time_col, target_col, max_seq_len, item_to_idx, domain_to_idx, logger, progress_every, history_state=history_state
    )
    del history_state
    gc.collect()

    hash_dim = int(config["model"].get("hash_dim", 4096))
    svd_dim = int(config["model"].get("svd_dim", 64))
    logger.info("[feature] fitting train-only HashingVectorizer/SVD hash_dim=%d svd_dim=%d", hash_dim, svd_dim)
    seq_emb_train, seq_emb_eval = fit_hash_svd_embeddings(seq_train["seq_texts"], seq_eval["seq_texts"], hash_dim, svd_dim, int(config["seed"]))
    seq_train = {k: v for k, v in seq_train.items() if k != "seq_texts"}
    seq_eval = {k: v for k, v in seq_eval.items() if k != "seq_texts"}

    y_train = train_core[target_col].to_numpy(dtype=np.float32)
    y_eval = eval_core[target_col].to_numpy(dtype=np.float32)
    train_dataset = PureRandomADSDataset(dense_train, cat_train, seq_train["seq_stats"], seq_emb_train, seq_train, y_train, train_core[user_col].to_numpy())
    eval_dataset = PureRandomADSDataset(dense_eval, cat_eval, seq_eval["seq_stats"], seq_emb_eval, seq_eval, y_eval, eval_core[user_col].to_numpy())

    batch_size = int(config["training"].get("batch_size", 1024))
    eval_batch_size = int(config["training"].get("eval_batch_size", batch_size))
    num_workers = int(config["training"].get("num_workers", 4))
    loader_kwargs = {"num_workers": num_workers, "pin_memory": bool(device.type == "cuda")}
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = bool(config["training"].get("persistent_workers", True))
        loader_kwargs["prefetch_factor"] = int(config["training"].get("prefetch_factor", 4))
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, **loader_kwargs)
    eval_loader = DataLoader(eval_dataset, batch_size=eval_batch_size, shuffle=False, **loader_kwargs)
    logger.info(
        "[loader] batch_size=%d eval_batch_size=%d num_workers=%d pin_memory=%s persistent_workers=%s prefetch_factor=%s",
        batch_size,
        eval_batch_size,
        num_workers,
        loader_kwargs.get("pin_memory"),
        loader_kwargs.get("persistent_workers", False),
        loader_kwargs.get("prefetch_factor", "n/a"),
    )

    model = ADSNoPSRGPCRGBaseline(
        num_dense_fields=dense_train.shape[1],
        num_categorical_fields=cat_train.shape[1],
        num_items=len(item_to_idx),
        num_domains=len(domain_to_idx),
        item_emb_dim=int(config["ads"].get("item_emb_dim", 64)),
        domain_emb_dim=int(config["ads"].get("domain_emb_dim", 16)),
        seq_stat_dim=seq_train["seq_stats"].shape[1],
        seq_emb_dim=seq_emb_train.shape[1],
        attention_hidden_units=list(config["ads"].get("attention_hidden_units", [128, 64])),
        hidden_units=list(config["model"].get("hidden_units", [512, 256, 128])),
        dropout=float(config["model"].get("dropout", 0.1)),
    ).to(device)
    if bool(config["training"].get("compile_model", False)) and hasattr(torch, "compile"):
        compile_mode = str(config["training"].get("compile_mode", "reduce-overhead"))
        logger.info("[runtime] torch.compile enabled mode=%s", compile_mode)
        model = torch.compile(model, mode=compile_mode)
    logger.info("[model] feature_dim=%d dense_input_dim=%d cat_input_dim=%d ads_feature_dim=%d", model.feature_dim, dense_train.shape[1], cat_train.shape[1], model.ads_feature_dim)

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["model"].get("learning_rate", 8e-4)), weight_decay=float(config["model"].get("weight_decay", 1e-4)))
    loss_bundle = build_loss_bundle(config.get("loss", {}), float(np.mean(y_train)), device)
    scheduler_bundle = build_scheduler_bundle(optimizer, config["training"], len(train_loader))
    max_grad_norm = float(config["training"].get("max_grad_norm", 1.0))
    max_epochs = int(config["training"].get("max_epochs", 8))
    early_stop_patience = int(config["training"].get("early_stop_patience", 2))
    amp_enabled = bool(device.type == "cuda" and config["training"].get("amp", False))
    amp_dtype = resolve_amp_dtype(config["training"])
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    best_eval_gauc = -1.0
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
                    batch["dense_values"], batch["categorical_values"], batch["seq_stats"], batch["seq_emb"], batch["cur_item_idx"], batch["cur_domain_idx"], batch["hist_item_idx"], batch["hist_click"], batch["hist_mask"]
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
        eval_y, eval_prob, eval_users = predict(model, eval_loader, device, amp_enabled, amp_dtype)
        metrics = evaluate_binary_classification(eval_y, eval_prob, eval_users)
        logger.info("[train] epoch=%d/%d loss=%.6f eval_auc=%.6f eval_gauc=%.6f eval_logloss=%.6f", epoch, max_epochs, epoch_loss / max(1, total), metrics["auc"], metrics["gauc"], metrics["logloss"])
        if metrics["gauc"] > best_eval_gauc:
            best_eval_gauc = metrics["gauc"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= early_stop_patience:
                logger.info("[train] early stopping triggered at epoch=%d", epoch)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    logger.info("[train] model fitting done elapsed=%.2fs", time.time() - train_t0)
    eval_y, eval_prob, eval_users = predict(model, eval_loader, device, amp_enabled, amp_dtype)
    final_metrics = evaluate_binary_classification(eval_y, eval_prob, eval_users)

    checkpoint_path = Path(config["output"]["checkpoint_path"])
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "config": config, "eval_metrics": final_metrics}, checkpoint_path)
    metrics = {
        "run_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model": config["model"]["name"],
        "dataset": "KuaiRand-Pure random policy",
        "train_log": config["data"]["train_log"],
        "split": split_desc,
        "device": str(device),
        "train_rows": int(len(train_dataset)),
        "eval_rows": int(len(eval_dataset)),
        "dense_feature_count": len(dense_cols),
        "categorical_feature_count": len(categorical_cols),
        "dense_input_dim": int(dense_train.shape[1]),
        "categorical_input_dim": int(cat_train.shape[1]),
        "sequence_max_len": max_seq_len,
        "sequence_embedding_dim": int(svd_dim),
        "item_vocab_size": int(len(item_to_idx)),
        "domain_vocab_size": int(len(domain_to_idx)),
        "feature_dim": int(model.feature_dim),
        "best_eval_gauc": float(best_eval_gauc),
        "eval_metrics": final_metrics,
        "checkpoint_path": str(checkpoint_path),
        "total_elapsed_sec": round(time.time() - t0, 2),
    }
    write_json(metrics, config["output"]["metrics_path"])
    logger.info("[result] metrics saved to: %s", config["output"]["metrics_path"])
    logger.info("[result] eval=%s", final_metrics)


if __name__ == "__main__":
    main()
