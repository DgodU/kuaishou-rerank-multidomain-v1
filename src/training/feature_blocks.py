from collections import defaultdict, deque
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import StandardScaler


def available_columns(df: pd.DataFrame, cols: List[str]) -> List[str]:
    """过滤出当前 dataframe 中真实存在的特征列。"""
    return [c for c in cols if c in df.columns]


def target_encode_categorical(
    train_col: pd.Series,
    valid_col: pd.Series,
    y_train: pd.Series,
    smooth: float = 20.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """在训练集上拟合目标编码，并同步映射到训练集和验证集。"""
    train_str = train_col.fillna("__UNK__").astype(str)
    valid_str = valid_col.fillna("__UNK__").astype(str)
    tmp = pd.DataFrame({"cat": train_str, "y": y_train.astype(float)})
    global_mean = float(tmp["y"].mean())
    stats = tmp.groupby("cat")["y"].agg(["mean", "count"]).reset_index()
    stats["te"] = (stats["mean"] * stats["count"] + global_mean * smooth) / (stats["count"] + smooth)
    te_map = dict(zip(stats["cat"], stats["te"]))
    tr = train_str.map(lambda x: te_map.get(x, global_mean)).to_numpy(dtype=np.float32)
    va = valid_str.map(lambda x: te_map.get(x, global_mean)).to_numpy(dtype=np.float32)
    return tr, va


def prepare_tabular_features(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    dense_cols: List[str],
    categorical_cols: List[str],
    target_col: str,
    passthrough_cols: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, List[str], List[str]]:
    """构造标准化 dense 特征和 target encoding 后的 categorical 特征。"""
    dense = available_columns(train_df, dense_cols)
    categorical = available_columns(train_df, categorical_cols)
    keep_cols = list(dict.fromkeys(passthrough_cols + dense + categorical + [target_col]))
    train = train_df[keep_cols].dropna(subset=[target_col]).copy()
    valid = valid_df[keep_cols].dropna(subset=[target_col]).copy()

    train_dense_parts = []
    valid_dense_parts = []
    for col in dense:
        median_val = float(train[col].median()) if train[col].notna().any() else 0.0
        train_dense_parts.append(train[col].fillna(median_val).to_numpy(dtype=np.float32).reshape(-1, 1))
        valid_dense_parts.append(valid[col].fillna(median_val).to_numpy(dtype=np.float32).reshape(-1, 1))

    train_cat_parts = []
    valid_cat_parts = []
    y_train_for_te = train[target_col].astype(int)
    for col in categorical:
        tr, va = target_encode_categorical(train[col], valid[col], y_train_for_te)
        train_cat_parts.append(tr.reshape(-1, 1))
        valid_cat_parts.append(va.reshape(-1, 1))

    train_dense_mat = np.concatenate(train_dense_parts, axis=1) if train_dense_parts else np.zeros((len(train), 0), dtype=np.float32)
    valid_dense_mat = np.concatenate(valid_dense_parts, axis=1) if valid_dense_parts else np.zeros((len(valid), 0), dtype=np.float32)
    train_cat_mat = np.concatenate(train_cat_parts, axis=1) if train_cat_parts else np.zeros((len(train), 0), dtype=np.float32)
    valid_cat_mat = np.concatenate(valid_cat_parts, axis=1) if valid_cat_parts else np.zeros((len(valid), 0), dtype=np.float32)

    if train_dense_mat.shape[1] > 0:
        scaler = StandardScaler()
        train_dense_mat = scaler.fit_transform(train_dense_mat).astype(np.float32)
        valid_dense_mat = scaler.transform(valid_dense_mat).astype(np.float32)

    train[target_col] = train[target_col].astype(int)
    valid[target_col] = valid[target_col].astype(int)
    train_base = np.concatenate([train_dense_mat, train_cat_mat], axis=1).astype(np.float32)
    valid_base = np.concatenate([valid_dense_mat, valid_cat_mat], axis=1).astype(np.float32)
    return train, valid, train_base, valid_base, dense, categorical


def build_id_map(train_df: pd.DataFrame, valid_df: pd.DataFrame, col: str) -> Dict[str, int]:
    values = pd.concat([train_df[col], valid_df[col]], ignore_index=True).fillna("__UNK__").astype(str).unique().tolist()
    out = {"__PAD__": 0}
    for i, v in enumerate(values, start=1):
        out[v] = i
    return out


def build_train_only_id_map(df: pd.DataFrame, col: str) -> Dict[str, int]:
    values = df[col].fillna("__UNK__").astype(str).unique().tolist()
    out = {"__PAD__": 0}
    for i, v in enumerate(values, start=1):
        out[v] = i
    return out


def build_sequence_features(
    df: pd.DataFrame,
    user_col: str,
    item_col: str,
    domain_col: str,
    time_col: str,
    target_col: str,
    max_seq_len: int,
    history_state=None,
):
    """为 V2 构造轻量序列统计特征与文本序列表示。"""
    if history_state is None:
        history_state = defaultdict(lambda: deque(maxlen=max_seq_len))

    core = df[[user_col, item_col, domain_col, time_col, target_col]].copy()
    core[time_col] = pd.to_numeric(core[time_col], errors="coerce").fillna(0)
    core["_row_id"] = np.arange(len(core), dtype=np.int64)
    sorted_core = core.sort_values([user_col, time_col], kind="mergesort")

    seq_stats = np.zeros((len(core), 7), dtype=np.float32)
    seq_texts = [""] * len(core)

    for row in sorted_core.itertuples(index=False):
        user_id = row[0]
        item_id = str(row[1])
        domain = str(row[2])
        ts = float(row[3])
        label = int(row[4])
        row_id = int(row[5])

        hist = history_state[user_id]
        hist_len = len(hist)
        if hist_len > 0:
            click_sum = 0.0
            domain_match = 0.0
            item_match = 0.0
            for h_item, h_domain, h_click, _h_ts in hist:
                click_sum += h_click
                if h_domain == domain:
                    domain_match += 1.0
                if h_item == item_id:
                    item_match += 1.0
            _last_item, last_domain, last_click, last_ts = hist[-1]
            seq_stats[row_id, 0] = hist_len
            seq_stats[row_id, 1] = click_sum / hist_len
            seq_stats[row_id, 2] = domain_match / hist_len
            seq_stats[row_id, 3] = item_match / hist_len
            seq_stats[row_id, 4] = float(last_click)
            seq_stats[row_id, 5] = 1.0 if last_domain == domain else 0.0
            seq_stats[row_id, 6] = np.log1p(max(0.0, (ts - last_ts) / 1000.0))
        else:
            seq_stats[row_id, 6] = -1.0

        tokens = [f"cur_tab_{domain}", f"cur_vid_{item_id}", f"h_len_{min(hist_len, 10)}"]
        for h_item, h_domain, h_click, _h_ts in hist:
            tokens.append(f"h_vid_{h_item}")
            tokens.append(f"h_tab_{h_domain}")
            if h_click == 1:
                tokens.append("h_clk_1")
        seq_texts[row_id] = " ".join(tokens)
        hist.append((item_id, domain, label, ts))

    return seq_stats, seq_texts, history_state


def build_sequence_tensors(
    df: pd.DataFrame,
    user_col: str,
    item_col: str,
    domain_col: str,
    time_col: str,
    target_col: str,
    max_seq_len: int,
    item_to_idx: Dict[str, int],
    domain_to_idx: Dict[str, int],
    logger,
    progress_every: int,
    history_state=None,
):
    """为 ADS 系列构造序列张量，包括索引、mask、点击序列与统计特征。"""
    if history_state is None:
        history_state = defaultdict(lambda: deque(maxlen=max_seq_len))

    core = df[[user_col, item_col, domain_col, time_col, target_col]].copy()
    core[item_col] = core[item_col].fillna("__UNK__").astype(str)
    core[domain_col] = core[domain_col].fillna("__UNK__").astype(str)
    core[time_col] = pd.to_numeric(core[time_col], errors="coerce").fillna(0)
    core["_row_id"] = np.arange(len(core), dtype=np.int64)
    sorted_core = core.sort_values([user_col, time_col], kind="mergesort")

    n = len(core)
    seq_stats = np.zeros((n, 7), dtype=np.float32)
    seq_texts = [""] * n
    cur_item_idx = np.zeros((n,), dtype=np.int32)
    cur_domain_idx = np.zeros((n,), dtype=np.int32)
    hist_item_idx = np.zeros((n, max_seq_len), dtype=np.int32)
    hist_click = np.zeros((n, max_seq_len), dtype=np.uint8)
    hist_mask = np.zeros((n, max_seq_len), dtype=np.uint8)

    for seen_idx, row in enumerate(sorted_core.itertuples(index=False), start=1):
        user_id = row[0]
        item_id = row[1]
        domain = row[2]
        ts = float(row[3])
        label = int(row[4])
        row_id = int(row[5])

        cur_item_idx[row_id] = int(item_to_idx.get(item_id, 0))
        cur_domain_idx[row_id] = int(domain_to_idx.get(domain, 0))
        hist = history_state[user_id]
        hist_len = len(hist)

        if hist_len > 0:
            click_sum = 0.0
            domain_match = 0.0
            item_match = 0.0
            for h_item, _h_item_idx, h_domain, _h_domain_idx, h_click, _h_ts in hist:
                click_sum += h_click
                if h_domain == domain:
                    domain_match += 1.0
                if h_item == item_id:
                    item_match += 1.0
            _last_item, _last_item_idx, last_domain, _last_domain_idx, last_click, last_ts = hist[-1]
            seq_stats[row_id, 0] = hist_len
            seq_stats[row_id, 1] = click_sum / hist_len
            seq_stats[row_id, 2] = domain_match / hist_len
            seq_stats[row_id, 3] = item_match / hist_len
            seq_stats[row_id, 4] = float(last_click)
            seq_stats[row_id, 5] = 1.0 if last_domain == domain else 0.0
            seq_stats[row_id, 6] = np.log1p(max(0.0, (ts - last_ts) / 1000.0))
        else:
            seq_stats[row_id, 6] = -1.0

        for pos, (_h_item, h_item_idx, _h_domain, _h_domain_idx, h_click, _h_ts) in enumerate(hist):
            hist_item_idx[row_id, pos] = int(h_item_idx)
            hist_click[row_id, pos] = int(h_click)
            hist_mask[row_id, pos] = 1

        tokens = [f"cur_tab_{domain}", f"cur_vid_{item_id}", f"h_len_{min(hist_len, 10)}"]
        for h_item, _h_item_idx, h_domain, _h_domain_idx, h_click, _h_ts in hist:
            tokens.append(f"h_vid_{h_item}")
            tokens.append(f"h_tab_{h_domain}")
            if h_click == 1:
                tokens.append("h_clk_1")
        seq_texts[row_id] = " ".join(tokens)
        hist.append((item_id, int(cur_item_idx[row_id]), domain, int(cur_domain_idx[row_id]), label, ts))

        if logger and progress_every > 0 and (seen_idx % progress_every == 0):
            logger.info("[sequence] progress=%d/%d", seen_idx, len(sorted_core))

    return {
        "seq_stats": seq_stats,
        "seq_texts": seq_texts,
        "cur_item_idx": cur_item_idx,
        "cur_domain_idx": cur_domain_idx,
        "hist_item_idx": hist_item_idx,
        "hist_click": hist_click,
        "hist_mask": hist_mask,
    }, history_state


def fit_hash_svd_embeddings(
    train_texts,
    valid_texts,
    hash_dim: int,
    svd_dim: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """将序列文本先做 hashing，再用 SVD 压缩为稠密向量。"""
    vectorizer = HashingVectorizer(
        n_features=hash_dim,
        alternate_sign=False,
        norm="l2",
        lowercase=False,
    )
    train_hash = vectorizer.transform(train_texts)
    valid_hash = vectorizer.transform(valid_texts)
    svd = TruncatedSVD(n_components=svd_dim, random_state=seed)
    emb_train = svd.fit_transform(train_hash).astype(np.float32)
    emb_valid = svd.transform(valid_hash).astype(np.float32)
    return emb_train, emb_valid


def build_item_multimodal_matrix(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    item_col: str,
    item_to_idx: Dict[str, int],
    hash_dim: int,
    svd_dim: int,
    text_cols: List[str],
) -> np.ndarray:
    """为 V6 基于 item 的多模态文本字段构造离线语义矩阵。"""
    cols = [item_col] + [c for c in text_cols if (c in train_df.columns or c in valid_df.columns)]
    train_tmp = train_df.reindex(columns=cols)
    valid_tmp = valid_df.reindex(columns=cols)
    merged = pd.concat([train_tmp, valid_tmp], ignore_index=True)
    merged[item_col] = merged[item_col].fillna("__UNK__").astype(str)

    for c in cols:
        if c == item_col:
            continue
        if c not in merged.columns:
            merged[c] = ""
        merged[c] = merged[c].fillna("__NULL__").astype(str)

    token_cols = [c for c in cols if c != item_col]
    if not token_cols:
        token_cols = [item_col]
    merged["_mm_text"] = merged[token_cols].apply(lambda r: " ".join([f"{k}_{v}" for k, v in r.items()]), axis=1)

    item_text = merged.groupby(item_col)["_mm_text"].first().reset_index()
    vectorizer = HashingVectorizer(
        n_features=hash_dim,
        alternate_sign=False,
        norm="l2",
        lowercase=False,
    )
    mat = vectorizer.transform(item_text["_mm_text"].tolist())
    actual_svd_dim = max(2, min(svd_dim, mat.shape[1] - 1, len(item_text) - 1))
    svd = TruncatedSVD(n_components=actual_svd_dim, random_state=42)
    emb = svd.fit_transform(mat).astype(np.float32)

    full = np.zeros((len(item_to_idx), actual_svd_dim), dtype=np.float32)
    for row_item, row_emb in zip(item_text[item_col].tolist(), emb):
        idx = item_to_idx.get(str(row_item), 0)
        if idx > 0:
            full[idx] = row_emb
    return full


def slice_sequence_pack(pack: Dict[str, np.ndarray], sub_idx: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """去掉文本字段，并按索引切出对应子集序列包。"""
    out = {k: v for k, v in pack.items() if k != "seq_texts"}
    if sub_idx is None:
        return out
    return {k: v[sub_idx] for k, v in out.items()}
