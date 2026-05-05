from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from src.utils.cache import build_cache_path, load_frame, make_cache_key, save_frame


class KuaiRandDataLoader:
    def __init__(self, config: Dict, logger=None):
        self.config = config
        self.logger = logger
        self.data_root = Path(config["data"]["root_dir"])
        self.user_id_col = config["features"]["user_id_col"]
        self.item_id_col = config["features"]["item_id_col"]
        self.domain_col = config["features"]["domain_col"]
        self.target_col = config["data"]["target"]
        self.item_chunk_size = config["data"].get("item_chunk_size", 200000)
        self.progress_log_every_chunks = config["data"].get("progress_log_every_chunks", 10)

    def _log(self, msg: str) -> None:
        if self.logger:
            self.logger.info(msg)

    def _read_csv(self, filename: str, nrows: Optional[int] = None) -> pd.DataFrame:
        self._log(f"[data] reading csv: {filename}, nrows={nrows}")
        df = pd.read_csv(self.data_root / filename, nrows=nrows)
        self._log(f"[data] loaded {filename}, shape={df.shape}")
        return df

    def _read_item_features_for_ids(self, filename: str, item_ids, nrows: Optional[int] = None) -> pd.DataFrame:
        if nrows is not None:
            self._log(f"[item-feat] using sampled read for {filename}, nrows={nrows}")
            return self._read_csv(filename, nrows=nrows)
        matched_chunks = []
        item_id_set = set(item_ids)
        self._log(
            f"[item-feat] chunk filtering start: {filename}, item_ids={len(item_id_set)}, "
            f"chunk_size={self.item_chunk_size}"
        )
        processed_rows = 0
        for chunk_idx, chunk in enumerate(pd.read_csv(self.data_root / filename, chunksize=self.item_chunk_size), start=1):
            filtered = chunk[chunk[self.item_id_col].isin(item_id_set)]
            if not filtered.empty:
                matched_chunks.append(filtered)
            processed_rows += len(chunk)
            if chunk_idx % self.progress_log_every_chunks == 0:
                matched_rows = sum(len(c) for c in matched_chunks)
                self._log(
                    f"[item-feat] {filename}: chunks={chunk_idx}, processed_rows={processed_rows}, "
                    f"matched_rows={matched_rows}"
                )
        if not matched_chunks:
            self._log(f"[item-feat] no matched rows for {filename}")
            return pd.DataFrame(columns=[self.item_id_col])
        out = pd.concat(matched_chunks, ignore_index=True)
        self._log(f"[item-feat] done {filename}, matched_shape={out.shape}")
        return out

    def load_raw_tables(self, sample_rows: Optional[int] = None) -> Dict[str, pd.DataFrame]:
        data_cfg = self.config["data"]
        self._log(f"[data] load_raw_tables start, sample_rows={sample_rows}")
        train_log = self._read_csv(data_cfg["train_log"], nrows=sample_rows)
        valid_log = self._read_csv(data_cfg["valid_log"], nrows=sample_rows)
        item_ids = pd.concat([train_log[self.item_id_col], valid_log[self.item_id_col]], ignore_index=True).dropna().unique()
        self._log(f"[data] unique item_ids in sampled logs: {len(item_ids)}")
        return {
            "train_log": train_log,
            "valid_log": valid_log,
            "user_features": self._read_csv(data_cfg["user_features"]),
            "item_features_basic": self._read_item_features_for_ids(data_cfg["item_features_basic"], item_ids, nrows=sample_rows),
            "item_features_stat": self._read_item_features_for_ids(data_cfg["item_features_stat"], item_ids, nrows=sample_rows),
        }

    def build_model_frame(self, log_filename: str, max_rows: Optional[int] = None) -> pd.DataFrame:
        data_cfg = self.config["data"]
        cache_cfg = self.config.get("cache", {})
        use_cache = bool(cache_cfg.get("enabled", True))
        cache_payload = {
            "root_dir": str(self.data_root),
            "log_filename": log_filename,
            "max_rows": max_rows,
            "user_features": data_cfg["user_features"],
            "item_features_basic": data_cfg["item_features_basic"],
            "item_features_stat": data_cfg["item_features_stat"],
        }
        cache_key = make_cache_key("model_frame", cache_payload)
        cache_path = build_cache_path(self.config, "model_frame", cache_key, ".csv.gz")
        if use_cache and cache_path.exists():
            self._log(f"[cache] loading merged frame: {cache_path}")
            try:
                return load_frame(cache_path)
            except Exception as exc:
                self._log(f"[cache] failed to load merged frame, will rebuild: {cache_path}, error={exc}")
                cache_path.unlink(missing_ok=True)
        self._log(f"[data] build_model_frame start, log={log_filename}, max_rows={max_rows}")
        log_df = self._read_csv(log_filename, nrows=max_rows)
        user_df = self._read_csv(data_cfg["user_features"])
        item_ids = log_df[self.item_id_col].dropna().unique()
        self._log(f"[data] unique item_ids in {log_filename}: {len(item_ids)}")
        item_basic_df = self._read_item_features_for_ids(data_cfg["item_features_basic"], item_ids)
        item_stat_df = self._read_item_features_for_ids(data_cfg["item_features_stat"], item_ids)
        merged = log_df.merge(user_df, on=self.user_id_col, how="left")
        merged = merged.merge(item_basic_df, on=self.item_id_col, how="left")
        merged = merged.merge(item_stat_df, on=self.item_id_col, how="left")
        self._log(f"[data] merged frame for {log_filename}, shape={merged.shape}")
        if use_cache:
            save_frame(merged, cache_path)
            self._log(f"[cache] saved merged frame: {cache_path}")
        return merged

    def build_model_frame_from_logs(self, log_filenames: List[str], max_rows: Optional[int] = None) -> pd.DataFrame:
        if not log_filenames:
            raise ValueError("log_filenames must not be empty")
        if len(log_filenames) == 1:
            return self.build_model_frame(log_filenames[0], max_rows=max_rows)

        data_cfg = self.config["data"]
        cache_cfg = self.config.get("cache", {})
        use_cache = bool(cache_cfg.get("enabled", True))
        cache_payload = {
            "root_dir": str(self.data_root),
            "log_filenames": list(log_filenames),
            "max_rows": max_rows,
            "user_features": data_cfg["user_features"],
            "item_features_basic": data_cfg["item_features_basic"],
            "item_features_stat": data_cfg["item_features_stat"],
        }
        cache_key = make_cache_key("model_frame_multi_logs", cache_payload)
        cache_path = build_cache_path(self.config, "model_frame", cache_key, ".csv.gz")
        if use_cache and cache_path.exists():
            self._log(f"[cache] loading merged frame: {cache_path}")
            try:
                return load_frame(cache_path)
            except Exception as exc:
                self._log(f"[cache] failed to load merged frame, will rebuild: {cache_path}, error={exc}")
                cache_path.unlink(missing_ok=True)

        self._log(f"[data] build_model_frame_from_logs start, logs={log_filenames}, max_rows={max_rows}")
        log_frames = [self._read_csv(filename, nrows=max_rows) for filename in log_filenames]
        log_df = pd.concat(log_frames, ignore_index=True)
        user_df = self._read_csv(data_cfg["user_features"])
        item_ids = log_df[self.item_id_col].dropna().unique()
        self._log(f"[data] unique item_ids in {len(log_filenames)} logs: {len(item_ids)}")
        item_basic_df = self._read_item_features_for_ids(data_cfg["item_features_basic"], item_ids)
        item_stat_df = self._read_item_features_for_ids(data_cfg["item_features_stat"], item_ids)
        merged = log_df.merge(user_df, on=self.user_id_col, how="left")
        merged = merged.merge(item_basic_df, on=self.item_id_col, how="left")
        merged = merged.merge(item_stat_df, on=self.item_id_col, how="left")
        self._log(f"[data] merged frame for {len(log_filenames)} logs, shape={merged.shape}")
        if use_cache:
            save_frame(merged, cache_path)
            self._log(f"[cache] saved merged frame: {cache_path}")
        return merged

    def get_feature_columns(self) -> Tuple[List[str], List[str]]:
        feat_cfg = self.config["features"]
        return feat_cfg["dense_cols"], feat_cfg["categorical_cols"]
