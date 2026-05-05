from typing import List, Tuple

import pandas as pd


BASE_DROP_COLS = [
    "date",
    "hourmin",
    "time_ms",
    "play_time_ms",
    "duration_ms",
    "profile_stay_time",
    "comment_stay_time",
    "is_profile_enter",
    "is_rand",
]


def filter_available_columns(df: pd.DataFrame, dense_cols: List[str], categorical_cols: List[str]) -> Tuple[List[str], List[str]]:
    dense = [col for col in dense_cols if col in df.columns]
    categorical = [col for col in categorical_cols if col in df.columns]
    return dense, categorical


def prepare_frame(df: pd.DataFrame, target_col: str, dense_cols: List[str], categorical_cols: List[str]):
    dense, categorical = filter_available_columns(df, dense_cols, categorical_cols)
    keep_cols = list(dict.fromkeys(dense + categorical + [target_col]))
    frame = df[keep_cols].copy()
    frame = frame.dropna(subset=[target_col])
    frame[target_col] = frame[target_col].astype(int)
    return frame, dense, categorical
