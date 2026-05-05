import argparse
from pathlib import Path

import pandas as pd


def filter_item_table_by_ids(src_path: Path, dst_path: Path, item_id_col: str, item_ids: set, chunksize: int = 200000) -> int:
    matched = []
    for chunk in pd.read_csv(src_path, chunksize=chunksize):
        out = chunk[chunk[item_id_col].isin(item_ids)]
        if not out.empty:
            matched.append(out)
    if matched:
        merged = pd.concat(matched, ignore_index=True)
    else:
        merged = pd.DataFrame(columns=[item_id_col])
    merged.to_csv(dst_path, index=False)
    return len(merged)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--sample-frac", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--user-id-col", default="user_id")
    parser.add_argument("--item-id-col", default="video_id")
    args = parser.parse_args()

    src_root = Path(args.source_root)
    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)

    train_log_name = "log_standard_4_08_to_4_21_1k.csv"
    valid_log_name = "log_standard_4_22_to_5_08_1k.csv"
    user_feat_name = "user_features_1k.csv"
    item_basic_name = "video_features_basic_1k.csv"
    item_stat_name = "video_features_statistic_1k.csv"

    train_log = pd.read_csv(src_root / train_log_name)
    valid_log = pd.read_csv(src_root / valid_log_name)

    train_sample = train_log.sample(frac=args.sample_frac, random_state=args.seed)
    valid_sample = valid_log.sample(frac=args.sample_frac, random_state=args.seed)

    train_sample = train_sample.sort_values("time_ms", kind="mergesort").reset_index(drop=True)
    valid_sample = valid_sample.sort_values("time_ms", kind="mergesort").reset_index(drop=True)

    train_sample.to_csv(out_root / train_log_name, index=False)
    valid_sample.to_csv(out_root / valid_log_name, index=False)

    sampled_user_ids = set(train_sample[args.user_id_col].dropna().unique()).union(
        set(valid_sample[args.user_id_col].dropna().unique())
    )
    sampled_item_ids = set(train_sample[args.item_id_col].dropna().unique()).union(
        set(valid_sample[args.item_id_col].dropna().unique())
    )

    user_features = pd.read_csv(src_root / user_feat_name)
    user_out = user_features[user_features[args.user_id_col].isin(sampled_user_ids)].copy()
    user_out.to_csv(out_root / user_feat_name, index=False)

    item_basic_rows = filter_item_table_by_ids(
        src_root / item_basic_name,
        out_root / item_basic_name,
        args.item_id_col,
        sampled_item_ids,
    )
    item_stat_rows = filter_item_table_by_ids(
        src_root / item_stat_name,
        out_root / item_stat_name,
        args.item_id_col,
        sampled_item_ids,
    )

    print(
        {
            "train_rows": len(train_sample),
            "valid_rows": len(valid_sample),
            "user_feature_rows": len(user_out),
            "item_basic_rows": item_basic_rows,
            "item_stat_rows": item_stat_rows,
            "output_root": str(out_root),
            "sample_frac": args.sample_frac,
            "seed": args.seed,
        }
    )


if __name__ == "__main__":
    main()
