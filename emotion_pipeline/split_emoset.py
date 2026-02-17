import os
import argparse
import pandas as pd
import numpy as np


def stratified_split_three_way(df, label_col, train_ratio, val_ratio, seed):
    """
    Split into train/val/test with stratification.
    train_ratio and val_ratio are fractions of the total dataset.
    test_ratio = 1 - train_ratio - val_ratio
    """
    rng = np.random.default_rng(seed)
    train_idx = []
    val_idx = []
    test_idx = []

    for label, sub in df.groupby(label_col):
        idx = sub.index.to_numpy().copy()
        rng.shuffle(idx)
        n = len(idx)
        train_cut = int(n * train_ratio)
        val_cut = int(n * (train_ratio + val_ratio))
        
        train_idx.extend(idx[:train_cut])
        val_idx.extend(idx[train_cut:val_cut])
        test_idx.extend(idx[val_cut:])

    return (df.loc[train_idx].reset_index(drop=True), 
            df.loc[val_idx].reset_index(drop=True), 
            df.loc[test_idx].reset_index(drop=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="/home/rdas/color_transfer/emoset_new/emoset_colorfulness_scene.csv")
    ap.add_argument("--train_out", default="/home/rdas/color_transfer/emoset_new/emoset_train_60.csv")
    ap.add_argument("--val_out", default="/home/rdas/color_transfer/emoset_new/emoset_val_20.csv")
    ap.add_argument("--test_out", default="/home/rdas/color_transfer/emoset_new/emoset_test_20.csv")
    ap.add_argument("--train_ratio", type=float, default=0.60)
    ap.add_argument("--val_ratio", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)

    if "emotion" not in df.columns:
        raise ValueError("CSV must include emotion column.")
    if "image_path" not in df.columns:
        raise ValueError("CSV must include image_path column.")

    df["emotion"] = df["emotion"].astype(str).str.lower()

    train_df, val_df, test_df = stratified_split_three_way(df, "emotion", args.train_ratio, args.val_ratio, args.seed)

    os.makedirs(os.path.dirname(args.train_out), exist_ok=True)
    os.makedirs(os.path.dirname(args.val_out), exist_ok=True)
    os.makedirs(os.path.dirname(args.test_out), exist_ok=True)

    train_df.to_csv(args.train_out, index=False)
    val_df.to_csv(args.val_out, index=False)
    test_df.to_csv(args.test_out, index=False)

    print(f"Saved train: {args.train_out} ({len(train_df)}) - {len(train_df)/len(df)*100:.1f}%")
    print(f"Saved val:   {args.val_out} ({len(val_df)}) - {len(val_df)/len(df)*100:.1f}%")
    print(f"Saved test:  {args.test_out} ({len(test_df)}) - {len(test_df)/len(df)*100:.1f}%")


if __name__ == "__main__":
    main()
