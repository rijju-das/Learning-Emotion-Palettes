import os
import argparse
import pandas as pd
import numpy as np

from .data.emotion6 import EMOTIONS


def stratified_split(df, label_col, train_ratio, seed):
    rng = np.random.default_rng(seed)
    train_idx = []
    test_idx = []

    for label, sub in df.groupby(label_col):
        idx = sub.index.to_numpy().copy()
        rng.shuffle(idx)
        cut = int(len(idx) * train_ratio)
        train_idx.extend(idx[:cut])
        test_idx.extend(idx[cut:])

    return df.loc[train_idx].reset_index(drop=True), df.loc[test_idx].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="/home/rdas/color_transfer/Emotion6/Emotion6_groundtruth1.csv")
    ap.add_argument("--train_out", default="/home/rdas/color_transfer/Emotion6/emotion6_ori_train_80.csv")
    ap.add_argument("--test_out", default="/home/rdas/color_transfer/Emotion6/emotion6_ori_test_20.csv")
    ap.add_argument("--train_ratio", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)

    if "filename" not in df.columns:
        raise ValueError("CSV must include filename column.")

    df["label"] = df["filename"].astype(str).str.split("/").str[0].str.lower()
    df = df[df["label"].isin(EMOTIONS)].reset_index(drop=True)

    train_df, test_df = stratified_split(df, "label", args.train_ratio, args.seed)

    os.makedirs(os.path.dirname(args.train_out), exist_ok=True)
    os.makedirs(os.path.dirname(args.test_out), exist_ok=True)

    train_df.to_csv(args.train_out, index=False)
    test_df.to_csv(args.test_out, index=False)

    print(f"Saved train: {args.train_out} ({len(train_df)})")
    print(f"Saved test:  {args.test_out} ({len(test_df)})")


if __name__ == "__main__":
    main()
