import os
import pandas as pd
from PIL import Image
import torch
from .base import BaseDataset

EMOSET_NEW_EMOTIONS = [
    "amusement",
    "anger",
    "contentment",
    "disgust",
    "excitement",
    "fear",
    "sadness",
    "awe",
]
EMO2ID = {e: i for i, e in enumerate(EMOSET_NEW_EMOTIONS)}


class EmoSetNewDataset(BaseDataset):
    """
    EmoSet dataset loader.

    Expects CSV with:
      - image_path
      - emotion
      - brightness, colorfulness (ignored for targets)
    """

    def __init__(
        self,
        csv_path: str,
        img_root: str,
        transform=None,
        use_scaled_va: bool = True,
        return_soft: bool = False,
    ):
        self.df = pd.read_csv(csv_path).copy()
        self.img_root = img_root
        self.transform = transform
        self.use_scaled_va = use_scaled_va
        self.return_soft = return_soft

        if "image_path" not in self.df.columns:
            raise ValueError("CSV must include image_path column.")
        if "emotion" not in self.df.columns:
            raise ValueError("CSV must include emotion column.")

        self.df["label_str"] = self.df["emotion"].astype(str).str.lower()
        self.df = self.df[self.df["label_str"].isin(EMOSET_NEW_EMOTIONS)].reset_index(drop=True)

        self.soft_cols = [f"prob. {e}" for e in EMOSET_NEW_EMOTIONS]
        self.has_soft = all(c in self.df.columns for c in self.soft_cols)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        rel_path = row["image_path"]
        img_path = rel_path if os.path.isabs(rel_path) else os.path.join(self.img_root, rel_path)
        img = Image.open(img_path).convert("RGB")

        if self.transform:
            img = self.transform(img)

        y = torch.tensor(EMO2ID[row["label_str"]], dtype=torch.long)

        # No VA columns for EmoSet: return zeros to keep VA head shape consistent.
        va = torch.zeros(2, dtype=torch.float32)

        if self.return_soft and self.has_soft:
            soft = torch.tensor(row[self.soft_cols].values, dtype=torch.float32)
            soft = soft / (soft.sum() + 1e-12)
            return img, y, va, soft

        return img, y, va

    def num_classes(self) -> int:
        return len(EMOSET_NEW_EMOTIONS)

    def class_names(self) -> list[str]:
        return EMOSET_NEW_EMOTIONS
