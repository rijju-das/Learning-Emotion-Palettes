"""Analyze a trained run: loss curves, per-class accuracy, confusion matrix.

This script is config-driven:
- Defaults come from emotion_pipeline/config.py (dataset paths + selected dataset).
- Defaults for checkpoint/trainer_state come from checkpoints/<dataset>/<variant>/.
- Output plots are written under outputs/<dataset>/analysis_training/.

Run (from repo root):
    python -m emotion_pipeline.analyze_training --variant attention
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import seaborn as sns

from .config import (
        DATASET_NAME,
        EMOTION_LABELS,
        get_checkpoint_dir,
        get_output_dir,
        get_paths,
        get_task_mode,
        get_train_variant,
        TrainConfig,
)
from .extended_config import ExtendedTrainConfig
from .attention_config import AttentionModelConfig
from .dataset_registry import get_dataset_info
from .models.dinov2_multitask import DinoV2EmotionVA
from .models.dinov2_multitask_extended import create_model
from .run_train_shared import make_transforms
from .training.emotion_trainer import EmotionTrainer
from .training.multitask_trainer import MultiTaskTrainer

def _resolve_cfg(variant: str):
    if variant == "base":
        return TrainConfig()
    if variant == "extended":
        return ExtendedTrainConfig()
    return AttentionModelConfig()


def _default_checkpoint_path(variant: str, which: str) -> Path:
    ckpt_dir = get_checkpoint_dir(variant)
    if which == "best":
        return ckpt_dir / "best_model.pt"
    if which == "final":
        return ckpt_dir / "final_model.pt"
    raise ValueError("which must be 'best' or 'final'")


def _auto_trainer_state_path(variant: str, task_mode: str) -> Path | None:
    ckpt_dir = get_checkpoint_dir(variant)
    candidates: list[str] = []

    if task_mode == "emotion_only":
        if variant == "base":
            candidates = ["trainer_state_emoset.pkl"]
        elif variant == "extended":
            candidates = ["trainer_state_extended_emoset.pkl"]
        else:
            candidates = ["trainer_state_attention_emoset.pkl"]
    else:
        if variant == "base":
            candidates = ["trainer_state_base.pkl"]
        elif variant == "extended":
            candidates = ["trainer_state_extended.pkl"]
        else:
            candidates = ["trainer_state_attention.pkl"]

    # Backward-compatible fallbacks if filenames changed.
    candidates += [
        "trainer_state.pkl",
        "trainer_state_base.pkl",
        "trainer_state_extended.pkl",
        "trainer_state_attention.pkl",
        "trainer_state_emoset.pkl",
        "trainer_state_extended_emoset.pkl",
        "trainer_state_attention_emoset.pkl",
    ]

    for name in candidates:
        p = ckpt_dir / name
        if p.exists():
            return p
    return None


def _load_trainer_state(path: Path | None) -> dict | None:
    if path is None:
        return None
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def _compute_per_class_accuracy_from_logits(logits: torch.Tensor, y: torch.Tensor, num_classes: int) -> dict[int, float]:
    pred = logits.argmax(dim=1)
    out: dict[int, float] = {}
    for c in range(num_classes):
        mask = (y == c)
        if int(mask.sum().item()) == 0:
            continue
        out[c] = float((pred[mask] == c).float().mean().item())
    return out


def _compute_confusion_matrix_from_logits(logits: torch.Tensor, y: torch.Tensor, num_classes: int) -> np.ndarray:
    pred = logits.argmax(dim=1)
    cm = torch.zeros(num_classes, num_classes, dtype=torch.int64)
    for i in range(y.shape[0]):
        cm[int(y[i].item()), int(pred[i].item())] += 1
    return cm.numpy()


def load_and_analyze(
    checkpoint_path: str | None = None,
    trainer_state_path: str | None = None,
    variant: str | None = None,
    which: str = "best",
    batch_size: int | None = None,
):
    """Load a trained model and analyze on the configured split.

    Notes:
    - During training, paths.test_csv is treated as *validation*.
    - This script analyzes whatever CSV you have configured as paths.test_csv.
    """

    if variant is None:
        variant = get_train_variant()
    task_mode = get_task_mode()
    cfg = _resolve_cfg(variant)
    paths = get_paths()
    out_dir = get_output_dir("analysis_training")
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = Path(checkpoint_path) if checkpoint_path is not None else _default_checkpoint_path(variant, which)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ts_path: Path | None
    if trainer_state_path is not None:
        ts_path = Path(trainer_state_path)
    else:
        ts_path = _auto_trainer_state_path(variant, task_mode)

    trainer_state = _load_trainer_state(ts_path)

    print(f"Dataset: {DATASET_NAME}")
    print(f"Variant: {variant}")
    print(f"Task mode: {task_mode}")
    print(f"Device: {cfg.device}")
    print(f"Checkpoint: {ckpt_path}")
    print(f"Trainer state: {ts_path if ts_path is not None else '(not found)'}")
    print(f"Outputs: {out_dir}")

    # Build model matching the variant.
    if variant == "base":
        model = DinoV2EmotionVA(
            backbone_name=cfg.backbone_name,
            use_cls_plus_patchmean=True,
            dropout=cfg.dropout,
            num_emotions=cfg.num_emotions,
            va_dims=cfg.va_dims,
        )
    else:
        model = create_model(
            model_type=cfg.model_type,
            backbone_name=cfg.backbone_name,
            dropout=cfg.dropout,
            use_cls_plus_patchmean=True,
            num_queries=cfg.num_queries,
            num_heads=cfg.num_attention_heads,
            num_emotions=cfg.num_emotions,
            va_dims=cfg.va_dims,
        )

    state = torch.load(ckpt_path, map_location=cfg.device)
    model.load_state_dict(state)
    model = model.to(cfg.device)
    model.eval()

    ds_info = get_dataset_info(DATASET_NAME)
    class_names = [c for c in ds_info.class_names]
    num_classes = len(class_names)

    test_ds = ds_info.dataset_cls(
        str(paths.test_csv),
        str(paths.img_root),
        transform=make_transforms(cfg.image_size, train=False),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=int(batch_size or cfg.batch_size),
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )
    print(f"Eval split: {paths.test_csv} (n={len(test_ds)})")

    if task_mode == "multitask":
        train_ds = ds_info.dataset_cls(
            str(paths.train_csv),
            str(paths.img_root),
            transform=make_transforms(cfg.image_size, train=True),
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=int(batch_size or cfg.batch_size),
            shuffle=True,
            num_workers=cfg.num_workers,
            pin_memory=True,
        )
        trainer = MultiTaskTrainer(model, train_loader, test_loader, cfg.device, lam_va=getattr(cfg, "lam_va", 1.0))
        per_class_acc = trainer.get_per_class_accuracy(num_classes=num_classes)
        cm = trainer.get_confusion_matrix(num_classes=num_classes)
        eval_metrics = trainer.evaluate(num_classes=num_classes)
        print(f"Overall: acc={eval_metrics['acc']:.4f} f1={eval_metrics['f1']:.4f} rmse_va={eval_metrics['rmse_va']:.4f}")
    else:
        trainer = EmotionTrainer(
            model,
            train_loader=test_loader,
            test_loader=test_loader,
            device=cfg.device,
            checkpoint_dir=None,
        )
        eval_metrics = trainer.evaluate(num_classes=num_classes)
        logits = eval_metrics["logits"]
        y = eval_metrics["y"]
        per_class_acc = _compute_per_class_accuracy_from_logits(logits, y, num_classes=num_classes)
        cm = _compute_confusion_matrix_from_logits(logits, y, num_classes=num_classes)
        print(f"Overall: acc={eval_metrics['acc']:.4f} f1={eval_metrics['f1']:.4f}")

    # Print per-class accuracy table.
    print("\n" + "=" * 60)
    print("PER-CLASS ACCURACY")
    print("=" * 60)
    for class_id in range(num_classes):
        name = None
        if class_id in EMOTION_LABELS:
            name = EMOTION_LABELS[class_id]
        elif class_id < len(class_names):
            name = class_names[class_id]
        else:
            name = f"Class {class_id}"
        acc = per_class_acc.get(class_id, 0.0)
        print(f"  {str(name):12s}: {acc * 100:6.2f}%")

    if len(per_class_acc) > 0:
        avg_acc = float(np.mean(list(per_class_acc.values())))
        print(f"  {'Average':12s}: {avg_acc * 100:6.2f}%")

    # Print confusion matrix counts.
    print("\n" + "=" * 60)
    print("CONFUSION MATRIX")
    print("=" * 60)
    header = "        " + "  ".join([str(class_names[i])[:3] for i in range(num_classes)])
    print("\nPredicted →")
    print("True ↓")
    print(header)
    for i in range(num_classes):
        row = f"{str(class_names[i])[:3]:6s} | " + " ".join([f"{cm[i, j]:4.0f}" for j in range(num_classes)])
        print(row)

    # Plot outputs.
    print("\n[1/3] Plotting loss curves...")
    plot_loss_curves(trainer_state, out_dir)
    print("[2/3] Plotting per-class accuracy...")
    plot_per_class_accuracy(per_class_acc, class_names, out_dir)
    print("[3/3] Plotting confusion matrix...")
    plot_confusion_matrix(cm, class_names, out_dir)

    print(f"\n✓ All plots saved to {out_dir}")

def plot_loss_curves(trainer_state: dict | None, output_dir: Path):
    """Plot train/val loss + accuracy curves from trainer_state."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    if trainer_state and len(trainer_state.get("train_losses", [])) > 0:
        epochs = range(1, len(trainer_state["train_losses"]) + 1)
        
        # Loss curve
        ax1.plot(epochs, trainer_state["train_losses"], 'o-', label='Train Loss', linewidth=2, markersize=4)
        ax1.plot(epochs, trainer_state["val_losses"], 's-', label='Val Loss', linewidth=2, markersize=4)
        ax1.set_xlabel("Epoch", fontsize=11)
        ax1.set_ylabel("Loss", fontsize=11)
        ax1.set_title("Train/Test Loss Curves", fontsize=12, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(alpha=0.3)
        
        # Accuracy curve
        ax2.plot(epochs, [a*100 for a in trainer_state["train_accs"]], 'o-', label='Train Accuracy', linewidth=2, markersize=4)
        ax2.plot(epochs, [a*100 for a in trainer_state["val_accs"]], 's-', label='Val Accuracy', linewidth=2, markersize=4)
        ax2.set_xlabel("Epoch", fontsize=11)
        ax2.set_ylabel("Accuracy (%)", fontsize=11)
        ax2.set_title("Train/Test Accuracy Curves", fontsize=12, fontweight='bold')
        ax2.legend(fontsize=10)
        ax2.grid(alpha=0.3)
    else:
        ax1.text(0.5, 0.5, "No trainer state found.\n\n"
                 "Run training first to generate trainer_state.pkl",
                 ha="center", va="center", fontsize=12, transform=ax1.transAxes)
        ax1.axis("off")
        ax2.axis("off")
    
    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "loss_curves.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved: {path}")

def plot_per_class_accuracy(per_class_acc: dict[int, float], class_names: list[str], output_dir: Path):
    """Plot per-class accuracy as bar chart."""
    emotions = [str(class_names[i]) for i in range(len(class_names))]
    accs = [per_class_acc.get(i, 0.0) * 100 for i in range(len(class_names))]
    
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(emotions, accs, color="steelblue", alpha=0.7, edgecolor="navy")
    
    # Add value labels on bars
    for bar, acc in zip(bars, accs):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{acc:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title("Per-Class Accuracy on Test Set", fontsize=14, fontweight='bold')
    ax.set_ylim([0, 100])
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "per_class_accuracy.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved: {path}")

def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], output_dir: Path):
    """Plot confusion matrix as heatmap."""
    emotions = [str(c) for c in class_names]
    
    # Normalize by row (true class) for better interpretation
    cm_normalized = cm / (cm.sum(axis=1, keepdims=True) + 1e-10)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Raw counts
    sns.heatmap(cm, annot=True, fmt=".0f", cmap="Blues", 
                xticklabels=emotions, yticklabels=emotions, ax=ax1, cbar_kws={"label": "Count"})
    ax1.set_title("Confusion Matrix (Raw Counts)", fontsize=12, fontweight='bold')
    ax1.set_ylabel("True Label", fontsize=11)
    ax1.set_xlabel("Predicted Label", fontsize=11)
    
    # Normalized (per-class)
    sns.heatmap(cm_normalized, annot=True, fmt=".2f", cmap="RdYlGn", vmin=0, vmax=1,
                xticklabels=emotions, yticklabels=emotions, ax=ax2, cbar_kws={"label": "Proportion"})
    ax2.set_title("Confusion Matrix (Normalized by True Class)", fontsize=12, fontweight='bold')
    ax2.set_ylabel("True Label", fontsize=11)
    ax2.set_xlabel("Predicted Label", fontsize=11)
    
    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "confusion_matrix.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved: {path}")
    
    # Print top misclassifications
    print("\nTop Misclassifications:")
    misclass = []
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if i != j:
                misclass.append((str(class_names[i]), str(class_names[j]), cm[i, j]))
    
    misclass.sort(key=lambda x: x[2], reverse=True)
    for true_label, pred_label, count in misclass[:5]:
        if count > 0:
            print(f"  {true_label} misclassified as {pred_label}: {int(count)} samples")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default=get_train_variant(), choices=["base", "extended", "attention"])
    ap.add_argument("--which", default="best", choices=["best", "final"])
    ap.add_argument("--checkpoint", default=None, help="Explicit checkpoint .pt path")
    ap.add_argument("--trainer_state", default=None, help="Explicit trainer_state .pkl path")
    ap.add_argument("--batch_size", type=int, default=None)
    args = ap.parse_args()

    load_and_analyze(
        checkpoint_path=args.checkpoint,
        trainer_state_path=args.trainer_state,
        variant=args.variant,
        which=args.which,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
