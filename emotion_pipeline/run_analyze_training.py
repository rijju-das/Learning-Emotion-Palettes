"""Analyze a trained run: loss curves, per-class accuracy, confusion matrix.

This script is config-driven:
- Defaults come from emotion_pipeline/config.py (dataset paths + selected dataset).
- Defaults for checkpoint/trainer_state come from checkpoints/<dataset>/<variant>/.
- Output plots are written under outputs/<dataset>/analysis_training/.

Run (from repo root):
    python -m emotion_pipeline.analyze_training --variant attention
    python -m emotion_pipeline.analyze_training --compare_variants  # Compare all variants
    python -m emotion_pipeline.analyze_training --compare_datasets all  # Best variants across datasets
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
    out_dir = get_output_dir("analysis_training") / variant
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
        ax1.set_xlabel("Epoch", fontsize=20)
        ax1.set_ylabel("Loss", fontsize=20)
        ax1.set_title("Train/Test Loss Curves", fontsize=20, fontweight='bold')
        ax1.tick_params(axis="both", labelsize=20)
        ax1.legend(fontsize=14)
        ax1.grid(alpha=0.3)
        
        # Accuracy curve
        ax2.plot(epochs, [a*100 for a in trainer_state["train_accs"]], 'o-', label='Train Accuracy', linewidth=2, markersize=4)
        ax2.plot(epochs, [a*100 for a in trainer_state["val_accs"]], 's-', label='Val Accuracy', linewidth=2, markersize=4)
        ax2.set_xlabel("Epoch", fontsize=20)
        ax2.set_ylabel("Accuracy (%)", fontsize=20)
        ax2.set_title("Train/Test Accuracy Curves", fontsize=20, fontweight='bold')
        ax2.tick_params(axis="both", labelsize=20)
        ax2.legend(fontsize=14)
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
    
    ax.set_ylabel("Accuracy (%)", fontsize=20)
    ax.set_title("Per-Class Accuracy on Test Set", fontsize=20, fontweight='bold')
    ax.tick_params(axis="both", labelsize=20)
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
    ax1.set_title("Confusion Matrix (Raw Counts)", fontsize=20, fontweight='bold')
    ax1.set_ylabel("True Label", fontsize=20)
    ax1.set_xlabel("Predicted Label", fontsize=20)
    ax1.tick_params(axis="both", labelsize=20)
    
    # Normalized (per-class)
    sns.heatmap(cm_normalized, annot=True, fmt=".2f", cmap="RdYlGn", vmin=0, vmax=1,
                xticklabels=emotions, yticklabels=emotions, ax=ax2, cbar_kws={"label": "Proportion"})
    ax2.set_title("Confusion Matrix (Normalized by True Class)", fontsize=20, fontweight='bold')
    ax2.set_ylabel("True Label", fontsize=20)
    ax2.set_xlabel("Predicted Label", fontsize=20)
    ax2.tick_params(axis="both", labelsize=20)
    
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



def plot_variants_comparison(variants, task_mode, output_dir):
    """Plot loss/accuracy curves comparing all variants for the current dataset.
    
    Shows both training (dashed) and validation (solid) curves for each variant
    in separate loss and accuracy plots.
    """
    # Fixed palette for consistent variant coloring across runs/plots
    variant_palette = {
        "base": "#1f77b4",      # blue
        "extended": "#ff7f0e",  # orange
        "attention": "#2ca02c", # green
    }
    fallback_colors = plt.cm.tab20(np.linspace(0, 1, max(len(variants), 1)))
    
    # Collect data from all variants
    variant_data = []
    for idx, variant in enumerate(variants):
        ts_path = _auto_trainer_state_path(variant, task_mode)
        if ts_path is None or not ts_path.exists():
            print(f"[WARN] Missing trainer_state for variant={variant}")
            continue
        
        state = _load_trainer_state(ts_path)
        if not state or not state.get("val_losses"):
            continue
        
        color = variant_palette.get(variant, fallback_colors[idx % len(fallback_colors)])
        variant_data.append({
            'variant': variant,
            'state': state,
            'color': color
        })
    
    if not variant_data:
        print("[WARN] No variant trainer states found for comparison.")
        return
    
    # Create separate loss plot
    fig_loss, ax_loss = plt.subplots(figsize=(12, 7))
    for data in variant_data:
        variant = data['variant']
        state = data['state']
        color = data['color']
        epochs = range(1, len(state["val_losses"]) + 1)
        
        ax_loss.plot(epochs, state["val_losses"], '-', 
                    label=f"{variant} (val)", linewidth=2.5, color=color, alpha=0.9)
        if state.get("train_losses"):
            ax_loss.plot(epochs, state["train_losses"], '--', 
                        label=f"{variant} (train)", linewidth=2, color=color, alpha=0.6)
    
    ax_loss.set_xlabel("Epoch", fontsize=26)
    ax_loss.set_ylabel("Loss", fontsize=26)
    ax_loss.tick_params(axis="both", labelsize=26)
    ax_loss.legend(fontsize=22, ncol=1, loc='best', framealpha=0.9)
    ax_loss.grid(alpha=0.3)
    plt.tight_layout()
    
    path_loss = output_dir / "variants_loss_comparison.png"
    plt.savefig(path_loss, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved: {path_loss}")
    
    # Create separate accuracy plot
    fig_acc, ax_acc = plt.subplots(figsize=(12, 7))
    for data in variant_data:
        variant = data['variant']
        state = data['state']
        color = data['color']
        epochs = range(1, len(state["val_accs"]) + 1)
        
        ax_acc.plot(epochs, [a*100 for a in state["val_accs"]], '-', 
                   label=f"{variant} (val)", linewidth=2.5, color=color, alpha=0.9)
        if state.get("train_accs"):
            ax_acc.plot(epochs, [a*100 for a in state["train_accs"]], '--', 
                       label=f"{variant} (train)", linewidth=2, color=color, alpha=0.6)
    
    ax_acc.set_xlabel("Epoch", fontsize=26)
    ax_acc.set_ylabel("Accuracy (%)", fontsize=26)
    ax_acc.tick_params(axis="both", labelsize=26)
    ax_acc.set_ylim(0, 100)
    ax_acc.legend(fontsize=22, ncol=1, loc='best', framealpha=0.9)
    ax_acc.grid(alpha=0.3)
    plt.tight_layout()
    
    path_acc = output_dir / "variants_accuracy_comparison.png"
    plt.savefig(path_acc, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved: {path_acc}")
    print(f"  Visualization: Solid lines = validation, Dashed lines = training")
    
def plot_datasets_best_variants(datasets, criterion="max_val_acc"):
    """Plot best variant for each dataset in a single comparison plot.
    
    Shows both training (dashed) and validation (solid) curves for the best
    variant of each dataset in one efficient visualization.
    """
    from .config import get_checkpoint_dir
    
    # Single accuracy plot with train + val for all datasets
    fig, ax = plt.subplots(figsize=(14, 7))
    best_accs = []
    ds_labels = []
    
    # Define color cycle
    colors = plt.cm.tab10(np.linspace(0, 1, len(datasets)))
    
    for idx, ds in enumerate(datasets):
        best_variant = None
        best_score = -float('inf')
        best_state = None
        
        for variant in ["base", "extended", "attention"]:
            # We need to temporarily look at each dataset's checkpoint dir
            ckpt_dir = Path(f"checkpoints/{ds}/{variant}")
            if not ckpt_dir.exists():
                continue
            
            # Find trainer state
            candidates = list(ckpt_dir.glob("trainer_state*.pkl"))
            if not candidates:
                continue
            
            state = _load_trainer_state(candidates[0])
            if not state or not state.get("val_accs"):
                continue
            
            val_accs = np.asarray(state["val_accs"], dtype=np.float32)
            score = float(np.max(val_accs)) if val_accs.size > 0 else -float('inf')
            
            if score > best_score:
                best_score = score
                best_variant = variant
                best_state = state
        
        if best_state is not None:
            color = colors[idx]
            val_accs = np.asarray(best_state["val_accs"], dtype=np.float32) * 100.0
            epochs = np.arange(1, val_accs.size + 1)
            
            # Plot validation (solid) and training (dashed)
            ax.plot(epochs, val_accs, '-', 
                   label=f"{ds} ({best_variant}) val", linewidth=2.5, color=color, alpha=0.9)
            
            if best_state.get("train_accs"):
                train_accs = np.asarray(best_state["train_accs"], dtype=np.float32) * 100.0
                ax.plot(epochs, train_accs, '--', 
                       label=f"{ds} ({best_variant}) train", linewidth=2, color=color, alpha=0.6)
            
            best_accs.append(float(np.max(val_accs)))
            ds_labels.append(f"{ds}\n({best_variant})")
    
    ax.set_xlabel("Epoch", fontsize=20)
    ax.set_ylabel("Accuracy (%)", fontsize=20)
    ax.set_title("Best Variant per Dataset — Train/Val Accuracy", fontsize=20, fontweight='bold')
    ax.tick_params(axis="both", labelsize=20)
    ax.set_ylim(0, 100)
    ax.legend(fontsize=11, ncol=2, loc='best', framealpha=0.9, bbox_to_anchor=(1.05, 1), borderaxespad=0)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    
    out_dir = Path("outputs/analysis_training/cross_dataset")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "best_variants_accuracy_all.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved: {path}")
    print(f"  Single plot: All datasets with train (dashed) and val (solid) accuracy")
    
    # Bar chart
    if ds_labels:
        fig, ax = plt.subplots(figsize=(max(10, 1.3 * len(ds_labels)), 5))
        bars = ax.bar(ds_labels, best_accs)
        ax.set_xlabel("Dataset (Variant)", fontsize=20)
        ax.set_ylabel("Best Val Accuracy (%)", fontsize=20)
        ax.set_title("Best Validation Accuracy per Dataset", fontsize=20, fontweight='bold')
        ax.tick_params(axis="both", labelsize=20)
        ax.set_ylim(0, 100)
        ax.grid(axis='y', alpha=0.3)
        
        for bar, acc in zip(bars, best_accs):
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                    f'{acc:.1f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        path = out_dir / "best_variants_bar.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"✓ Saved: {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default=get_train_variant(), choices=["base", "extended", "attention"])
    ap.add_argument("--which", default="best", choices=["best", "final"])
    ap.add_argument("--checkpoint", default=None, help="Explicit checkpoint .pt path")
    ap.add_argument("--trainer_state", default=None, help="Explicit trainer_state .pkl path")
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--compare_variants", action="store_true", help="Compare all variants for current dataset")
    ap.add_argument("--compare_datasets", default=None, help="Compare best variants across datasets (comma-separated or 'all')")
    args = ap.parse_args()
    
    # Cross-dataset comparison
    if args.compare_datasets:
        if args.compare_datasets.lower() == "all":
            ckpt_root = Path("checkpoints")
            if ckpt_root.exists():
                datasets = sorted([p.name for p in ckpt_root.iterdir() if p.is_dir()])
            else:
                datasets = []
        else:
            datasets = [d.strip() for d in args.compare_datasets.split(",") if d.strip()]
        
        if datasets:
            print(f"Comparing best variants across datasets: {', '.join(datasets)}")
            plot_datasets_best_variants(datasets)
        else:
            print("[ERROR] No datasets found for comparison.")
        return
    
    # Cross-variant comparison for current dataset
    if args.compare_variants:
        task_mode = get_task_mode()
        out_dir = get_output_dir("analysis_training") / "compare_variants"
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"Comparing all variants for dataset: {DATASET_NAME}")
        plot_variants_comparison(["base", "extended", "attention"], task_mode, out_dir)
        return
    
    # Standard single-variant analysis
    load_and_analyze(
        checkpoint_path=args.checkpoint,
        trainer_state_path=args.trainer_state,
        variant=args.variant,
        which=args.which,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
