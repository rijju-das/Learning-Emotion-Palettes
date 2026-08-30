"""
Analyze / compare trained runs across variants and datasets.

Adds:
1) Per-dataset: overlay ALL variants for train/val loss + acc.
2) Across datasets: overlay BEST variant per dataset + bar chart of best val acc.
3) (Optional) Calibration: Reliability diagram + ECE for best variant per dataset.

Run (from repo root):
  python -m emotion_pipeline.analyze_training_compare --datasets all
  python -m emotion_pipeline.analyze_training_compare --datasets emoset,fi,artphoto
  python -m emotion_pipeline.analyze_training_compare --variants base,attention --criterion max_val_acc
  python -m emotion_pipeline.analyze_training_compare --datasets emoset,fi --calibration
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt

# ----------------------------
# IO helpers
# ----------------------------

_CANDIDATE_TRAINER_STATES = [
    # multitask-style
    "trainer_state_base.pkl",
    "trainer_state_extended.pkl",
    "trainer_state_attention.pkl",
    # emotion-only-style
    "trainer_state_emoset.pkl",
    "trainer_state_extended_emoset.pkl",
    "trainer_state_attention_emoset.pkl",
    # generic fallbacks
    "trainer_state.pkl",
]


def _discover_datasets(checkpoints_root: Path) -> List[str]:
    if not checkpoints_root.exists():
        return []
    return sorted([p.name for p in checkpoints_root.iterdir() if p.is_dir()])


def _load_trainer_state(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def _auto_trainer_state_path(ckpt_variant_dir: Path) -> Optional[Path]:
    # 1) try known filenames
    for name in _CANDIDATE_TRAINER_STATES:
        p = ckpt_variant_dir / name
        if p.exists():
            return p

    # 2) fallback: any trainer_state*.pkl
    candidates = sorted(ckpt_variant_dir.glob("trainer_state*.pkl"))
    return candidates[0] if candidates else None


def _get_curve(state: dict, key: str) -> np.ndarray:
    arr = state.get(key, [])
    if arr is None:
        return np.array([], dtype=np.float32)
    return np.asarray(arr, dtype=np.float32)


def _score_variant(state: dict, criterion: str) -> float:
    """
    Higher is better (even for loss criterion we return negative loss so "max" still works).
    """
    val_acc = _get_curve(state, "val_accs")
    val_loss = _get_curve(state, "val_losses")

    if criterion == "max_val_acc":
        return float(np.max(val_acc)) if val_acc.size > 0 else -np.inf
    if criterion == "last_val_acc":
        return float(val_acc[-1]) if val_acc.size > 0 else -np.inf
    if criterion == "min_val_loss":
        return -float(np.min(val_loss)) if val_loss.size > 0 else -np.inf
    if criterion == "last_val_loss":
        return -float(val_loss[-1]) if val_loss.size > 0 else -np.inf

    raise ValueError(f"Unknown criterion: {criterion}")


def _resolve_checkpoint_path(ckpt_variant_dir: Path, which: str = "best") -> Optional[Path]:
    """
    Returns checkpoints/<dataset>/<variant>/{best_model.pt|final_model.pt} if exists.
    """
    if which == "best":
        p = ckpt_variant_dir / "best_model.pt"
        if p.exists():
            return p
    if which == "final":
        p = ckpt_variant_dir / "final_model.pt"
        if p.exists():
            return p

    # fallback order
    for name in ("best_model.pt", "final_model.pt"):
        p = ckpt_variant_dir / name
        if p.exists():
            return p
    return None


# ----------------------------
# Plotting: compare variants (trainer_state only)
# ----------------------------

def plot_variants_for_dataset(
    dataset: str,
    variants: List[str],
    checkpoints_root: Path,
    outputs_root: Path,
    show_train: bool = True,
):
    out_dir = outputs_root / dataset / "analysis_training" / "compare_variants"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(14, 5))
    ax_loss.tick_params(axis="x", labelsize=20)
    ax_loss.tick_params(axis="y", labelsize=20)
    ax_acc.tick_params(axis="x", labelsize=20)
    ax_acc.tick_params(axis="y", labelsize=20)

    any_plotted = False

    for variant in variants:
        ckpt_variant_dir = checkpoints_root / dataset / variant
        ts_path = _auto_trainer_state_path(ckpt_variant_dir)
        if ts_path is None:
            print(f"[WARN] Missing trainer_state for dataset={dataset} variant={variant} at {ckpt_variant_dir}")
            continue

        state = _load_trainer_state(ts_path)
        if not state:
            print(f"[WARN] Empty/invalid trainer_state: {ts_path}")
            continue

        train_losses = _get_curve(state, "train_losses")
        val_losses = _get_curve(state, "val_losses")
        train_accs = _get_curve(state, "train_accs") * 100.0
        val_accs = _get_curve(state, "val_accs") * 100.0

        # Loss subplot
        if val_losses.size > 0:
            ax_loss.plot(np.arange(1, val_losses.size + 1), val_losses, label=f"{variant} (val)")
            any_plotted = True
        if show_train and train_losses.size > 0:
            ax_loss.plot(
                np.arange(1, train_losses.size + 1),
                train_losses,
                linestyle="--",
                label=f"{variant} (train)",
            )

        # Accuracy subplot
        if val_accs.size > 0:
            ax_acc.plot(np.arange(1, val_accs.size + 1), val_accs, label=f"{variant} (val)")
            any_plotted = True
        if show_train and train_accs.size > 0:
            ax_acc.plot(
                np.arange(1, train_accs.size + 1),
                train_accs,
                linestyle="--",
                label=f"{variant} (train)",
            )

    ax_loss.set_title(f"{dataset}: Loss Curves (variants)", fontsize=20)
    ax_loss.set_xlabel("Epoch", fontsize=20)
    ax_loss.set_ylabel("Loss", fontsize=20)
    ax_loss.tick_params(axis="both", labelsize=20)
    ax_loss.grid(alpha=0.3)

    ax_acc.set_title(f"{dataset}: Accuracy Curves (variants)", fontsize=20)
    ax_acc.set_xlabel("Epoch", fontsize=20)
    ax_acc.set_ylabel("Accuracy (%)", fontsize=20)
    ax_acc.tick_params(axis="both", labelsize=20)
    ax_acc.set_ylim(0, 100)
    ax_acc.grid(alpha=0.3)

    handles, labels = ax_acc.get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True)

    fig.tight_layout(rect=[0, 0, 1, 0.90])

    if not any_plotted:
        plt.close(fig)
        print(f"[WARN] No curves plotted for dataset={dataset}.")
        return

    out_path = out_dir / "variants_loss_accuracy.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ Saved: {out_path}")


def pick_best_variant_per_dataset(
    dataset: str,
    variants: List[str],
    checkpoints_root: Path,
    criterion: str,
) -> Optional[Tuple[str, dict]]:
    best_variant = None
    best_state = None
    best_score = -np.inf

    for variant in variants:
        ckpt_variant_dir = checkpoints_root / dataset / variant
        ts_path = _auto_trainer_state_path(ckpt_variant_dir)
        if ts_path is None:
            continue
        state = _load_trainer_state(ts_path)
        if not state:
            continue
        score = _score_variant(state, criterion=criterion)
        if score > best_score:
            best_score = score
            best_variant = variant
            best_state = state

    if best_variant is None or best_state is None:
        return None
    return best_variant, best_state


def plot_best_variants_across_datasets(
    datasets: List[str],
    variants: List[str],
    checkpoints_root: Path,
    outputs_root: Path,
    criterion: str = "max_val_acc",
):
    out_dir = outputs_root / "analysis_training" / "compare_datasets"
    out_dir.mkdir(parents=True, exist_ok=True)

    best_info: List[Tuple[str, str, np.ndarray]] = []  # (dataset, variant, val_accs[%])

    for ds in datasets:
        picked = pick_best_variant_per_dataset(ds, variants, checkpoints_root, criterion)
        if picked is None:
            print(f"[WARN] Could not pick best variant for dataset={ds}")
            continue
        best_variant, state = picked
        val_accs = _get_curve(state, "val_accs") * 100.0
        if val_accs.size == 0:
            print(f"[WARN] No val_accs in trainer_state for dataset={ds} variant={best_variant}")
            continue
        best_info.append((ds, best_variant, val_accs))

    if not best_info:
        print("[WARN] No best-variant curves available across datasets.")
        return

    # (1) Curves plot
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.tick_params(axis="both", labelsize=20)
    for ds, var, val_accs in best_info:
        ax.plot(np.arange(1, val_accs.size + 1), val_accs, label=f"{ds} ({var})")
    ax.set_title(f"Best Variant per Dataset (criterion={criterion}) — Val Accuracy", fontsize=20)
    ax.set_xlabel("Epoch", fontsize=20)
    ax.set_ylabel("Accuracy (%)", fontsize=20)
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=14, ncol=2, frameon=True)
    fig.tight_layout()
    out_path = out_dir / "best_variants_val_accuracy_curves.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ Saved: {out_path}")

    # (2) Bar plot of best scores
    ds_names = [ds for ds, _, _ in best_info]
    best_scores = [float(np.max(accs)) for _, _, accs in best_info]
    best_vars = [var for _, var, _ in best_info]

    fig, ax = plt.subplots(figsize=(max(10, 1.3 * len(ds_names)), 5))
    ax.tick_params(axis="both", labelsize=20)
    bars = ax.bar(ds_names, best_scores)
    ax.set_title(f"Best Validation Accuracy per Dataset (criterion={criterion})", fontsize=20)
    ax.set_xlabel("Dataset", fontsize=20)
    ax.set_ylabel("Best Val Accuracy (%)", fontsize=20)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.3)
    ax.tick_params(axis="x", rotation=0)

    for bar, score, var in zip(bars, best_scores, best_vars):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{score:.1f}%\n{var}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    fig.tight_layout()
    out_path = out_dir / "best_val_accuracy_per_dataset.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ Saved: {out_path}")


# ----------------------------
# Calibration (optional): Reliability + ECE
# ----------------------------

def _compute_ece_from_logits(logits, y, n_bins: int = 15):
    import torch

    probs = torch.softmax(logits, dim=1)
    conf, pred = probs.max(dim=1)
    correct = (pred == y).float()

    edges = torch.linspace(0.0, 1.0, steps=n_bins + 1, device=logits.device)
    bin_acc = torch.zeros(n_bins, device=logits.device)
    bin_conf = torch.zeros(n_bins, device=logits.device)
    bin_count = torch.zeros(n_bins, device=logits.device)

    for b in range(n_bins):
        lo = edges[b]
        hi = edges[b + 1]
        if b == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)

        count = mask.sum()
        if count.item() > 0:
            bin_count[b] = count.float()
            bin_acc[b] = correct[mask].mean()
            bin_conf[b] = conf[mask].mean()

    n = float(len(y))
    ece = float(((bin_count / max(n, 1.0)) * (bin_acc - bin_conf).abs()).sum().item())

    return (
        ece,
        bin_acc.detach().cpu().numpy(),
        bin_conf.detach().cpu().numpy(),
        bin_count.detach().cpu().numpy(),
    )


def plot_reliability_diagram(logits, y, output_dir: Path, title: str, n_bins: int = 15):
    import torch

    output_dir.mkdir(parents=True, exist_ok=True)
    ece, bin_acc, bin_conf, bin_count = _compute_ece_from_logits(logits, y, n_bins=n_bins)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    # Reliability diagram
    fig, ax = plt.subplots(figsize=(6.5, 6.0))
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=2)

    nonzero = bin_count > 0
    ax.plot(
        centers[nonzero],
        bin_conf[nonzero],
        marker="o",
        linewidth=2,
        label=f"Mean confidence (ECE={ece:.4f})",
    )
    ax.bar(
        centers[nonzero],
        bin_acc[nonzero],
        width=(1.0 / n_bins),
        align="center",
        edgecolor="black",
        linewidth=1.0,
        alpha=0.8,
        label="Empirical accuracy",
    )
    ax.tick_params(axis="both", labelsize=18)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Confidence", fontsize=20)
    ax.set_ylabel("Accuracy", fontsize=20)
    # ax.set_title(f"{title}\nECE={ece:.4f}")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=18)

    fig.tight_layout()
    fig.savefig(output_dir / "reliability_diagram.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Confidence histogram
    probs = torch.softmax(logits, dim=1)
    conf = probs.max(dim=1).values.detach().cpu().numpy()

    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    ax.hist(conf, bins=n_bins, edgecolor="black", alpha=0.85)
    ax.tick_params(axis="both", labelsize=18)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Confidence", fontsize=20)
    ax.set_ylabel("Count", fontsize=20)
    # ax.set_title("Confidence Distribution", fontsize=20)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_dir / "confidence_hist.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"  ✓ Saved: {output_dir / 'reliability_diagram.png'} (ECE={ece:.4f})")
    print(f"  ✓ Saved: {output_dir / 'confidence_hist.png'}")

    return ece


def _resolve_cfg_for_variant(variant: str):
    # Imported lazily so the compare script still works without torch deps unless needed.
    from .config import TrainConfig
    from .extended_config import ExtendedTrainConfig
    from .attention_config import AttentionModelConfig

    if variant == "base":
        return TrainConfig()
    if variant == "extended":
        return ExtendedTrainConfig()
    return AttentionModelConfig()


def collect_logits_and_labels(model, loader, device: str):
    import torch

    model.eval()
    all_logits = []
    all_y = []
    with torch.no_grad():
        for batch in loader:
            x, y, *_ = batch
            x = x.to(device)
            out = model(x)
            logits = out[0] if isinstance(out, (tuple, list)) else out
            all_logits.append(logits.detach().cpu())
            all_y.append(y.detach().cpu())
    return torch.cat(all_logits, dim=0), torch.cat(all_y, dim=0)
from dataclasses import replace

def _build_model_for_variant(variant: str, cfg, va_dims_override: int | None = None, num_emotions_override: int | None = None):
    from .models.dinov2_multitask import DinoV2EmotionVA
    from .models.dinov2_multitask_extended import create_model
    
    va_dims = int(va_dims_override) if va_dims_override is not None else int(getattr(cfg, "va_dims", 2))
    num_emotions = int(num_emotions_override) if num_emotions_override is not None else int(getattr(cfg, "num_emotions", 6))

    if variant == "base":
        # DinoV2EmotionVA signature matches your earlier analyze_training.py
        return DinoV2EmotionVA(
            backbone_name=cfg.backbone_name,
            use_cls_plus_patchmean=True,
            dropout=cfg.dropout,
            num_emotions=num_emotions,
            va_dims=va_dims,
        )

    # extended / attention use create_model
    return create_model(
        model_type=cfg.model_type,
        backbone_name=cfg.backbone_name,
        dropout=cfg.dropout,
        use_cls_plus_patchmean=True,
        num_queries=cfg.num_queries,
        num_heads=cfg.num_attention_heads,
        num_emotions=num_emotions,
        va_dims=va_dims,
    )
def _infer_va_dims_from_state_dict(state_dict: dict, fallback: int = 2) -> int:
    # Look for a VA head weight matrix; first dim is output size (= va_dims)
    for k, v in state_dict.items():
        if "va_head" in k and k.endswith("weight") and hasattr(v, "ndim") and v.ndim == 2:
            return int(v.shape[0])
    return int(fallback)


def _infer_num_emotions_from_state_dict(state_dict: dict, fallback: int = 6) -> int:
    # Look for emotion_head weight matrix; first dim is output size (= num_emotions)
    for k, v in state_dict.items():
        if "emotion_head" in k and k.endswith("weight") and hasattr(v, "ndim") and v.ndim == 2:
            return int(v.shape[0])
    return int(fallback)
def run_calibration_for_best_variants(
    datasets: List[str],
    variants: List[str],
    checkpoints_root: Path,
    outputs_root: Path,
    criterion: str,
    which_ckpt: str,
    n_bins: int,
):
    """
    For each dataset: pick best variant by criterion, load checkpoint, run eval loader,
    save reliability diagram + confidence hist. Also writes an ECE bar chart across datasets.
    """
    import torch
    from torch.utils.data import DataLoader
    from .dataset_registry import get_dataset_info
    from .run_train_shared import make_transforms
    import emotion_pipeline.config as cfg_mod  # patch DATASET_NAME dynamically

    out_dir = outputs_root / "analysis_training" / "calibration_compare_datasets"
    out_dir.mkdir(parents=True, exist_ok=True)

    ece_rows = []  # (dataset, variant, ece, best_val_acc)

    for ds in datasets:
        picked = pick_best_variant_per_dataset(ds, variants, checkpoints_root, criterion)
        if picked is None:
            print(f"[WARN] Calibration: could not pick best variant for dataset={ds}")
            continue
        best_variant, state = picked

        ckpt_variant_dir = checkpoints_root / ds / best_variant
        ckpt_path = _resolve_checkpoint_path(ckpt_variant_dir, which=which_ckpt)
        if ckpt_path is None:
            print(f"[WARN] Calibration: missing checkpoint for dataset={ds} variant={best_variant}")
            continue

        # Patch config's selected dataset so get_paths() resolves correctly.
        cfg_mod.DATASET_NAME = ds
        try:
            paths = cfg_mod.get_paths()
        except Exception as e:
            print(f"[WARN] Calibration: get_paths() failed for dataset={ds}: {e}")
            continue

        ds_info = get_dataset_info(ds)
        cfg = _resolve_cfg_for_variant(best_variant)

        # Build loader (same as your analyze_training.py: test_csv treated as validation)
        test_ds = ds_info.dataset_cls(
            str(paths.test_csv),
            str(paths.img_root),
            transform=make_transforms(cfg.image_size, train=False),
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=int(getattr(cfg, "batch_size", 32)),
            shuffle=False,
            num_workers=int(getattr(cfg, "num_workers", 4)),
            pin_memory=True,
        )

        # Load model
        state_dict = torch.load(ckpt_path, map_location=cfg.device)
        inferred_va_dims = _infer_va_dims_from_state_dict(state_dict, fallback=getattr(cfg, "va_dims", 2))
        inferred_num_emotions = _infer_num_emotions_from_state_dict(state_dict, fallback=getattr(cfg, "num_emotions", 6))

        model = _build_model_for_variant(best_variant, cfg, va_dims_override=inferred_va_dims, num_emotions_override=inferred_num_emotions)

        try:
            model.load_state_dict(state_dict, strict=True)
        except RuntimeError as e:
            print(f"[WARN] Calibration: strict=True load failed, trying strict=False for dataset={ds} variant={best_variant}")
            print(f"  Error: {e}")
            model.load_state_dict(state_dict, strict=False)
        model = model.to(cfg.device)
        model.eval()

        logits, y = collect_logits_and_labels(model, test_loader, cfg.device)

        ds_out = out_dir / ds / best_variant
        best_val_acc = float(np.max(_get_curve(state, "val_accs")) * 100.0) if _get_curve(state, "val_accs").size else float("nan")

        ece = plot_reliability_diagram(
            logits=logits,
            y=y,
            output_dir=ds_out,
            title=f"{ds} ({best_variant})",
            n_bins=n_bins,
        )

        ece_rows.append((ds, best_variant, ece, best_val_acc))

    if not ece_rows:
        print("[WARN] No calibration results produced.")
        return

    # Plot ECE bar chart across datasets
    ds_names = [r[0] for r in ece_rows]
    eces = [r[2] for r in ece_rows]
    vars_ = [r[1] for r in ece_rows]
    accs = [r[3] for r in ece_rows]

    fig, ax = plt.subplots(figsize=(max(10, 1.3 * len(ds_names)), 5))
    ax.tick_params(axis="both", labelsize=20)
    bars = ax.bar(ds_names, eces)
    ax.set_title(f"ECE for Best Variant per Dataset (criterion={criterion})", fontsize=20)
    ax.set_xlabel("Dataset", fontsize=20)
    ax.set_ylabel("ECE (lower is better)", fontsize=20)
    ax.grid(axis="y", alpha=0.3)

    for bar, ece, var, acc in zip(bars, eces, vars_, accs):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"ECE={ece:.3f}\n{var}\nacc={acc:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    fig.tight_layout()
    out_path = out_dir / "ece_best_variant_per_dataset.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ Saved: {out_path}")


# ----------------------------
# Main
# ----------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--datasets",
        default="all",
        help="Comma-separated dataset names (e.g., 'emoset,fi') or 'all' to auto-discover under checkpoints/",
    )
    ap.add_argument(
        "--variants",
        default="base,extended,attention",
        help="Comma-separated variants to compare (default: base,extended,attention)",
    )
    ap.add_argument(
        "--checkpoints_root",
        default="checkpoints",
        help="Root directory containing checkpoints/<dataset>/<variant>/",
    )
    ap.add_argument(
        "--outputs_root",
        default="outputs",
        help="Root directory containing outputs/<dataset>/...",
    )
    ap.add_argument(
        "--criterion",
        default="max_val_acc",
        choices=["max_val_acc", "last_val_acc", "min_val_loss", "last_val_loss"],
        help="How to pick the best variant per dataset",
    )
    ap.add_argument(
        "--no_train",
        action="store_true",
        help="If set, only plot validation curves (less clutter).",
    )

    # --- calibration options ---
    ap.add_argument(
        "--calibration",
        action="store_true",
        help="If set, compute reliability diagram + ECE for best variant per dataset.",
    )
    ap.add_argument(
        "--calibration_bins",
        type=int,
        default=15,
        help="Number of bins for reliability/ECE (default: 15).",
    )
    ap.add_argument(
        "--ckpt_which",
        choices=["best", "final"],
        default="best",
        help="Which checkpoint to use for calibration plots (default: best).",
    )

    args = ap.parse_args()

    checkpoints_root = Path(args.checkpoints_root)
    outputs_root = Path(args.outputs_root)

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    if not variants:
        raise ValueError("No variants provided.")

    if args.datasets.strip().lower() == "all":
        datasets = _discover_datasets(checkpoints_root)
        if not datasets:
            raise FileNotFoundError(f"No datasets found under: {checkpoints_root}")
    else:
        datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
        if not datasets:
            raise ValueError("No datasets provided.")

    # (A) For each dataset, overlay all variants
    for ds in datasets:
        plot_variants_for_dataset(
            dataset=ds,
            variants=variants,
            checkpoints_root=checkpoints_root,
            outputs_root=outputs_root,
            show_train=not args.no_train,
        )

    # (B) Across datasets: overlay best variant curves + bar chart
    plot_best_variants_across_datasets(
        datasets=datasets,
        variants=variants,
        checkpoints_root=checkpoints_root,
        outputs_root=outputs_root,
        criterion=args.criterion,
    )

    # (C) Optional calibration for best variant per dataset
    if args.calibration:
        run_calibration_for_best_variants(
            datasets=datasets,
            variants=variants,
            checkpoints_root=checkpoints_root,
            outputs_root=outputs_root,
            criterion=args.criterion,
            which_ckpt=args.ckpt_which,
            n_bins=args.calibration_bins,
        )


if __name__ == "__main__":
    main()