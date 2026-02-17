import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
import matplotlib.pyplot as plt

from ..attention_config import AttentionModelConfig
from ..config import DATASET_NAME, get_checkpoint_dir, get_paths
from ..dataset_registry import get_dataset_info
from ..superpixel_extractor import SuperpixelPaletteExtractor
from ..palette_transfer.prototype_palette import (
    build_eval_transform,
    build_tensor_transform,
    load_model,
    load_prototypes,
    transfer_image,
)


def _load_palette_map(proto_paths: dict[str, Path]) -> dict[str, dict[str, object]]:
    palette_map = {}
    for name, path in proto_paths.items():
        palettes = load_prototypes(path)
        palette_map[name] = palettes
    return palette_map


def _sample_indices(total: int, n: int, seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    n = min(n, total)
    return rng.choice(total, size=n, replace=False).tolist()


def _evaluate_on_image(
    model,
    device: str,
    tensor_tf,
    rgb01: np.ndarray,
    target_idx: int,
) -> tuple[float, int, np.ndarray]:
    tensor = tensor_tf(Image.fromarray((rgb01 * 255).astype(np.uint8))).unsqueeze(0)
    with torch.no_grad():
        logits, va = model(tensor.to(device))
    target_logit = float(logits[0, target_idx].item())
    pred = int(logits.argmax(dim=1).item())
    va_np = va.detach().cpu().numpy()[0]
    return target_logit, pred, va_np


def evaluate_transfer_effectiveness(
    cfg: AttentionModelConfig,
    checkpoint_path: Path,
    proto_paths: dict[str, Path],
    n_images: int,
    seed: int,
    output_path: Path,
):
    info = get_dataset_info(DATASET_NAME)
    paths = get_paths()

    dataset = info.dataset_cls(
        csv_path=str(paths.test_csv),
        img_root=str(paths.img_root),
        transform=None,
        use_scaled_va=True,
    )

    model = load_model(cfg, checkpoint_path)
    palette_map = _load_palette_map(proto_paths)
    eval_tf = build_eval_transform(cfg.image_size)
    tensor_tf = build_tensor_transform()

    sample_indices = _sample_indices(len(dataset), n_images, seed)
    extractor = SuperpixelPaletteExtractor(n_segments=80, n_clusters=12, compactness=8.0)

    results_include = []
    results_exclude = []
    class_names = info.class_names

    for target_idx, target_name in enumerate(class_names):
        for method_name, palettes in palette_map.items():
            if target_name not in palettes:
                continue

            deltas_include = []
            top1_hits_include = 0
            va_deltas_include = []

            deltas_exclude = []
            top1_hits_exclude = 0
            va_deltas_exclude = []

            for idx in sample_indices:
                img, y, _ = dataset[idx]
                y = int(y.item())
                img_proc = eval_tf(img)
                rgb01 = np.asarray(img_proc).astype(np.float32) / 255.0

                rgb_tensor = torch.from_numpy(rgb01.transpose(2, 0, 1)).float()
                _, _, _, _, segments, _ = extractor.extract_palette(rgb_tensor)

                base_logit, _, base_va = _evaluate_on_image(
                    model,
                    cfg.device,
                    tensor_tf,
                    rgb01,
                    target_idx,
                )

                rgb_out = transfer_image(
                    rgb01,
                    segments,
                    palette=palettes[target_name],
                    ab_strength=0.6,
                    chroma_scale=1.0,
                )

                out_logit, out_pred, out_va = _evaluate_on_image(
                    model,
                    cfg.device,
                    tensor_tf,
                    rgb_out,
                    target_idx,
                )

                delta = out_logit - base_logit

                deltas_include.append(delta)
                if out_pred == target_idx:
                    top1_hits_include += 1
                va_deltas_include.append(out_va - base_va)

                if y != target_idx:
                    deltas_exclude.append(delta)
                    if out_pred == target_idx:
                        top1_hits_exclude += 1
                    va_deltas_exclude.append(out_va - base_va)

            results_include.append(
                _build_row(method_name, target_name, deltas_include, top1_hits_include, va_deltas_include)
            )
            results_exclude.append(
                _build_row(method_name, target_name, deltas_exclude, top1_hits_exclude, va_deltas_exclude)
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    include_path = output_path
    exclude_path = output_path.with_name(f"{output_path.stem}_exclude_target{output_path.suffix}")

    _write_results(include_path, results_include)
    _write_results(exclude_path, results_exclude)

    _save_result_plots(results_include, output_path.parent, "include_target")
    _save_result_plots(results_exclude, output_path.parent, "exclude_target")


def _build_row(method_name: str, target_name: str, deltas: list[float], top1_hits: int, va_deltas: list[np.ndarray]) -> dict:
    delta_mean = float(np.mean(deltas)) if deltas else 0.0
    top1_rate = float(top1_hits) / float(len(deltas)) if deltas else 0.0
    va_delta_mean = np.mean(np.vstack(va_deltas), axis=0) if va_deltas else None

    row = {
        "method": method_name,
        "target_emotion": target_name,
        "n_images": len(deltas),
        "delta_logit_mean": delta_mean,
        "top1_rate": top1_rate,
    }
    if va_delta_mean is not None:
        for i, val in enumerate(va_delta_mean.tolist()):
            row[f"va_delta_mean_{i}"] = float(val)
    return row


def _write_results(output_path: Path, results: list[dict]):
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    csv_path = output_path.with_suffix(".csv")
    headers = [
        "method",
        "target_emotion",
        "n_images",
        "delta_logit_mean",
        "top1_rate",
    ]
    max_va_dim = 0
    for row in results:
        for key in row:
            if key.startswith("va_delta_mean_"):
                max_va_dim = max(max_va_dim, int(key.split("_")[-1]) + 1)
    for i in range(max_va_dim):
        headers.append(f"va_delta_mean_{i}")

    with open(csv_path, "w") as f:
        f.write(",".join(headers) + "\n")
        for row in results:
            values = [str(row.get(h, "")) for h in headers]
            f.write(",".join(values) + "\n")

    print(f"Saved: {output_path}")
    print(f"Saved: {csv_path}")


def _save_result_plots(results: list[dict], output_dir: Path, tag: str):
    if not results:
        return

    methods = sorted({row["method"] for row in results})
    emotions = sorted({row["target_emotion"] for row in results})

    delta_logit = np.zeros((len(methods), len(emotions)), dtype=np.float32)
    top1_rate = np.zeros((len(methods), len(emotions)), dtype=np.float32)
    for row in results:
        m_idx = methods.index(row["method"])
        e_idx = emotions.index(row["target_emotion"])
        delta_logit[m_idx, e_idx] = float(row.get("delta_logit_mean", 0.0))
        top1_rate[m_idx, e_idx] = float(row.get("top1_rate", 0.0))

    # Grouped bar: average delta logit per method
    avg_delta = delta_logit.mean(axis=1)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(methods, avg_delta, color="#4C78A8")
    ax.set_title("Average Δlogit(target) by Method")
    ax.set_ylabel("Δlogit")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    out_path = output_dir / f"transfer_effectiveness_delta_logit_{tag}.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Heatmap: delta logit per method/emotion
    fig, ax = plt.subplots(figsize=(10, 4))
    im = ax.imshow(delta_logit, aspect="auto", cmap="coolwarm")
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods)
    ax.set_xticks(range(len(emotions)))
    ax.set_xticklabels(emotions, rotation=45)
    ax.set_title("Δlogit(target) Heatmap")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    heat_path = output_dir / f"transfer_effectiveness_delta_logit_heatmap_{tag}.png"
    fig.savefig(heat_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Heatmap: top-1 rate per method/emotion
    fig, ax = plt.subplots(figsize=(10, 4))
    im = ax.imshow(top1_rate, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods)
    ax.set_xticks(range(len(emotions)))
    ax.set_xticklabels(emotions, rotation=45)
    ax.set_title("Top-1 Rate Heatmap")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    heat_path = output_dir / f"transfer_effectiveness_top1_heatmap_{tag}.png"
    fig.savefig(heat_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--proto_raw", required=True)
    ap.add_argument("--proto_sp_kmeans", required=True)
    ap.add_argument("--proto_sp_gmm", required=True)
    ap.add_argument("--n_images", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", default=None)
    return ap


def main():
    args = build_parser().parse_args()
    cfg = AttentionModelConfig()

    checkpoint_path = Path(args.checkpoint) if args.checkpoint else get_checkpoint_dir("attention") / "best_model.pt"

    proto_paths = {
        "raw_kmeans": Path(args.proto_raw),
        "superpixel_kmeans": Path(args.proto_sp_kmeans),
        "superpixel_gmm": Path(args.proto_sp_gmm),
    }

    output_path = Path(args.output) if args.output else Path("outputs") / DATASET_NAME / "transfer_eval" / "transfer_effectiveness.json"

    evaluate_transfer_effectiveness(
        cfg=cfg,
        checkpoint_path=checkpoint_path,
        proto_paths=proto_paths,
        n_images=args.n_images,
        seed=args.seed,
        output_path=output_path,
    )


if __name__ == "__main__":
    main()
