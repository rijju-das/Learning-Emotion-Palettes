import argparse
import csv
import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.color import lab2rgb, rgb2lab
from tqdm import tqdm

from ..attention_config import AttentionModelConfig
from ..config import DATASET_NAME, get_paths_for
from ..dataset_registry import get_dataset_info
from ..palette_transfer.importance_transfer import (
    build_eval_transform,
    load_model,
    load_prototypes,
    transfer_image,
)
from ..palette_transfer.prototype_palette import build_tensor_transform
from ..superpixel_extractor import SuperpixelPaletteExtractor


@dataclass
class MethodSpec:
    name: str
    proto_key: str | None
    operator: str  # identity | nearest | soft
    use_palette_weights: bool = True
    ab_strength: float = 0.6
    chroma_scale: float = 1.0
    tau: float = 12.0
    soft_topk: int = 3


def _parse_float_list(value: str) -> list[float]:
    return [float(x.strip()) for x in value.split(",") if x.strip()]


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    exp = np.exp(x)
    denom = exp.sum() + 1e-12
    return exp / denom


def _lab_to_rgb_safe(lab: np.ndarray) -> np.ndarray:
    lab_safe = np.asarray(lab, dtype=np.float32).copy()
    lab_safe[..., 0] = np.clip(lab_safe[..., 0], 0.0, 100.0)
    lab_safe[..., 1] = np.clip(lab_safe[..., 1], -128.0, 127.0)
    lab_safe[..., 2] = np.clip(lab_safe[..., 2], -128.0, 127.0)

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"Conversion from CIE-LAB, via XYZ to sRGB color space resulted in .*",
            category=UserWarning,
        )
        rgb = lab2rgb(lab_safe)

    return np.clip(rgb, 0, 1)


def transfer_image_soft(
    rgb01: np.ndarray,
    segments: np.ndarray,
    palette,
    use_palette_weights: bool,
    ab_strength: float,
    chroma_scale: float,
    tau: float,
    soft_topk: int,
) -> np.ndarray:
    lab = rgb2lab(rgb01)
    out = lab.copy()

    centers = np.asarray(palette.centers_lab)
    centers_ab = centers[:, 1:3]

    if use_palette_weights:
        palette_w = np.asarray(palette.weights).astype(np.float64)
        palette_w = np.maximum(palette_w, 0.0)
        palette_w = palette_w / (palette_w.sum() + 1e-12)
    else:
        palette_w = np.ones((centers_ab.shape[0],), dtype=np.float64)
        palette_w = palette_w / palette_w.sum()

    unique_segments = np.unique(segments)
    for seg_id in unique_segments:
        mask = segments == seg_id
        region_lab = lab[mask]
        if region_lab.size == 0:
            continue

        region_ab = region_lab[:, 1:3].mean(axis=0)
        dists = np.linalg.norm(centers_ab - region_ab, axis=1)

        if 0 < soft_topk < len(dists):
            order = np.argsort(dists)[:soft_topk]
        else:
            order = np.arange(len(dists))

        d_sel = dists[order]
        c_sel = centers_ab[order]
        w_sel = palette_w[order]

        logits = -d_sel / max(tau, 1e-6)
        assign = _softmax(logits)
        assign = assign * w_sel
        assign = assign / (assign.sum() + 1e-12)

        target_ab = np.sum(c_sel * assign[:, None], axis=0)

        new_ab = (1.0 - ab_strength) * region_lab[:, 1:3] + ab_strength * target_ab

        if chroma_scale != 1.0:
            src_chroma = np.sqrt(region_lab[:, 1] ** 2 + region_lab[:, 2] ** 2) + 1e-6
            tgt_chroma = np.sqrt(target_ab[0] ** 2 + target_ab[1] ** 2) + 1e-6
            scale = (tgt_chroma / src_chroma) * chroma_scale
            new_ab = new_ab * scale[:, None]

        out_region = out[mask]
        out_region[:, 1:3] = new_ab
        out[mask] = out_region

    return _lab_to_rgb_safe(out)


def _eval_logits(model, device: str, tensor_tf, rgb01: np.ndarray) -> np.ndarray:
    tensor = tensor_tf(Image.fromarray((rgb01 * 255).astype(np.uint8))).unsqueeze(0)
    with torch.no_grad():
        logits, _ = model(tensor.to(device))
    return logits[0].detach().cpu().numpy()


def _make_output(method: MethodSpec, rgb01: np.ndarray, segments: np.ndarray, palette) -> np.ndarray:
    if method.operator == "identity":
        return rgb01
    if method.operator == "nearest":
        return transfer_image(
            rgb01,
            segments,
            palette=palette,
            ab_strength=method.ab_strength,
            chroma_scale=method.chroma_scale,
        )
    if method.operator == "soft":
        return transfer_image_soft(
            rgb01,
            segments,
            palette=palette,
            use_palette_weights=method.use_palette_weights,
            ab_strength=method.ab_strength,
            chroma_scale=method.chroma_scale,
            tau=method.tau,
            soft_topk=method.soft_topk,
        )
    raise ValueError(f"Unknown operator: {method.operator}")


def _sample_indices(n_total: int, n_samples: int, seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    n = min(n_total, n_samples)
    return rng.choice(n_total, size=n, replace=False).tolist()


def _aggregate_records(records: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    by_method_target = {}
    by_method = {}

    for row in records:
        mt_key = (row["method"], row["target_emotion"])
        by_method_target.setdefault(mt_key, []).append(row)
        by_method.setdefault(row["method"], []).append(row)

    per_target = []
    for (method, target), rows in sorted(by_method_target.items()):
        delta = np.array([r["delta_logit"] for r in rows], dtype=np.float64)
        top1 = np.array([1.0 if r["out_pred"] == r["target_idx"] else 0.0 for r in rows], dtype=np.float64)
        cross = [r for r in rows if r["source_idx"] != r["target_idx"]]
        cross_top1 = (
            float(np.mean([1.0 if r["out_pred"] == r["target_idx"] else 0.0 for r in cross]))
            if cross else 0.0
        )

        per_target.append(
            {
                "method": method,
                "target_emotion": target,
                "n": len(rows),
                "delta_logit_mean": float(delta.mean()) if len(delta) else 0.0,
                "delta_logit_std": float(delta.std()) if len(delta) else 0.0,
                "top1_rate": float(top1.mean()) if len(top1) else 0.0,
                "cross_target_top1_rate": cross_top1,
            }
        )

    overall = []
    for method, rows in sorted(by_method.items()):
        delta = np.array([r["delta_logit"] for r in rows], dtype=np.float64)
        top1 = np.array([1.0 if r["out_pred"] == r["target_idx"] else 0.0 for r in rows], dtype=np.float64)
        overall.append(
            {
                "method": method,
                "n": len(rows),
                "delta_logit_mean": float(delta.mean()) if len(delta) else 0.0,
                "delta_logit_std": float(delta.std()) if len(delta) else 0.0,
                "top1_rate": float(top1.mean()) if len(top1) else 0.0,
            }
        )

    # Cross-target only (source != target)
    cross_target_only = []
    for method, rows in sorted(by_method.items()):
        cross_rows = [r for r in rows if r["source_idx"] != r["target_idx"]]
        if cross_rows:
            delta = np.array([r["delta_logit"] for r in cross_rows], dtype=np.float64)
            top1 = np.array([1.0 if r["out_pred"] == r["target_idx"] else 0.0 for r in cross_rows], dtype=np.float64)
            cross_target_only.append(
                {
                    "method": method,
                    "n": len(cross_rows),
                    "delta_logit_mean": float(delta.mean()) if len(delta) else 0.0,
                    "delta_logit_std": float(delta.std()) if len(delta) else 0.0,
                    "top1_rate": float(top1.mean()) if len(top1) else 0.0,
                }
            )

    return per_target, overall, cross_target_only


def _write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def _write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        with open(path, "w") as f:
            f.write("")
        return

    headers = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def run_quantitative_experiment(
    *,
    cfg,
    model,
    dataset,
    class_names: list[str],
    prototypes: dict[str, dict[str, object]],
    methods: list[MethodSpec],
    n_images: int,
    seed: int,
    output_prefix: Path,
    n_segments: int,
    n_clusters: int,
    compactness: float,
):
    eval_tf = build_eval_transform(cfg.image_size)
    tensor_tf = build_tensor_transform()
    extractor = SuperpixelPaletteExtractor(
        n_segments=n_segments,
        n_clusters=n_clusters,
        compactness=compactness,
    )

    sample_indices = _sample_indices(len(dataset), n_images, seed)
    records = []

    for idx in tqdm(sample_indices, desc=f"Evaluating {output_prefix.stem}"):
        img, y, _ = dataset[idx]
        y = int(y.item())

        img_proc = eval_tf(img)
        rgb01 = np.asarray(img_proc).astype(np.float32) / 255.0
        rgb_tensor = torch.from_numpy(rgb01.transpose(2, 0, 1)).float()
        _, _, _, _, segments, _ = extractor.extract_palette(rgb_tensor)
        if isinstance(segments, torch.Tensor):
            segments = segments.detach().cpu().numpy()

        base_logits = _eval_logits(model, cfg.device, tensor_tf, rgb01)

        for target_idx, target_name in enumerate(class_names):
            base_target_logit = float(base_logits[target_idx])

            for method in methods:
                if method.operator == "identity":
                    out_logits = base_logits
                    out_pred = int(np.argmax(out_logits))
                    delta = 0.0
                else:
                    if method.proto_key is None or method.proto_key not in prototypes:
                        continue
                    palette_map = prototypes[method.proto_key]
                    if target_name not in palette_map:
                        continue

                    rgb_out = _make_output(
                        method,
                        rgb01=rgb01,
                        segments=segments,
                        palette=palette_map[target_name],
                    )
                    out_logits = _eval_logits(model, cfg.device, tensor_tf, rgb_out)
                    out_pred = int(np.argmax(out_logits))
                    delta = float(out_logits[target_idx] - base_target_logit)

                records.append(
                    {
                        "idx": int(idx),
                        "method": method.name,
                        "source_idx": y,
                        "source_emotion": class_names[y],
                        "target_idx": target_idx,
                        "target_emotion": target_name,
                        "base_pred": int(np.argmax(base_logits)),
                        "out_pred": out_pred,
                        "delta_logit": delta,
                    }
                )

    per_target, overall, cross_target_only = _aggregate_records(records)

    _write_json(output_prefix.with_suffix(".records.json"), records)
    _write_json(output_prefix.with_suffix(".summary_by_target.json"), per_target)
    _write_json(output_prefix.with_suffix(".summary_overall.json"), overall)
    _write_json(output_prefix.with_suffix(".summary_cross_target_only.json"), cross_target_only)

    _write_csv(output_prefix.with_suffix(".summary_by_target.csv"), per_target)
    _write_csv(output_prefix.with_suffix(".summary_overall.csv"), overall)
    _write_csv(output_prefix.with_suffix(".summary_cross_target_only.csv"), cross_target_only)

    return records



def _build_parameter_methods(
    ab_strengths: list[float],
    chroma_scales: list[float],
    tau: float,
    soft_topk: int,
) -> list[MethodSpec]:
    methods = []
    for ab in ab_strengths:
        for cs in chroma_scales:
            methods.append(MethodSpec(f"importance_global_soft_weighted_ab{ab:.2f}_cs{cs:.2f}", "importance_global", "soft", True, ab, cs, tau, soft_topk))
            methods.append(MethodSpec(f"importance_regional_soft_weighted_ab{ab:.2f}_cs{cs:.2f}", "importance_regional", "soft", True, ab, cs, tau, soft_topk))
    return methods


def _build_importance_vs_baseline_methods(ab_strength: float, chroma_scale: float, tau: float, soft_topk: int) -> list[MethodSpec]:
    """
    Compare importance-based prototypes vs baseline prototypes.
    Shows superiority over multiple baseline approaches.
    """
    return [
        MethodSpec("identity_no_transfer", None, "identity", True, 0.0, 1.0, tau, soft_topk),
        # Importance-based (for reference and qualitative visualization)
        MethodSpec("importance_regional_nearest", "importance_regional", "nearest", True, ab_strength, chroma_scale, tau, soft_topk),
        # Baseline k-means (uniform weights)
        MethodSpec("baseline_kmeans_nearest", "baseline_kmeans", "nearest", True, ab_strength, chroma_scale, tau, soft_topk),
        # Baseline frequency (uniform weights)
        MethodSpec("baseline_frequency_nearest", "baseline_frequency", "nearest", True, ab_strength, chroma_scale, tau, soft_topk),
    ]


def _save_qual_panel(
    out_path: Path,
    rgb01: np.ndarray,
    rgb_global: np.ndarray,
    rgb_regional: np.ndarray,
    meta_title: str,
):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow((rgb01 * 255).astype(np.uint8))
    axes[0].set_title("Original")
    axes[0].axis("off")

    axes[1].imshow((rgb_global * 255).astype(np.uint8))
    axes[1].set_title("Global weighted")
    axes[1].axis("off")

    axes[2].imshow((rgb_regional * 255).astype(np.uint8))
    axes[2].set_title("Regional weighted")
    axes[2].axis("off")

    fig.suptitle(meta_title, fontsize=10)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def run_qualitative_export(
    *,
    cfg,
    dataset,
    class_names: list[str],
    prototypes: dict[str, dict[str, object]],
    records: list[dict],
    output_dir: Path,
    n_segments: int,
    n_clusters: int,
    compactness: float,
    ab_strength: float,
    chroma_scale: float,
    tau: float,
    soft_topk: int,
):
    eval_tf = build_eval_transform(cfg.image_size)
    extractor = SuperpixelPaletteExtractor(
        n_segments=n_segments,
        n_clusters=n_clusters,
        compactness=compactness,
    )

    # Build lookup for regional/global nearest records
    rg = [r for r in records if r["method"] in {"importance_regional_nearest", "importance_global_nearest"}]
    per_key = {}
    for r in rg:
        key = (r["idx"], r["target_idx"])
        per_key.setdefault(key, {})[r["method"]] = r

    chosen = []
    for target_idx, target_name in enumerate(class_names):
        keys = [k for k in per_key.keys() if k[1] == target_idx]
        if not keys:
            continue

        success_candidates = []
        failure_candidates = []
        for key in keys:
            pair = per_key[key]
            if "importance_regional_nearest" not in pair or "importance_global_nearest" not in pair:
                continue
            reg = pair["importance_regional_nearest"]
            if reg["source_idx"] != target_idx and reg["out_pred"] == target_idx:
                success_candidates.append(reg)
            if reg["source_idx"] != target_idx and reg["out_pred"] != target_idx:
                failure_candidates.append(reg)

        if success_candidates:
            best_success = sorted(success_candidates, key=lambda x: x["delta_logit"], reverse=True)[0]
            chosen.append(("success", target_name, best_success))
        if failure_candidates:
            worst_failure = sorted(failure_candidates, key=lambda x: x["delta_logit"])[0]
            chosen.append(("failure", target_name, worst_failure))

    manifest_rows = []
    for case_type, target_name, row in chosen:
        idx = int(row["idx"])
        target_idx = int(row["target_idx"])

        img, y, _ = dataset[idx]
        y = int(y.item())
        img_proc = eval_tf(img)
        rgb01 = np.asarray(img_proc).astype(np.float32) / 255.0

        rgb_tensor = torch.from_numpy(rgb01.transpose(2, 0, 1)).float()
        _, _, _, _, segments, _ = extractor.extract_palette(rgb_tensor)
        if isinstance(segments, torch.Tensor):
            segments = segments.detach().cpu().numpy()

        g_palette = prototypes["importance_global"][target_name]
        r_palette = prototypes["importance_regional"][target_name]

        g_spec = MethodSpec("importance_global_nearest", "importance_global", "nearest", True, ab_strength, chroma_scale, tau, soft_topk)
        r_spec = MethodSpec("importance_regional_nearest", "importance_regional", "nearest", True, ab_strength, chroma_scale, tau, soft_topk)

        rgb_global = _make_output(g_spec, rgb01, segments, g_palette)
        rgb_regional = _make_output(r_spec, rgb01, segments, r_palette)

        pair = per_key[(idx, target_idx)]
        g_row = pair.get("importance_global_nearest", {})
        r_row = pair.get("importance_regional_nearest", {})

        title = (
            f"{case_type.upper()} | source={class_names[y]} -> target={target_name} | "
            f"global Δ={g_row.get('delta_logit', 0.0):.3f}, pred={class_names[g_row.get('out_pred', 0)] if g_row else 'NA'} | "
            f"regional Δ={r_row.get('delta_logit', 0.0):.3f}, pred={class_names[r_row.get('out_pred', 0)] if r_row else 'NA'}"
        )

        out_name = f"{target_name}_{case_type}_idx{idx}.png".replace(" ", "_")
        out_path = output_dir / out_name
        _save_qual_panel(out_path, rgb01, rgb_global, rgb_regional, title)

        manifest_rows.append(
            {
                "case": case_type,
                "target_emotion": target_name,
                "idx": idx,
                "source_emotion": class_names[y],
                "global_delta_logit": float(g_row.get("delta_logit", 0.0)),
                "regional_delta_logit": float(r_row.get("delta_logit", 0.0)),
                "file": out_name,
            }
        )

    _write_csv(output_dir / "qualitative_manifest.csv", manifest_rows)
    _write_json(output_dir / "qualitative_manifest.json", manifest_rows)


def main():
    """
    Palette ablation experiments:
    - Soft-weighted importance (parameter sweep) vs baseline k-means (nearest neighbor)
    
    Modes:
    - params: Run parameter sweep for soft-weighted importance methods
    - importance_vs_baseline: Compare against baseline k-means  
    - qualitative: Generate visual examples
    - all: Run all experiments
    """
    parser = argparse.ArgumentParser(description="Run palette-transfer ablations and qualitative exports.")
    parser.add_argument("--dataset", default=DATASET_NAME)
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--global_proto", default=None)
    parser.add_argument("--regional_proto", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--mode", choices=["all", "params", "qualitative", "importance_vs_baseline"], default="all")

    parser.add_argument("--n_images", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--ab_strength", type=float, default=0.9)
    parser.add_argument("--chroma_scale", type=float, default=1.0)
    parser.add_argument("--ab_strengths", default="0.4,0.6,0.8")
    parser.add_argument("--chroma_scales", default="0.8,1.0,1.2")

    parser.add_argument("--tau", type=float, default=12.0)
    parser.add_argument("--soft_topk", type=int, default=3)

    parser.add_argument("--n_segments", type=int, default=80)
    parser.add_argument("--n_clusters", type=int, default=12)
    parser.add_argument("--compactness", type=float, default=8.0)

    args = parser.parse_args()

    checkpoint = (
        Path(args.checkpoint)
        if args.checkpoint
        else Path("checkpoints") / args.dataset / "attention" / "best_model.pt"
    )
    
    # Load IMPORTANCE-based prototypes
    importance_global_proto = (
        Path(args.global_proto)
        if args.global_proto
        else Path("outputs") / args.dataset / "palette_prototypes" / "prototypes_global.npz"
    )
    importance_regional_proto = (
        Path(args.regional_proto)
        if args.regional_proto
        else Path("outputs") / args.dataset / "palette_prototypes" / "prototypes_regional.npz"
    )
    
    # Load BASELINE prototypes (k-means and frequency)
    baseline_kmeans_proto = Path("outputs") / args.dataset / "palette_prototypes" / "prototypes_baseline_kmeans.npz"
    baseline_frequency_proto = Path("outputs") / args.dataset / "palette_prototypes" / "prototypes_baseline_frequency.npz"

    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else Path("outputs") / args.dataset / "palette_ablation"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    cfg = AttentionModelConfig()
    model = load_model(cfg, checkpoint)

    info = get_dataset_info(args.dataset)
    paths = get_paths_for(args.dataset)
    csv_path = paths.train_csv if args.split == "train" else paths.test_csv

    dataset = info.dataset_cls(
        csv_path=str(csv_path),
        img_root=str(paths.img_root),
        transform=None,
        use_scaled_va=True,
    )

    class_names = info.class_names

    # Load all prototype types
    prototypes = {
        "importance_global": load_prototypes(importance_global_proto),
        "importance_regional": load_prototypes(importance_regional_proto),
    }
    
    # Load baseline prototypes (show superiority over multiple baselines)
    if baseline_kmeans_proto.exists():
        prototypes["baseline_kmeans"] = load_prototypes(baseline_kmeans_proto)
    else:
        print(f"Warning: {baseline_kmeans_proto} not found. Run build_baseline_prototypes.py first.")
    
    if baseline_frequency_proto.exists():
        prototypes["baseline_frequency"] = load_prototypes(baseline_frequency_proto)
    else:
        print(f"Warning: {baseline_frequency_proto} not found. Run build_baseline_prototypes.py first.")

    generated_records = None

    if args.mode in {"all", "params"}:
        methods = _build_parameter_methods(
            _parse_float_list(args.ab_strengths),
            _parse_float_list(args.chroma_scales),
            args.tau,
            args.soft_topk,
        )
        run_quantitative_experiment(
            cfg=cfg,
            model=model,
            dataset=dataset,
            class_names=class_names,
            prototypes=prototypes,
            methods=methods,
            n_images=args.n_images,
            seed=args.seed,
            output_prefix=output_dir / f"ablation_parameters_seed{args.seed}",
            n_segments=args.n_segments,
            n_clusters=args.n_clusters,
            compactness=args.compactness,
        )

    if args.mode in {"all", "importance_vs_baseline"}:
        methods = _build_importance_vs_baseline_methods(args.ab_strength, args.chroma_scale, args.tau, args.soft_topk)
        run_quantitative_experiment(
            cfg=cfg,
            model=model,
            dataset=dataset,
            class_names=class_names,
            prototypes=prototypes,
            methods=methods,
            n_images=args.n_images,
            seed=args.seed,
            output_prefix=output_dir / f"importance_vs_baseline_seed{args.seed}",
            n_segments=args.n_segments,
            n_clusters=args.n_clusters,
            compactness=args.compactness,
        )

    if args.mode in {"all", "qualitative"}:
        if generated_records is None:
            # Generate records for qualitative visualization
            methods = _build_importance_vs_baseline_methods(args.ab_strength, args.chroma_scale, args.tau, args.soft_topk)
            generated_records = run_quantitative_experiment(
                cfg=cfg,
                model=model,
                dataset=dataset,
                class_names=class_names,
                prototypes=prototypes,
                methods=methods,
                n_images=args.n_images,
                seed=args.seed,
                output_prefix=output_dir / f"importance_vs_baseline_seed{args.seed}",
                n_segments=args.n_segments,
                n_clusters=args.n_clusters,
                compactness=args.compactness,
            )

        run_qualitative_export(
            cfg=cfg,
            dataset=dataset,
            class_names=class_names,
            prototypes=prototypes,
            records=generated_records,
            output_dir=output_dir / "qualitative",
            n_segments=args.n_segments,
            n_clusters=args.n_clusters,
            compactness=args.compactness,
            ab_strength=args.ab_strength,
            chroma_scale=args.chroma_scale,
            tau=args.tau,
            soft_topk=args.soft_topk,
        )

    print("Done. Outputs written to:", output_dir)


if __name__ == "__main__":
    main()
