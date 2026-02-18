import argparse
from pathlib import Path
import numpy as np
from skimage.color import lab2rgb
from .attention_config import AttentionModelConfig
from .config import DATASET_NAME, get_checkpoint_dir, get_output_dir, get_paths
from .dataset_registry import get_dataset_info

from .palette_transfer.importance_transfer import (
    load_model,
    load_prototypes,
    run_transfer,
    run_transfer_multi_preview,
)
from .palette_transfer.palette_builder_global import GlobalPaletteBuilder
from .palette_transfer.palette_builder_regional import RegionalPaletteBuilder
from .superpixel_extractor import SuperpixelPaletteExtractor


def build_parser():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build")
    build.add_argument("--checkpoint", default=None)
    build.add_argument("--dataset", default=DATASET_NAME)
    build.add_argument("--split", default="train", choices=["train", "test"])
    build.add_argument("--output", default=None)
    build.add_argument("--palette_k", type=int, default=8)
    build.add_argument("--max_images_per_class", type=int, default=200)
    build.add_argument("--max_pixels_per_class", type=int, default=20000)
    build.add_argument("--seed", type=int, default=42)
    build.add_argument("--build_type", choices=["global", "regional"], default="global", help="Type of palette build: global or regional")
    # global/regional specific
    build.add_argument("--global_k", type=int, default=12, help="Number of global color clusters (for global/regional)")
    build.add_argument("--topk_colors", type=int, default=8, help="Top-K colors for global build")
    build.add_argument("--sample_size", type=int, default=8000, help="Sample size for kmeans (global/regional)")
    build.add_argument("--max_pixels_per_image", type=int, default=20000, help="Max pixels per image (global/regional)")
    build.add_argument("--max_pixels_per_bucket", type=int, default=200000, help="Max pixels per bucket (regional)")
    build.add_argument("--k_colors_per_sp", type=int, default=2, help="Top colors per superpixel (regional)")
    build.add_argument("--fg_thr", type=float, default=0.7, help="Foreground threshold (regional)")
    build.add_argument("--bg_thr", type=float, default=0.3, help="Background threshold (regional)")

    transfer = sub.add_parser("transfer")
    transfer.add_argument("--checkpoint", default=None)
    transfer.add_argument("--prototype", required=True)
    transfer.add_argument("--image", default="amusement/amusement_06284.jpg")
    transfer.add_argument("--no_preview_all5", action="store_false", dest="preview_all5", default=True)
    transfer.add_argument("--output_dir", default=None)
    transfer.add_argument("--n_segments", type=int, default=80)
    transfer.add_argument("--n_clusters", type=int, default=12)
    transfer.add_argument("--compactness", type=float, default=8.0)
    transfer.add_argument("--ab_strength", type=float, default=0.6)
    transfer.add_argument("--chroma_scale", type=float, default=1.0)

    transfer_global = sub.add_parser("transfer_global")
    transfer_global.add_argument("--checkpoint", default=None)
    transfer_global.add_argument("--prototype", required=True, help="Path to precomputed emotion palettes")
    transfer_global.add_argument("--image", default="amusement/amusement_06284.jpg")
    transfer_global.add_argument("--source_emotion", default="amusement", help="Source emotion name")
    transfer_global.add_argument("--output_dir", default=None)
    transfer_global.add_argument("--top_k", type=int, default=5, help="Use top K most important colors")
    transfer_global.add_argument("--n_segments", type=int, default=80)
    transfer_global.add_argument("--n_clusters", type=int, default=12)
    transfer_global.add_argument("--seed", type=int, default=42)
    transfer_global.add_argument("--preview_all_emotions", action="store_true", default=True, help="Generate previews for all emotion targets")

    transfer_regional = sub.add_parser("transfer_regional")
    transfer_regional.add_argument("--checkpoint", default=None)
    transfer_regional.add_argument("--prototype", required=True, help="Path to precomputed emotion palettes")
    transfer_regional.add_argument("--image", required=True, help="Input image path")
    transfer_regional.add_argument("--source_emotion", default="joy", help="Source emotion name")
    transfer_regional.add_argument("--output_dir", default=None)
    transfer_regional.add_argument("--n_segments", type=int, default=80)
    transfer_regional.add_argument("--n_clusters", type=int, default=12)
    transfer_regional.add_argument("--preview_all_emotions", action="store_true", default=True, help="Generate previews for all emotion targets")

    return ap


def main():
    ap = build_parser()
    args = ap.parse_args()

    cfg = AttentionModelConfig()
    if args.command == "build":
        checkpoint_path = Path(args.checkpoint) if args.checkpoint else get_checkpoint_dir("attention") / "best_model.pt"
        model = load_model(cfg, checkpoint_path)
        output_path = Path(args.output) if args.output else get_output_dir("palette_prototypes") / f"prototypes_{args.build_type}.npz"
        info = get_dataset_info(args.dataset)
        paths = get_paths()
        csv_path = paths.train_csv if args.split == "train" else paths.test_csv
        dataset = info.dataset_cls(
            csv_path=str(csv_path),
            img_root=str(paths.img_root),
            transform=None,
            use_scaled_va=True,
        )
        if args.build_type == "global":
            from .palette_transfer.palette_builder_global import GlobalPaletteBuilder
            builder = GlobalPaletteBuilder(model, cfg, info.class_names, seed=args.seed)
            builder.build(
                dataset=dataset,
                output_path=output_path,
                palette_k=args.palette_k,
                global_k=args.global_k,
                topk_colors=args.topk_colors,
                sample_size=args.sample_size,
                max_images_per_class=args.max_images_per_class,
                max_pixels_per_image=args.max_pixels_per_image,
                max_pixels_per_class=args.max_pixels_per_class,
            )
            print(f"Saved global prototypes to {output_path}")
        elif args.build_type == "regional":
            from .palette_transfer.palette_builder_regional import RegionalPaletteBuilder
            from .superpixel_extractor import SuperpixelPaletteExtractor
            extractor = SuperpixelPaletteExtractor(
                n_segments=80,
                n_clusters=12,
                compactness=8.0,
            )
            builder = RegionalPaletteBuilder(model, cfg, info.class_names, seed=args.seed)
            builder.build(
                dataset=dataset,
                output_path=output_path,
                palette_k=args.palette_k,
                global_k=args.global_k,
                k_colors_per_sp=args.k_colors_per_sp,
                sample_size=args.sample_size,
                max_images_per_class=args.max_images_per_class,
                max_pixels_per_image=args.max_pixels_per_image,
                max_pixels_per_bucket=args.max_pixels_per_bucket,
                extractor=extractor,
            )
            print(f"Saved regional prototypes to {output_path}")
    
    elif args.command == "transfer":
        checkpoint_path = Path(args.checkpoint) if args.checkpoint else get_checkpoint_dir("attention") / "best_model.pt"
        model = load_model(cfg, checkpoint_path)
        # Set output_dir based on prototype file type
        if args.output_dir:
            output_dir = Path(args.output_dir)
        else:
            proto_str = str(args.prototype).lower()
            if "regional" in proto_str:
                output_dir = get_output_dir("palette_transfer/transfer_regional")
            elif "global" in proto_str:
                output_dir = get_output_dir("palette_transfer/transfer_global")
            else:
                output_dir = get_output_dir("palette_transfer/transfer_basic")
        output_dir.mkdir(parents=True, exist_ok=True)
        paths = get_paths()
        image_path = Path(args.image)
        if not image_path.is_absolute():
            image_path = paths.img_root / image_path

        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        proto_path = Path(args.prototype)
        if not proto_path.exists():
            raise FileNotFoundError(f"Prototype file not found: {proto_path}")

        # Helpful diagnostics: show which emotions exist inside the prototype file.
        proto_palettes = load_prototypes(proto_path)
        print(f"Prototype emotions available ({len(proto_palettes)}): {sorted(proto_palettes.keys())}")
        
        if args.preview_all5:
            info = get_dataset_info(DATASET_NAME)
            target_emotions = [e for e in info.class_names if e.lower() != "neutral"]
            print(f"Generating previews for all target emotions: {target_emotions}")
            run_transfer_multi_preview(
                cfg=cfg,
                image_path=image_path,
                prototype_path=proto_path,
                target_emotions=target_emotions,
                output_dir=output_dir,
                n_segments=args.n_segments,
                n_clusters=args.n_clusters,
                compactness=args.compactness,
                ab_strength=args.ab_strength,
                chroma_scale=args.chroma_scale,
            )
        print(f"Saved transfer outputs to {output_dir}")
        print(f"Dataset: {DATASET_NAME}")
        print(f"Transfer type: Basic Prototype Transfer")

    

if __name__ == "__main__":
    main()
