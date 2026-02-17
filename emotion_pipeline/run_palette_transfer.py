import argparse
from pathlib import Path
import numpy as np
from skimage.color import lab2rgb

from .attention_config import AttentionModelConfig
from .config import DATASET_NAME, get_checkpoint_dir, get_output_dir, get_paths
from .dataset_registry import get_dataset_info
from .palette_transfer.prototype_palette import (
    load_model,
    load_prototypes,
    run_transfer,
    run_transfer_multi_preview,
)
from .palette_transfer.prototype_palette_builder import PrototypePaletteBuilder
from .palette_transfer.importance_transfer import (
    GlobalColorImportancePaletteTransfer,
    RegionalColorImportancePaletteTransfer,
    run_transfer_with_importance,
    run_transfer_global_multi_preview,
    run_transfer_regional_multi_preview,
)


def build_parser():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build")
    build.add_argument("--checkpoint", default=None)
    build.add_argument("--dataset", default=DATASET_NAME)
    build.add_argument("--split", default="train", choices=["train", "test"])
    build.add_argument("--output", default=None)
    build.add_argument("--n_segments", type=int, default=80)
    build.add_argument("--n_clusters", type=int, default=12)
    build.add_argument("--compactness", type=float, default=8.0)
    build.add_argument("--topk_regions", type=int, default=5)
    build.add_argument("--palette_k", type=int, default=8)
    build.add_argument("--max_images_per_class", type=int, default=200)
    build.add_argument("--max_pixels_per_class", type=int, default=20000)
    build.add_argument("--seed", type=int, default=42)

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
    transfer_global.add_argument("--image", required=True, help="Input image path")
    transfer_global.add_argument("--source_emotion", default="joy", help="Source emotion name")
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
        output_path = Path(args.output) if args.output else get_output_dir("palette_prototypes") / "prototypes.npz"
        info = get_dataset_info(args.dataset)
        from .palette_transfer.superpixel_extractor import SuperpixelPaletteExtractor
        import numpy as np
        extractor = SuperpixelPaletteExtractor(
            n_segments=args.n_segments,
            n_clusters=args.n_clusters,
            compactness=args.compactness,
        )
        rng = np.random.default_rng(args.seed)
        paths = get_paths_for(args.dataset)
        csv_path = paths.train_csv if args.split == "train" else paths.test_csv
        dataset = info.dataset_cls(
            csv_path=str(csv_path),
            img_root=str(paths.img_root),
            transform=None,
            use_scaled_va=True,
        )
        builder = PrototypePaletteBuilder(model, cfg, info, extractor, rng)
        builder.build(
            dataset=dataset,
            split=args.split,
            output_path=output_path,
            n_segments=args.n_segments,
            n_clusters=args.n_clusters,
            compactness=args.compactness,
            topk_regions=args.topk_regions,
            palette_k=args.palette_k,
            max_images_per_class=args.max_images_per_class,
            max_pixels_per_class=args.max_pixels_per_class,
            seed=args.seed,
        )
        print(f"Saved prototypes to {output_path}")
        print(f"Metadata: {output_path.with_suffix('.json')}")
    elif args.command == "transfer":
        checkpoint_path = Path(args.checkpoint) if args.checkpoint else get_checkpoint_dir("attention") / "best_model.pt"
        model = load_model(cfg, checkpoint_path)
        output_dir = Path(args.output_dir) if args.output_dir else get_output_dir(f"palette_transfer/transfer_basic")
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
    elif args.command == "transfer_global":
        print("[Global Color Importance Transfer]")
        print(f"Dataset: {DATASET_NAME}")
        print(f"Using global color importance to select emotionally impactful colors")
        print(f"Source emotion: {args.source_emotion}")
        print(f"Top-K colors: {args.top_k}")
        
        checkpoint_path = Path(args.checkpoint) if args.checkpoint else get_checkpoint_dir("attention") / "best_model.pt"
        model = load_model(cfg, checkpoint_path)
        output_dir = Path(args.output_dir) if args.output_dir else get_output_dir(f"palette_transfer/transfer_global")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        paths = get_paths()
        image_path = Path(args.image)
        if not image_path.is_absolute():
            image_path = paths.img_root / image_path
        
        # Note: This requires pre-computed emotion palettes & importance scores
        # For now, we demonstrate the structure
        print(f"\n[Implementation Note]")
        print(f"Global transfer requires:")
        print(f"  1. Pre-computed emotion palettes (from build command)")
        print(f"  2. Color importance scores per emotion (from run_color_importance analysis)")
        print(f"  3. Mapping to relate source→target emotion colors")
        print(f"\nOutput structure:")
        print(f"  Base: {output_dir}")
        print(f"  Image: {image_path}")
        print(f"  Top-K colors: {args.top_k}")
        
        # Generate previews for all emotions if requested
        if args.preview_all_emotions:
            print(f"\n[Generating previews for all target emotions]")
            info = get_dataset_info(DATASET_NAME)
            target_emotions = [e for e in info.class_names if e.lower() != "neutral"]
            
            try:
                # Load precomputed palettes
                prototype_path = Path(args.prototype)
                palettes = load_prototypes(prototype_path)
                
                # Use prototype weights as a simple global-importance proxy.
                emotion_global_importance = {
                    emotion: np.asarray(palette.weights, dtype=np.float32)
                    for emotion, palette in palettes.items()
                }

                # Prototypes store LAB centers; convert to RGB correctly.
                emotion_palettes = {
                    emotion: np.clip(lab2rgb(palette.centers_lab.reshape(-1, 1, 3)).squeeze(1), 0, 1)
                    for emotion, palette in palettes.items()
                }
                
                out_path = run_transfer_global_multi_preview(
                    image_path=image_path,
                    source_emotion=args.source_emotion,
                    target_emotions=target_emotions,
                    emotion_palettes=emotion_palettes,
                    emotion_global_importance=emotion_global_importance,
                    output_dir=output_dir,
                    top_k=args.top_k,
                )
                if out_path is None:
                    print("No preview saved (no target transfers were generated).")
                else:
                    print(f"✓ Multi-emotion preview generated: {out_path}")
            except Exception as e:
                print(f"Failed to generate multi-emotion preview: {str(e)}")
                import traceback
                traceback.print_exc()
        
        
    elif args.command == "transfer_regional":
        print("[Regional Superpixel-Based Color Importance Transfer]")
        print(f"Dataset: {DATASET_NAME}")
        print(f"Using superpixel regional importance to adapt colors per region")
        print(f"Source emotion: {args.source_emotion}")
        print(f"Superpixel segments: {args.n_segments}")
        print(f"Merged clusters: {args.n_clusters}")
        
        checkpoint_path = Path(args.checkpoint) if args.checkpoint else get_checkpoint_dir("attention") / "best_model.pt"
        model = load_model(cfg, checkpoint_path)
        output_dir = Path(args.output_dir) if args.output_dir else get_output_dir(f"palette_transfer/transfer_regional")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        paths = get_paths()
        image_path = Path(args.image)
        if not image_path.is_absolute():
            image_path = paths.img_root / image_path
        
        # Create regional transfer object
        transfer_obj = RegionalColorImportancePaletteTransfer(
            palette_rgb=np.zeros((8, 3)),  # Placeholder
            regional_importance_map={},
            n_segments=args.n_segments,
            n_clusters=args.n_clusters
        )
        
        print(f"\n[Implementation Note]")
        print(f"Regional transfer requires:")
        print(f"  1. Pre-computed emotion palettes")
        print(f"  2. Regional importance maps (superpixel drops) per emotion")
        print(f"  3. Model for computing real-time regional importance")
        print(f"\nOutput structure:")
        print(f"  Base: {output_dir}")
        print(f"  Image: {image_path}")
        print(f"  Superpixel configuration:")
        print(f"    - Initial segments: {args.n_segments}")
        print(f"    - Merged clusters: {args.n_clusters}")
        
        # Generate previews for all emotions if requested
        if args.preview_all_emotions:
            print(f"\n[Generating previews for all target emotions]")
            info = get_dataset_info(DATASET_NAME)
            target_emotions = [e for e in info.class_names if e.lower() != "neutral"]
            
            try:
                # Load precomputed palettes
                prototype_path = Path(args.prototype)
                palettes = load_prototypes(prototype_path)
                
                # Prototypes store LAB centers; convert to RGB correctly.
                emotion_palettes = {
                    emotion: np.clip(lab2rgb(palette.centers_lab.reshape(-1, 1, 3)).squeeze(1), 0, 1)
                    for emotion, palette in palettes.items()
                }

                # Compute per-emotion regional importance maps for this image using the loaded model.
                # This is slower than the placeholder version but produces meaningful regional behavior.
                info = get_dataset_info(DATASET_NAME)
                name_to_idx = {name.lower(): i for i, name in enumerate(info.class_names)}
                emotion_regional_importance = {}
                compute_targets = [e for e in target_emotions if e.lower() in name_to_idx]
                for i, emo in enumerate(compute_targets, start=1):
                    print(f"Computing regional importance {i}/{len(compute_targets)}: {emo}")
                    emotion_regional_importance[emo] = transfer_obj.compute_regional_importance(
                        image_path=image_path,
                        model=model,
                        device=cfg.device,
                        head="emotion",
                        target_class=name_to_idx[emo.lower()],
                    )
                
                out_path = run_transfer_regional_multi_preview(
                    image_path=image_path,
                    source_emotion=args.source_emotion,
                    target_emotions=target_emotions,
                    emotion_palettes=emotion_palettes,
                    emotion_regional_importance=emotion_regional_importance,
                    output_dir=output_dir,
                    n_segments=args.n_segments,
                    n_clusters=args.n_clusters,
                )
                if out_path is None:
                    print("No preview saved (no target transfers were generated).")
                else:
                    print(f"✓ Multi-emotion preview generated: {out_path}")
            except Exception as e:
                print(f"Failed to generate multi-emotion preview: {str(e)}")
                import traceback
                traceback.print_exc()


if __name__ == "__main__":
    main()
