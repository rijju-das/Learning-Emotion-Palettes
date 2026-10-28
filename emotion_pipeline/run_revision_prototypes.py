"""Build colour-aligned prototypes using the training paths in config.py.

Run from the repository root using Python 3.10+:
    python -m emotion_pipeline.run_revision_prototypes --help

This entrypoint does not train a critic, touch old result files, or choose
hyperparameters using validation/test transfer scores.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path


def positive_int(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["emoset_new", "emotion6", "emotion_ori", "dvisa"],
                        help="Dataset to build; defaults to config.DATASET_NAME")
    parser.add_argument("--train-csv", type=Path,
                        help="Optional override for the selected dataset's config.train_csv")
    parser.add_argument("--img-root", type=Path,
                        help="Optional override for the selected dataset's config.img_root")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--build-type", choices=["global", "regional", "both"], default="both")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--backbone", default="dinov2_vitb14")
    parser.add_argument("--num-heads", type=positive_int, default=4,
                        help="Must match training: repository attention default is 4, extended is 8; not inferable from weights")
    parser.add_argument("--max-images-per-class", type=positive_int, default=200)
    parser.add_argument("--global-k", type=positive_int, default=12)
    parser.add_argument("--palette-k", type=positive_int, default=8)
    parser.add_argument("--topk-colors", type=positive_int, default=8)
    parser.add_argument("--k-colors-per-sp", type=positive_int, default=2)
    parser.add_argument("--sample-size", type=positive_int, default=8000)
    parser.add_argument("--max-pixels-per-image", type=positive_int, default=20000)
    parser.add_argument("--max-pixels-per-class", type=positive_int, default=20000)
    parser.add_argument("--max-pixels-per-bucket", type=positive_int, default=200000)
    parser.add_argument("--threads", type=positive_int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def resolve_config_paths(args):
    """Use the selected dataset's configuration, with explicit CLI overrides.

    Resolve after argument parsing so --help does not import the model runtime.
    Always use train_csv, never the test_csv field used for validation during
    critic training. Keep checkpoint selection explicit to avoid changing the
    critic when config.TRAIN_VARIANT is changed for a different experiment.
    """
    from .config import DATASET_NAME, get_paths_for

    if args.dataset is None:
        args.dataset = DATASET_NAME
    paths = get_paths_for(args.dataset)
    if args.train_csv is None:
        args.train_csv = Path(paths.train_csv)
    if args.img_root is None:
        args.img_root = Path(paths.img_root)
    return args


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv=None):
    args = resolve_config_paths(build_parser().parse_args(argv))
    print(f"Dataset: {args.dataset}\nImage root: {args.img_root}\nTraining CSV: {args.train_csv}", flush=True)
    for path in [args.train_csv, args.checkpoint]:
        if not path.is_file():
            raise FileNotFoundError(path)
    if not args.img_root.is_dir():
        raise NotADirectoryError(args.img_root)
    modes = ["global", "regional"] if args.build_type == "both" else [args.build_type]
    outputs = {mode: args.output_dir / f"prototypes_{mode}_aligned_v1.npz" for mode in modes}
    for path in outputs.values():
        if path.exists() or path.with_suffix(".run.json").exists():
            raise FileExistsError(f"Refusing to overwrite {path}; choose a fresh output directory")

    import torch
    from dataclasses import replace
    from .attention_config import AttentionModelConfig
    from .dataset_registry import get_dataset_info
    from .palette_transfer.palette_builder_global import GlobalPaletteBuilder
    from .palette_transfer.palette_builder_regional import RegionalPaletteBuilder
    from .models.dinov2_multitask_extended import create_model
    from .superpixel_extractor import SuperpixelPaletteExtractor

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Run on your GPU compute node, or explicitly pass --device cpu.")
    info = get_dataset_info(args.dataset)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    num_emotions = state["emotion_head.1.weight"].shape[0]
    if num_emotions != len(info.class_names):
        raise ValueError(f"Checkpoint has {num_emotions} classes, but {args.dataset} has {len(info.class_names)}")
    has_queries = "attention_pooling.queries" in state
    if any(key.startswith("attention_pooling.") for key in state) and not has_queries:
        raise ValueError("This revision runner currently supports baseline and multi-query checkpoints only")
    num_queries = int(state["attention_pooling.queries"].shape[1]) if has_queries else 1
    cfg = replace(
        AttentionModelConfig(), device=args.device, backbone_name=args.backbone,
        num_emotions=num_emotions, va_dims=int(state["va_head.1.weight"].shape[0]),
        model_type="multi_query" if has_queries else "baseline",
        num_queries=num_queries, num_attention_heads=args.num_heads,
    )
    print(f"Loading critic from {args.checkpoint}; model={cfg.model_type}, heads={args.num_heads}", flush=True)
    model = create_model(
        model_type=cfg.model_type, backbone_name=cfg.backbone_name, dropout=cfg.dropout,
        use_cls_plus_patchmean=True, num_queries=cfg.num_queries,
        num_heads=cfg.num_attention_heads, num_emotions=cfg.num_emotions, va_dims=cfg.va_dims,
    )
    model.load_state_dict(state, strict=True)
    model.to(cfg.device).eval()
    del state
    dataset = info.dataset_cls(csv_path=str(args.train_csv), img_root=str(args.img_root),
                               transform=None, use_scaled_va=True)
    if not len(dataset):
        raise ValueError("The training dataset is empty after label filtering")
    metadata = {
        "status": "prototype_build_only_not_a_reviewer_result",
        "dataset": args.dataset, "split": "train", "class_names": info.class_names,
        "checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": sha256(args.checkpoint),
        "train_csv": str(args.train_csv.resolve()), "train_csv_sha256": sha256(args.train_csv),
        "dataset_rows": len(dataset), "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "critic_model_type": cfg.model_type, "num_queries": num_queries,
        "torch_version": str(torch.__version__),
        "device_name": torch.cuda.get_device_name(torch.device(args.device)) if args.device.startswith("cuda") else args.device,
    }
    for mode in modes:
        print(f"Starting {mode}: at most {args.max_images_per_class} training images/class", flush=True)
        started = time.perf_counter()
        builder_cls = GlobalPaletteBuilder if mode == "global" else RegionalPaletteBuilder
        builder = builder_cls(model, cfg, info.class_names, seed=args.seed)
        kwargs = dict(dataset=dataset, output_path=outputs[mode], palette_k=args.palette_k,
                      global_k=args.global_k, sample_size=args.sample_size,
                      max_images_per_class=args.max_images_per_class,
                      max_pixels_per_image=args.max_pixels_per_image)
        if mode == "global":
            kwargs.update(topk_colors=args.topk_colors, max_pixels_per_class=args.max_pixels_per_class)
        else:
            kwargs.update(k_colors_per_sp=args.k_colors_per_sp,
                          max_pixels_per_bucket=args.max_pixels_per_bucket,
                          extractor=SuperpixelPaletteExtractor(n_segments=80, n_clusters=12, compactness=8.0))
        builder.build(**kwargs)
        elapsed = time.perf_counter() - started
        import numpy as np
        with np.load(outputs[mode]) as data:
            missing = [name for name in info.class_names if f"{name}_centers" not in data]
            contributing = data["contributing_image_counts"].tolist()
        run_metadata = dict(metadata, build_type=mode, elapsed_seconds=elapsed,
                            missing_palette_classes=missing, contributing_image_counts=contributing)
        with outputs[mode].with_suffix(".run.json").open("x") as handle:
            json.dump(run_metadata, handle, indent=2)
        print(f"Saved {outputs[mode]} ({elapsed:.1f} seconds)", flush=True)
        if missing:
            print(f"WARNING: no supportive palette for {missing}; do not silently exclude these targets in evaluation.", flush=True)


if __name__ == "__main__":
    main()
