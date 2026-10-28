"""Run/resume the combined CVIU revision evaluation without training.

Run from the repository root: python -m emotion_pipeline.run_revision_evaluation --help
The output directory belongs to one immutable protocol. To resume, repeat the
same command. Changed checkpoints, split manifests, selected image file metadata,
parameters, runtime versions or Python sources require a NEW output directory.
"""

import argparse
import importlib.metadata
import importlib.util
import json
import sys
import time
import traceback
from pathlib import Path


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("Must be positive")
    return value


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--datasets", nargs="+", choices=["emoset_new", "emotion6", "emotion_ori", "dvisa"],
                        help="Datasets for palettes/transfer/controls; defaults to config.DATASET_NAME")
    parser.add_argument("--critic-datasets", nargs="+", choices=["emoset_new", "emotion6", "emotion_ori", "dvisa"],
                        help="Datasets for recognition metrics; defaults to --datasets; can include additional datasets")
    parser.add_argument("--variants", nargs="+", choices=["base", "attention", "extended"], default=["base", "attention", "extended"])
    parser.add_argument("--critic-variant", choices=["base", "attention", "extended"], default="attention")
    parser.add_argument("--checkpoint-root", type=Path, default=Path("checkpoints"))
    parser.add_argument("--paths-json", type=Path, help="Optional per-dataset overrides; otherwise use config.py directly")
    parser.add_argument("--stages", nargs="+", choices=["critic", "prototypes", "transfers", "counterfactuals"],
                        default=["critic", "prototypes", "transfers", "counterfactuals"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--quality", choices=["full", "basic"], default="full",
                        help="full requires LPIPS and independent pretrained DINO; basic explicitly omits both and is incomplete R2.2 evidence")
    parser.add_argument("--train-per-class", type=positive, help="Pilot 2; full 50; first N training rows/class")
    parser.add_argument("--eval-per-class", type=positive, help="Pilot 1; full 10; seeded class-balanced random sample")
    parser.add_argument("--critic-per-class", type=positive, help="Pilot 2; full uses ALL evaluation images by default")
    parser.add_argument("--batch-size", type=positive, default=16)
    parser.add_argument("--threads", type=positive, default=4)
    parser.add_argument("--bootstrap", type=positive, help="Pilot 100; full 1000")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backbone", default="dinov2_vitb14")
    parser.add_argument("--image-size", type=positive, default=224)
    parser.add_argument("--global-k", type=positive, default=12)
    parser.add_argument("--palette-k", type=positive, default=8)
    parser.add_argument("--kmeans-samples", type=positive, default=8000)
    parser.add_argument("--pixels-per-image", type=positive, default=20000)
    parser.add_argument("--pixels-per-class", type=positive, default=20000,
                        help="SAME cap for global/regional factorial cells to avoid a sample-budget confound")
    parser.add_argument("--segments", type=positive, default=80)
    parser.add_argument("--regions", type=positive, default=12)
    parser.add_argument("--strength", type=float, default=.6)
    parser.add_argument("--tau", type=float, default=12.)
    parser.add_argument("--soft-topk", type=positive, default=3)
    parser.add_argument("--preflight-only", action="store_true", help="Validate files/splits/dependencies; no model inference or weight downloads")
    return parser


def resolve_args(args):
    from .config import DATASET_NAME
    args.datasets = list(dict.fromkeys(args.datasets or [DATASET_NAME]))
    args.critic_datasets = list(dict.fromkeys(args.critic_datasets or args.datasets))
    args.variants = list(dict.fromkeys(args.variants))
    args.stages = list(dict.fromkeys(args.stages))
    full = args.mode == "full"
    args.train_per_class = args.train_per_class or (50 if full else 2)
    args.eval_per_class = args.eval_per_class or (10 if full else 1)
    args.critic_per_class = args.critic_per_class or (None if full else 2)
    args.bootstrap = args.bootstrap or (1000 if full else 100)
    if not 0 <= args.strength <= 1 or not 0 < args.tau < float("inf"):
        raise ValueError("strength must be in [0,1]; tau must be finite and positive")
    if args.seed < 0:
        raise ValueError("seed must be nonnegative")
    if args.image_size < 28 or args.image_size % 14:
        raise ValueError("DINOv2 image size must be >=28 and a multiple of 14")
    return args


def code_hash():
    from .run_revision_prototypes import sha256
    from .revision_evaluation.core import fingerprint
    package = Path(__file__).resolve().parent
    return fingerprint({str(path.relative_to(package)): sha256(path)
                        for path in sorted(package.rglob("*.py")) if "tests" not in path.parts})


def execute(args):
    """Only one process may write a given run directory at a time (Linux/macOS)."""
    import fcntl
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / ".runner.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another process is already using this output directory") from error
        return _execute_locked(args)


def _execute_locked(args):
    import torch
    from .revision_evaluation.core import fingerprint, write_json
    from .revision_evaluation.runtime import QualityModels, load_critic, resolve_dataset
    from .revision_evaluation.stages import counterfactual_stage, critic_stage, load_palettes, prototype_stage, transfer_stage

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    if args.device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Run on a GPU node, or explicitly choose --device cpu.")
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    quality_requested = bool(set(args.stages) & {"transfers", "counterfactuals"})
    if args.quality == "full" and quality_requested and importlib.util.find_spec("lpips") is None:
        raise RuntimeError("LPIPS is missing. Run: python -m pip install -r requirements-revision.txt. Basic mode must be explicitly selected and does NOT supply perceptual/semantic model metrics.")
    overrides = json.loads(args.paths_json.read_text()) if args.paths_json else {}
    names = list(dict.fromkeys(args.datasets + args.critic_datasets))
    datasets = {}
    for name in names:
        print(f"Preflight: {name} (configuration paths, manifests, checkpoints, required images)", flush=True)
        datasets[name] = resolve_dataset(name, overrides, args)
        metadata = datasets[name]["metadata"]
        paths = [datasets[name]["train"].paths[i] for i in metadata["selected_training_indices"]]
        paths += [datasets[name]["evaluation"].paths[i] for i in sorted(set(metadata["selected_evaluation_indices"] + metadata["critic_indices"]))]
        # Detect changed selected inputs on resume without reading every image's contents.
        metadata["selected_image_file_metadata_sha256"] = fingerprint([
            (path, Path(path).stat().st_size, Path(path).stat().st_mtime_ns) for path in paths])
        print(f"  {name}: {metadata['eval_role']}; {len(metadata['critic_indices'])} critic images, "
              f"{len(metadata['selected_evaluation_indices'])} transfer/control sources", flush=True)
    versions = {}
    for name in ("torch", "torchvision", "numpy", "scikit-learn", "scikit-image", "scipy", "Pillow", "matplotlib", "lpips"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not installed"
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
                if key not in {"output_dir", "preflight_only", "stages"}}
    protocol = dict(schema="cviu_revision_combined_v1", settings=settings,
                    datasets={name: value["metadata"] for name, value in datasets.items()},
                    code_sha256=code_hash(), versions=versions, python=sys.version,
                    device_name=torch.cuda.get_device_name(torch.device(args.device)) if args.device.startswith("cuda") else args.device,
                    warning="Pilot results are software/runtime checks, not final reviewer evidence.",
                    transfer_definition="Fixed source segmentation for ALL cells; LAB chroma blend 0.6 by default; no luminance transfer. Global/regional factor refers to PALETTE EXTRACTION.",
                    weighting_definition="Frequency-only sets critic drop to 1; importance uses positive neutralisation drop times matched class frequency (and within-region occupancy for regional). Selection, sampling and prototype masses are downstream of this factor.",
                    assignment_definition="hard and soft share top-k nearest nonzero-mass centres and score -LAB-ab-distance/tau + log(palette mass). Hard=argmax; soft=normalised exp. Literal Euclidean nearest on importance-derived palettes is an EXTRA baseline, not a factorial cell.",
                    limitations=["No retraining and no human perceptual causality study.",
                                 "Path overlap checks do not detect different filenames containing duplicate images.",
                                 "Colour naturalness and semantic metrics are proxies, not human ratings.",
                                 "Current critic attributions/transfers evaluated by the same critic, not an independent emotion classifier.",
                                 "CIs reflect evaluation-image sampling, not training seeds or dataset curation uncertainty."])
    signature = fingerprint(protocol)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.json"
    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text())
        if saved.get("signature") != signature:
            raise ValueError("Output protocol differs (code/parameters/data/checkpoints/runtime). Use a NEW --output-dir; cached results will not be mixed.")
        print("Resuming matching protocol; completed stages/images/batches will be reused.", flush=True)
    elif any(path.name != ".runner.lock" for path in args.output_dir.iterdir()):
        raise FileExistsError("Nonempty output directory has no matching manifest; choose a fresh directory")
    else:
        write_json(manifest_path, dict(signature=signature, protocol=protocol))
    if args.preflight_only:
        print(f"Preflight passed. Manifest: {manifest_path}. Model/LPIPS weight availability is checked when models are loaded.", flush=True)
        return

    status = dict(signature=signature, requested_stages=args.stages, completed=[], state="running")
    status_path = args.output_dir / "RUN_STATUS.json"
    write_json(status_path, status)
    quality = None

    def run_stage(name, directory, action):
        marker = directory / "COMPLETE.json"
        if marker.is_file():
            record = json.loads(marker.read_text())
            if record["signature"] != signature:
                raise ValueError(f"Mismatched stage marker {marker}")
            print(f"Reusing completed stage: {name}", flush=True)
        else:
            status.update(current_stage=name)
            write_json(status_path, status)
            started = time.perf_counter()
            action()
            record = dict(signature=signature, stage=name, elapsed_seconds_this_invocation=time.perf_counter() - started)
            write_json(marker, record)
            print(f"Finished {name}: {record['elapsed_seconds_this_invocation']:.1f} seconds this invocation", flush=True)
        status["completed"].append(record)
        write_json(status_path, status)

    try:
        # Numerical critic evidence first; process one model at a time.
        if "critic" in args.stages:
            for name in args.critic_datasets:
                data = datasets[name]
                for variant in args.variants:
                    directory = args.output_dir / name / "critic_evaluation" / variant
                    def critic_action(data=data, variant=variant, directory=directory):
                        model, _ = load_critic(data["metadata"]["checkpoints"][variant], args, len(data["info"].class_names))
                        critic_stage(data, model, variant, directory, args)
                    run_stage(f"{name}/critic/{variant}", directory, critic_action)
                    if args.device.startswith("cuda"):
                        torch.cuda.empty_cache()
        for name in args.datasets:
            if not set(args.stages) & {"prototypes", "transfers", "counterfactuals"}:
                continue
            data = datasets[name]
            root = args.output_dir / name
            needed = [stage for stage, folder in (("prototypes", "prototypes"), ("transfers", "factorial_quality"), ("counterfactuals", "counterfactuals"))
                      if stage in args.stages and not (root / folder / "COMPLETE.json").is_file()]
            model = cfg = None
            if needed:
                model, cfg = load_critic(data["metadata"]["checkpoints"][args.critic_variant], args, len(data["info"].class_names))
            if "prototypes" in args.stages:
                run_stage(f"{name}/prototypes", root / "prototypes",
                          lambda: prototype_stage(data, model, cfg, root / "prototypes", args))
            if set(needed) & {"transfers", "counterfactuals"} and quality is None:
                quality = QualityModels(args)
            if "transfers" in args.stages:
                def transfer_action():
                    if not (root / "prototypes" / "COMPLETE.json").is_file():
                        raise ValueError("Transfer requires the completed prototypes stage in this same run directory")
                    palettes = load_palettes(data, root / "prototypes")
                    transfer_stage(data, model, palettes, quality, root / "factorial_quality", args)
                run_stage(f"{name}/transfers", root / "factorial_quality", transfer_action)
            if "counterfactuals" in args.stages:
                run_stage(f"{name}/counterfactuals", root / "counterfactuals",
                          lambda: counterfactual_stage(data, model, quality, root / "counterfactuals", args))
            del model
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()
        status.update(state="completed_requested_stages", current_stage=None,
                      mode=args.mode, quality=args.quality,
                      caution="Stage completion is NOT a claim that every reviewer concern is scientifically resolved.")
        write_json(status_path, status)
        print(f"Requested stages finished. Inspect {status_path} and each summary.json before writing results.", flush=True)
    except (Exception, KeyboardInterrupt) as error:
        status.update(state="interrupted_resumable" if isinstance(error, KeyboardInterrupt) else "failed_resumable",
                      error=str(error), traceback=traceback.format_exc())
        write_json(status_path, status)
        raise


def main(argv=None):
    execute(resolve_args(build_parser().parse_args(argv)))


if __name__ == "__main__":
    main()
