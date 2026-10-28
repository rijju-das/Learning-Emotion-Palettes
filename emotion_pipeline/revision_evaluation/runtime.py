"""Dataset/checkpoint loading and batched inference, separate from statistics."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ..attention_config import AttentionModelConfig
from ..config import get_paths_for
from ..dataset_registry import get_dataset_info
from ..models.dinov2_multitask_extended import create_model
from ..palette_transfer.prototype_palette import build_eval_transform
from ..run_revision_prototypes import sha256
from .core import balanced_indices


class ManifestImages:
    """Use existing label filtering but decode only explicitly requested rows."""

    def __init__(self, info, csv_path, root):
        original = info.dataset_cls(csv_path=str(csv_path), img_root=str(root), transform=None)
        self.df = original.df
        self.names = info.class_names
        column = getattr(original, "filename_col", None)
        if column is None:
            column = "image_path" if "image_path" in self.df else "filename"
        self.paths = [str((Path(root) / str(value)).resolve()) for value in self.df[column]]
        mapping = {name: i for i, name in enumerate(self.names)}
        self.labels = self.df.label_str.map(mapping).to_numpy(dtype=int)
        if len(set(self.paths)) != len(self.paths):
            raise ValueError(f"Duplicate image paths in {csv_path}; fix before image-level evaluation")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            image = image.convert("RGB")
        return image, torch.tensor(int(self.labels[index])), torch.zeros(2)


def resolve_dataset(name, overrides, args):
    info = get_dataset_info(name)
    paths = get_paths_for(name)
    settings = overrides.get(name, {})
    root = Path(settings.get("img_root", paths.img_root))
    train_csv = Path(settings.get("train_csv", paths.train_csv))
    validation_csv = Path(settings.get("validation_csv", paths.test_csv))
    if "eval_csv" in settings:
        if "eval_role" not in settings:
            raise ValueError(f"{name}: an eval_csv override also requires an explicit eval_role")
        evaluation_csv = Path(settings["eval_csv"])
        role = settings["eval_role"]
    elif name == "emoset_new":
        # Never silently fall back to the validation file named test_csv in config.py.
        evaluation_csv = train_csv.parent / "emoset_test_20.csv"
        role = "held_out_test"
    else:
        evaluation_csv = validation_csv
        role = "validation_used_for_selection"
    if role not in {"held_out_test", "validation_used_for_selection"}:
        raise ValueError(f"Invalid evaluation role: {role}")
    for path in (train_csv, validation_csv, evaluation_csv):
        if not path.is_file():
            raise FileNotFoundError(f"{path}. Correct config.py or supply --paths-json; no split fallback is allowed.")
    if not root.is_dir():
        raise NotADirectoryError(root)
    train = ManifestImages(info, train_csv, root)
    validation = ManifestImages(info, validation_csv, root)
    evaluation = ManifestImages(info, evaluation_csv, root)
    if set(train.paths) & set(evaluation.paths):
        raise ValueError(f"{name}: training/evaluation path overlap")
    if set(train.paths) & set(validation.paths):
        raise ValueError(f"{name}: training/validation path overlap")
    if role == "held_out_test" and set(validation.paths) & set(evaluation.paths):
        raise ValueError(f"{name}: claimed held-out data overlap the checkpoint-selection split")
    sample_indices = balanced_indices(evaluation.labels, args.eval_per_class, args.seed, len(info.class_names)) if name in args.datasets else []
    critic_indices = balanced_indices(evaluation.labels, args.critic_per_class, args.seed, len(info.class_names)) if name in args.critic_datasets else []
    train_indices = []
    if name in args.datasets:
        for class_id in range(len(info.class_names)):
            ids = np.flatnonzero(train.labels == class_id)
            if len(ids) < args.train_per_class:
                raise ValueError(f"{name}: fewer than {args.train_per_class} training images for class {class_id}")
            train_indices.extend(ids[:args.train_per_class].tolist())
    check_ids = sorted(set(critic_indices + sample_indices))
    required_paths = [evaluation.paths[i] for i in check_ids]
    if name in args.datasets:
        required_paths += [train.paths[i] for i in train_indices]
    missing = [path for path in required_paths if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"{name}: {len(missing)} required images missing; examples: {missing[:5]}")
    variants = set(args.variants if name in args.critic_datasets else [])
    if name in args.datasets:
        variants.add(args.critic_variant)
    checkpoints = {}
    for variant in sorted(variants):
        entry = settings.get("checkpoints", {}).get(variant, {})
        checkpoint = Path(entry.get("path", args.checkpoint_root / name / variant / "best_model.pt"))
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        checkpoints[variant] = dict(path=str(checkpoint.resolve()), sha256=sha256(checkpoint),
                                    heads=int(entry.get("heads", 8 if variant == "extended" else 4)))
    metadata = dict(dataset=name, class_names=info.class_names, eval_role=role,
                    img_root=str(root.resolve()),
                    manifests={split: dict(path=str(path.resolve()), sha256=sha256(path))
                               for split, path in (("train", train_csv), ("validation", validation_csv), ("evaluation", evaluation_csv))},
                    counts=dict(train=len(train), validation=len(validation), evaluation=len(evaluation)),
                    selected_evaluation_indices=sample_indices, critic_indices=critic_indices,
                    selected_training_indices=sorted(train_indices), checkpoints=checkpoints,
                    split_checks="canonical path disjointness; NOT a near-duplicate/content audit",
                    held_out_status_basis="existing split manifests and recorded training workflow; not inferred from filename alone")
    return dict(info=info, train=train, evaluation=evaluation, metadata=metadata)


def load_critic(checkpoint, args, n_classes):
    state = torch.load(checkpoint["path"], map_location="cpu", weights_only=True)
    classes, features = state["emotion_head.1.weight"].shape
    if classes != n_classes:
        raise ValueError("Checkpoint class count does not match the dataset registry")
    queries = state.get("attention_pooling.queries")
    if queries is None and any(key.startswith("attention_pooling.") for key in state):
        raise ValueError("Only baseline and multi-query checkpoint architectures are supported")
    cfg = replace(AttentionModelConfig(), device=args.device, backbone_name=args.backbone,
                  image_size=args.image_size, num_emotions=n_classes,
                  model_type="baseline" if queries is None else "multi_query",
                  num_queries=1 if queries is None else int(queries.shape[1]),
                  num_attention_heads=checkpoint["heads"], va_dims=int(state["va_head.1.weight"].shape[0]))
    model = create_model(model_type=cfg.model_type, backbone_name=args.backbone, dropout=cfg.dropout,
                         use_cls_plus_patchmean=True, num_queries=cfg.num_queries,
                         num_heads=cfg.num_attention_heads, num_emotions=n_classes, va_dims=cfg.va_dims)
    model.load_state_dict(state, strict=True)
    return model.to(args.device).eval(), cfg


def tensors(images, device, normalise=True):
    array = np.stack(images)
    tensor = torch.from_numpy(array.copy()).permute(0, 3, 1, 2).float().to(device) / 255
    if normalise:
        mean = tensor.new_tensor([.485, .456, .406])[None, :, None, None]
        std = tensor.new_tensor([.229, .224, .225])[None, :, None, None]
        tensor = (tensor - mean) / std
    return tensor


@torch.inference_mode()
def predict(model, images, args):
    result = []
    for start in range(0, len(images), args.batch_size):
        logits, _ = model(tensors(images[start:start + args.batch_size], args.device))
        result.append(logits.float().cpu().numpy())
    logits = np.concatenate(result)
    if not np.isfinite(logits).all():
        raise ValueError("Non-finite critic logits")
    return logits


def read_image(dataset, index, size):
    image, _, _ = dataset[index]
    return np.asarray(build_eval_transform(size)(image)).copy()


class QualityModels:
    """Independent pretrained DINO features and LPIPS; never the emotion critic features."""

    def __init__(self, args):
        self.args = args
        self.dino = self.lpips = None
        if args.quality == "full":
            try:
                import lpips
            except ImportError as error:
                raise RuntimeError("Full quality evaluation requires lpips. Install requirements-revision.txt, or explicitly choose --quality basic (incomplete R2.2 evidence).") from error
            self.lpips = lpips.LPIPS(net="alex").to(args.device).eval()
            self.dino = torch.hub.load("facebookresearch/dinov2", args.backbone).to(args.device).eval()
        self.metadata = dict(mode=args.quality, lpips="alex, pretrained learned LPIPS" if self.lpips else "NOT COMPUTED",
                             semantic="independent pretrained DINOv2 CLS cosine; proxy, not semantic ground truth" if self.dino else "NOT COMPUTED",
                             naturalness="gamut violations and colourfulness are technical proxies, NOT human naturalness ratings")

    @torch.inference_mode()
    def measure(self, source, outputs):
        if self.dino is None:
            return [dict(lpips=None, dino_cosine=None) for _ in outputs]
        source_feature = torch.nn.functional.normalize(self.dino(tensors([source], self.args.device)).float(), dim=-1)
        source_raw = tensors([source], self.args.device, normalise=False) * 2 - 1
        results = []
        for start in range(0, len(outputs), self.args.batch_size):
            batch = outputs[start:start + self.args.batch_size]
            features = torch.nn.functional.normalize(self.dino(tensors(batch, self.args.device)).float(), dim=-1)
            similarities = (features * source_feature).sum(-1).cpu().numpy()
            distances = self.lpips(source_raw.expand(len(batch), -1, -1, -1),
                                   tensors(batch, self.args.device, normalise=False) * 2 - 1).flatten().cpu().numpy()
            if not np.isfinite(similarities).all() or not np.isfinite(distances).all():
                raise ValueError("Non-finite quality-model output")
            results.extend(dict(lpips=float(distance), dino_cosine=float(similarity))
                           for distance, similarity in zip(distances, similarities))
        return results
