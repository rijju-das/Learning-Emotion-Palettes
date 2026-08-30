import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from sklearn.cluster import KMeans
from skimage.color import rgb2lab, lab2rgb
from torchvision import transforms

from ..attention_config import AttentionModelConfig
from ..config import get_paths, get_paths_for, get_output_dir
from ..dataset_registry import get_dataset_info
from ..models.dinov2_multitask_extended import create_model
from ..superpixel_extractor import SuperpixelPaletteExtractor

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class PrototypePalette:
    centers_lab: np.ndarray
    weights: np.ndarray
    cov_diag: np.ndarray


def build_eval_transform(image_size: int):
    return transforms.Compose([
        transforms.Resize(image_size + 32),
        transforms.CenterCrop(image_size),
    ])


def build_tensor_transform():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def load_model(cfg: AttentionModelConfig, checkpoint_path: str | Path):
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
    model.load_state_dict(torch.load(checkpoint_path, map_location=cfg.device))
    model = model.to(cfg.device)
    model.eval()
    return model


def eval_emotion_logit(model, device, tensor: torch.Tensor, target_class: int) -> float:
    with torch.no_grad():
        logits, _ = model(tensor.to(device))
    return float(logits[0, target_class].item())


def compute_region_drops(
    model,
    device,
    rgb01: np.ndarray,
    lab: np.ndarray,
    segments: np.ndarray,
    target_class: int,
    tensor_tf,
) -> tuple[list[float], list[float]]:
    base_tensor = tensor_tf(Image.fromarray((rgb01 * 255).astype(np.uint8))).unsqueeze(0)
    baseline_score = eval_emotion_logit(model, device, base_tensor, target_class)

    unique_ids = np.unique(segments)
    total_pixels = segments.size
    drops = []
    areas = []

    for seg_id in unique_ids:
        mask = segments == seg_id
        areas.append(float(mask.sum() / total_pixels))

        lab_masked = lab.copy()
        lab_masked[mask, 1] = 0
        lab_masked[mask, 2] = 0
        rgb_masked = np.clip(lab2rgb(lab_masked), 0, 1)

        masked_tensor = tensor_tf(Image.fromarray((rgb_masked * 255).astype(np.uint8))).unsqueeze(0)
        masked_score = eval_emotion_logit(model, device, masked_tensor, target_class)
        drops.append(baseline_score - masked_score)

    return drops, areas


def collect_lab_samples(
    lab: np.ndarray,
    segments: np.ndarray,
    top_ids: list[int],
    max_pixels: int,
    rng: np.random.Generator,
) -> np.ndarray:
    mask = np.isin(segments, top_ids)
    samples = lab[mask].reshape(-1, 3)
    if samples.shape[0] > max_pixels:
        idx = rng.choice(samples.shape[0], size=max_pixels, replace=False)
        samples = samples[idx]
    return samples


def collect_weighted_lab_samples(
    lab: np.ndarray,
    segments: np.ndarray,
    seg_ids: np.ndarray,
    seg_weights: np.ndarray,
    max_pixels: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    total_weight = float(seg_weights.sum())
    if total_weight <= 0 or max_pixels <= 0:
        return np.empty((0, 3), dtype=lab.dtype), np.empty((0,), dtype=np.float32)

    raw_counts = seg_weights / total_weight * max_pixels
    counts = np.floor(raw_counts).astype(int)
    remainder = max_pixels - int(counts.sum())
    if remainder > 0:
        frac = raw_counts - counts
        order = np.argsort(-frac)
        for idx in order[:remainder]:
            counts[idx] += 1

    samples_list = []
    weights_list = []
    for seg_id, seg_weight, count in zip(seg_ids, seg_weights, counts):
        if count <= 0:
            continue
        mask = segments == seg_id
        pixels = lab[mask].reshape(-1, 3)
        if pixels.shape[0] == 0:
            continue
        if count > pixels.shape[0]:
            count = pixels.shape[0]
        idx = rng.choice(pixels.shape[0], size=count, replace=False)
        samples_list.append(pixels[idx])
        # Assign equal share of seg_weight to each sampled pixel
        weights_list.append(np.full(count, seg_weight / max(1, count), dtype=np.float32))

    if not samples_list:
        return np.empty((0, 3), dtype=lab.dtype), np.empty((0,), dtype=np.float32)
    return np.vstack(samples_list), np.concatenate(weights_list)



def build_prototypes(
    model,
    cfg: AttentionModelConfig,
    dataset_name: str,
    split: str,
    output_path: Path,
    n_segments: int,
    n_clusters: int,
    compactness: float,
    topk_regions: int,
    palette_k: int,
    max_images_per_class: int,
    max_pixels_per_class: int,
    seed: int,
):
    info = get_dataset_info(dataset_name)
    paths = get_paths_for(dataset_name)
    csv_path = paths.train_csv if split == "train" else paths.test_csv

    eval_tf = build_eval_transform(cfg.image_size)
    tensor_tf = build_tensor_transform()

    dataset = info.dataset_cls(
        csv_path=str(csv_path),
        img_root=str(paths.img_root),
        transform=None,
        use_scaled_va=True,
    )

    extractor = SuperpixelPaletteExtractor(
        n_segments=n_segments,
        n_clusters=n_clusters,
        compactness=compactness,
    )

    rng = np.random.default_rng(seed)
    class_names = info.class_names
    class_samples: dict[int, list[np.ndarray]] = {i: [] for i in range(len(class_names))}
    class_counts: dict[int, int] = {i: 0 for i in range(len(class_names))}

    for idx in range(len(dataset)):
        img, y, _ = dataset[idx]
        y = int(y.item())
        if class_counts[y] >= max_images_per_class:
            continue

        img_proc = eval_tf(img)
        rgb01 = np.asarray(img_proc).astype(np.float32) / 255.0
        lab = rgb2lab(rgb01)
        rgb_tensor = torch.from_numpy(rgb01.transpose(2, 0, 1)).float()
        _, _, _, _, segments, _ = extractor.extract_palette(rgb_tensor)

        drops, areas = compute_region_drops(
            model,
            cfg.device,
            rgb01,
            lab,
            segments,
            target_class=y,
            tensor_tf=tensor_tf,
        )

        unique_ids = np.unique(segments)
        drops_arr = np.asarray(drops)
        areas_arr = np.asarray(areas)
        positive_mask = drops_arr > 0
        if positive_mask.any():
            pos_ids = unique_ids[positive_mask]
            pos_weights = drops_arr[positive_mask] * areas_arr[positive_mask]
            top_ids = [int(x) for x in pos_ids]
        else:
            top_ids = []

        if top_ids:
            top_mask = np.isin(unique_ids, top_ids)
            seg_ids = unique_ids[top_mask]
            seg_weights = drops_arr[top_mask] * areas_arr[top_mask]
            samples = collect_weighted_lab_samples(
                lab,
                segments,
                seg_ids=seg_ids,
                seg_weights=seg_weights,
                max_pixels=max_pixels_per_class,
                rng=rng,
            )
        else:
            samples = np.empty((0, 3), dtype=lab.dtype)
        if samples.size > 0:
            class_samples[y].append(samples)
            class_counts[y] += 1

    palettes = {}
    for class_id, name in enumerate(class_names):
        if len(class_samples[class_id]) == 0:
            continue
        samples = np.vstack(class_samples[class_id])
        if samples.shape[0] > max_pixels_per_class:
            idx = rng.choice(samples.shape[0], size=max_pixels_per_class, replace=False)
            samples = samples[idx]

        k = min(palette_k, samples.shape[0])
        kmeans = KMeans(n_clusters=k, random_state=seed, n_init=10)
        labels = kmeans.fit_predict(samples)
        centers = kmeans.cluster_centers_

        weights = np.zeros(k, dtype=np.float32)
        cov_diag = np.zeros((k, 3), dtype=np.float32)
        for i in range(k):
            cluster_samples = samples[labels == i]
            if cluster_samples.shape[0] == 0:
                continue
            weights[i] = float(cluster_samples.shape[0]) / float(samples.shape[0])
            cov = np.var(cluster_samples, axis=0)
            cov_diag[i] = cov

        palettes[name] = PrototypePalette(
            centers_lab=centers.astype(np.float32),
            weights=weights.astype(np.float32),
            cov_diag=cov_diag.astype(np.float32),
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    npz_data = {
        "class_names": np.array(class_names, dtype=object),
        "dataset_name": dataset_name,
    }
    for name, palette in palettes.items():
        npz_data[f"{name}_centers"] = palette.centers_lab
        npz_data[f"{name}_weights"] = palette.weights
        npz_data[f"{name}_cov_diag"] = palette.cov_diag

    np.savez(output_path, **npz_data)
    meta = {
        "dataset_name": dataset_name,
        "split": split,
        "n_segments": n_segments,
        "n_clusters": n_clusters,
        "compactness": compactness,
        "topk_regions": topk_regions,
        "palette_k": palette_k,
        "max_images_per_class": max_images_per_class,
        "max_pixels_per_class": max_pixels_per_class,
        "seed": seed,
    }
    with open(output_path.with_suffix(".json"), "w") as f:
        json.dump(meta, f, indent=2)


def load_prototypes(path: Path) -> dict[str, PrototypePalette]:
    data = np.load(path, allow_pickle=True)
    class_names = [str(x) for x in data["class_names"]]
    palettes = {}
    for name in class_names:
        centers_key = f"{name}_centers"
        weights_key = f"{name}_weights"
        cov_key = f"{name}_cov_diag"
        if centers_key not in data:
            continue
        palettes[name] = PrototypePalette(
            centers_lab=data[centers_key],
            weights=data[weights_key],
            cov_diag=data[cov_key],
        )
    return palettes


def transfer_image(
    rgb01: np.ndarray,
    segments: np.ndarray,
    palette: PrototypePalette,
    ab_strength: float,
    chroma_scale: float,
) -> np.ndarray:
    lab = rgb2lab(rgb01)
    out = lab.copy()

    centers_ab = palette.centers_lab[:, 1:3]
    for seg_id in np.unique(segments):
        mask = segments == seg_id
        region_lab = lab[mask]
        if region_lab.shape[0] == 0:
            continue
        region_ab = region_lab[:, 1:3].mean(axis=0)
        dists = np.linalg.norm(centers_ab - region_ab, axis=1)
        target_idx = int(np.argmin(dists))
        target_ab = centers_ab[target_idx]

        new_ab = (1.0 - ab_strength) * region_lab[:, 1:3] + ab_strength * target_ab

        if chroma_scale != 1.0:
            src_chroma = np.sqrt(region_lab[:, 1] ** 2 + region_lab[:, 2] ** 2) + 1e-6
            tgt_chroma = np.sqrt(target_ab[0] ** 2 + target_ab[1] ** 2) + 1e-6
            scale = (tgt_chroma / src_chroma) * chroma_scale
            new_ab = new_ab * scale[:, None]

        out_region = out[mask]
        out_region[:, 1:3] = new_ab
        out[mask] = out_region

    rgb_out = np.clip(lab2rgb(out), 0, 1)
    return rgb_out


def save_transfer_preview(output_dir: Path, rgb01: np.ndarray, posterized: np.ndarray, rgb_out: np.ndarray):
    images = [
        Image.fromarray((rgb01 * 255).astype(np.uint8)),
        Image.fromarray((posterized * 255).astype(np.uint8)),
        Image.fromarray((rgb_out * 255).astype(np.uint8)),
    ]
    w, h = images[0].size
    preview = Image.new("RGB", (w * 3, h))
    preview.paste(images[0], (0, 0))
    preview.paste(images[1], (w, 0))
    preview.paste(images[2], (w * 2, 0))
    preview.save(output_dir / "transfer_preview.png")


def save_multi_target_preview(output_dir: Path, rgb_out_list: list[np.ndarray], labels: list[str]):
    if not rgb_out_list:
        return
    images = [Image.fromarray((rgb * 255).astype(np.uint8)) for rgb in rgb_out_list]
    w, h = images[0].size
    
    # Create canvas with space for text labels below
    text_height = 40
    preview = Image.new("RGB", (w * len(images), h + text_height), color=(255, 255, 255))
    
    # Paste images
    for idx, im in enumerate(images):
        preview.paste(im, (w * idx, 0))
    
    # Draw text labels below each image
    draw = ImageDraw.Draw(preview)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    except (OSError, IOError):
        font = ImageFont.load_default()
    
    for idx, label in enumerate(labels):
        x = w * idx + w // 2
        y = h + text_height // 2
        # Draw text with center alignment
        draw.text((x, y), label, fill=(0, 0, 0), font=font, anchor="mm")
    
    preview.save(output_dir / "transfer_preview_all.png")


def run_transfer(
    cfg: AttentionModelConfig,
    model,
    image_path: Path,
    prototype_path: Path,
    target_emotion: str,
    output_dir: Path,
    n_segments: int,
    n_clusters: int,
    compactness: float,
    ab_strength: float,
    chroma_scale: float,
):
    output_dir.mkdir(parents=True, exist_ok=True)

    palettes = load_prototypes(prototype_path)
    if target_emotion not in palettes:
        raise ValueError(f"Target emotion '{target_emotion}' not found in prototypes.")

    img = Image.open(image_path).convert("RGB")
    pre_tf = build_eval_transform(cfg.image_size)
    img_proc = pre_tf(img)
    rgb01 = np.asarray(img_proc).astype(np.float32) / 255.0

    extractor = SuperpixelPaletteExtractor(
        n_segments=n_segments,
        n_clusters=n_clusters,
        compactness=compactness,
    )
    rgb_tensor = torch.from_numpy(rgb01.transpose(2, 0, 1)).float()
    _, _, _, _, segments, posterized = extractor.extract_palette(rgb_tensor)

    rgb_out = transfer_image(
        rgb01,
        segments,
        palette=palettes[target_emotion],
        ab_strength=ab_strength,
        chroma_scale=chroma_scale,
    )

    Image.fromarray((rgb01 * 255).astype(np.uint8)).save(output_dir / "original.png")
    Image.fromarray((rgb_out * 255).astype(np.uint8)).save(output_dir / "transferred.png")
    save_transfer_preview(output_dir, rgb01, posterized, rgb_out)

    tensor_tf = build_tensor_transform()
    base_tensor = tensor_tf(Image.fromarray((rgb01 * 255).astype(np.uint8))).unsqueeze(0)
    out_tensor = tensor_tf(Image.fromarray((rgb_out * 255).astype(np.uint8))).unsqueeze(0)

    with torch.no_grad():
        base_logits, _ = model(base_tensor.to(cfg.device))
        out_logits, _ = model(out_tensor.to(cfg.device))

    base_pred = int(base_logits.argmax(dim=1).item())
    out_pred = int(out_logits.argmax(dim=1).item())

    report = {
        "target_emotion": target_emotion,
        "base_pred": base_pred,
        "out_pred": out_pred,
        "base_target_logit": float(base_logits[0, base_pred].item()),
        "out_target_logit": float(out_logits[0, out_pred].item()),
    }
    with open(output_dir / "transfer_report.json", "w") as f:
        json.dump(report, f, indent=2)


def run_transfer_multi_preview(
    cfg: AttentionModelConfig,
    image_path: Path,
    prototype_path: Path,
    target_emotions: list[str],
    output_dir: Path,
    n_segments: int,
    n_clusters: int,
    compactness: float,
    ab_strength: float,
    chroma_scale: float,
):
    output_dir.mkdir(parents=True, exist_ok=True)

    palettes = load_prototypes(prototype_path)
    available = sorted(palettes.keys())
    img = Image.open(image_path).convert("RGB")
    pre_tf = build_eval_transform(cfg.image_size)
    img_proc = pre_tf(img)
    rgb01 = np.asarray(img_proc).astype(np.float32) / 255.0

    extractor = SuperpixelPaletteExtractor(
        n_segments=n_segments,
        n_clusters=n_clusters,
        compactness=compactness,
    )
    rgb_tensor = torch.from_numpy(rgb01.transpose(2, 0, 1)).float()
    _, _, _, _, segments, _ = extractor.extract_palette(rgb_tensor)

    rgb_out_list = []
    labels = []
    missing = []
    for target_emotion in target_emotions:
        if target_emotion not in palettes:
            missing.append(target_emotion)
            continue
        rgb_out = transfer_image(
            rgb01,
            segments,
            palette=palettes[target_emotion],
            ab_strength=ab_strength,
            chroma_scale=chroma_scale,
        )
        rgb_out_list.append(rgb_out)
        labels.append(target_emotion)
    if missing:
        print("Missing target emotions for preview:", missing)
    if not rgb_out_list:
        raise ValueError(
            "No preview images generated: none of the requested target emotions were found in the prototype file.\n"
            f"Requested: {target_emotions}\n"
            f"Missing: {missing}\n"
            f"Available in prototypes: {available}\n"
            "Hint: make sure you are using a prototype file built for the same dataset/classes you are transferring."
        )

    save_multi_target_preview(output_dir, rgb_out_list, labels)


__all__ = [
    "PrototypePalette",
    "build_eval_transform",
    "build_tensor_transform",
    "load_model",
    "eval_emotion_logit",
    "compute_region_drops",
    "collect_lab_samples",
    "build_prototypes",
    "load_prototypes",
    "transfer_image",
    "save_transfer_preview",
    "save_multi_target_preview",
    "run_transfer",
    "run_transfer_multi_preview",
]