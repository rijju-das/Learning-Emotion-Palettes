
"""
Emotion-aware palette transfer using color importance analysis.

"""
from dataclasses import dataclass
import warnings
import numpy as np
import torch
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from skimage.color import rgb2lab, lab2rgb
from torchvision import transforms
from ..superpixel_extractor import SuperpixelPaletteExtractor
from ..attention_config import AttentionModelConfig
from ..models.dinov2_multitask_extended import create_model

@dataclass
class PrototypePalette:
    centers_lab: np.ndarray
    weights: np.ndarray
    cov_diag: np.ndarray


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

def build_eval_transform(image_size: int):
    return transforms.Compose([
        transforms.Resize(image_size + 32),
        transforms.CenterCrop(image_size),
    ])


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


def transfer_image(
    rgb01: np.ndarray,
    segments: np.ndarray,
    palette,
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
    rgb_out = _lab_to_rgb_safe(out)
    return rgb_out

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




def save_multi_target_preview(output_dir: Path, rgb_out_list: list[np.ndarray], labels: list[str]):
    if not rgb_out_list:
        return
    images = [Image.fromarray((rgb * 255).astype(np.uint8)) for rgb in rgb_out_list]
    w, h = images[0].size
    text_height = 40
    preview = Image.new("RGB", (w * len(images), h + text_height), color=(255, 255, 255))
    for idx, im in enumerate(images):
        preview.paste(im, (w * idx, 0))
    draw = ImageDraw.Draw(preview)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    except (OSError, IOError):
        font = ImageFont.load_default()
    for idx, label in enumerate(labels):
        x = w * idx + w // 2
        y = h + text_height // 2
        draw.text((x, y), label, fill=(0, 0, 0), font=font, anchor="mm")
    preview.save(output_dir / "transfer_preview_all.png")

def run_transfer_multi_preview(
    cfg,
    image_path,
    prototype_path,
    target_emotions,
    output_dir,
    n_segments,
    n_clusters,
    compactness,
    ab_strength,
    chroma_scale,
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
