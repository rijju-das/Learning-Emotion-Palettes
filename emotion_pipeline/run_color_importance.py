import argparse
from pathlib import Path

import numpy as np
import torch
from torchvision import transforms
import torchvision.transforms.functional as TF
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin
from skimage.color import rgb2lab, lab2rgb
from skimage.segmentation import slic
from skimage.color import rgb2hsv
from skimage import filters
from skimage.filters import threshold_otsu
from skimage.feature import canny
from scipy import ndimage
from sklearn.cluster import AgglomerativeClustering
import matplotlib.pyplot as plt

from .config import get_paths, get_output_dir, get_checkpoint_dir, EMOTION_LABELS
from .attention_config import AttentionModelConfig
from .models.dinov2_multitask_extended import create_model
from .superpixel_extractor import SuperpixelPaletteExtractor

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_emotion_name(target_class: int) -> str:
    """Map emotion class index to name using dataset configuration."""
    return EMOTION_LABELS.get(target_class, f"Class_{target_class}")


def get_emotion_index(emotion: str) -> int:
    """Map emotion name to class index using dataset configuration."""
    if not emotion:
        raise ValueError("Emotion name must be a non-empty string.")
    normalized = emotion.strip().lower()
    name_to_idx = {name.lower(): idx for idx, name in EMOTION_LABELS.items()}
    if normalized not in name_to_idx:
        valid = ", ".join(EMOTION_LABELS[idx] for idx in sorted(EMOTION_LABELS))
        raise ValueError(f"Unknown emotion '{emotion}'. Valid options: {valid}")
    return int(name_to_idx[normalized])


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


def compute_palette_kmeans(lab: np.ndarray, k: int, seed: int, sample_size: int):
    h, w, _ = lab.shape
    lab_flat = lab.reshape(-1, 3)
    n = lab_flat.shape[0]
    sample_size = min(sample_size, n)
    rng = np.random.default_rng(seed)
    sample_idx = rng.choice(n, size=sample_size, replace=False)
    sample = lab_flat[sample_idx]

    kmeans = KMeans(n_clusters=k, random_state=seed, n_init=10)
    kmeans.fit(sample)
    centers = kmeans.cluster_centers_

    labels = pairwise_distances_argmin(lab_flat, centers)
    labels = labels.reshape(h, w)
    return labels, centers


def make_baseline_rgb(rgb: np.ndarray, lab: np.ndarray, mode: str):
    if mode == "mean_rgb":
        return rgb.mean(axis=(0, 1))
    if mode == "gray":
        return np.array([0.5, 0.5, 0.5], dtype=np.float32)
    if mode == "lab_mean":
        lab_mean = lab.reshape(-1, 3).mean(axis=0)
        rgb_mean = lab2rgb(lab_mean.reshape(1, 1, 3)).reshape(3)
        return np.clip(rgb_mean, 0, 1)
    if mode == "lab_chroma":
        return None
    raise ValueError("baseline must be 'mean_rgb', 'gray', 'lab_mean', or 'lab_chroma'")


def evaluate_model(model, device, tensor: torch.Tensor, head: str, target_class: int | None, va_index: int | None):
    with torch.no_grad():
        logits, va = model(tensor.to(device))
    if head == "emotion":
        if target_class is None:
            target_class = int(logits.argmax(dim=1).item())
        score = float(logits[0, target_class].item())
        return score, target_class
    idx = 0 if va_index is None else int(va_index)
    score = float(va[0, idx].item())
    return score, idx


def save_palette_figure(
    output_dir: Path,
    palette_rgb: np.ndarray,
    drops: list[float],
    title: str,
    proportions: list[float],
):
    """Create comprehensive palette importance visualization with actual colors (up to 10 colors)."""
    k = palette_rgb.shape[0]
    
    # Limit to 10 colors max for readability, but keep all for analysis
    display_k = min(k, 10)
    if k > 10:
        # Keep top 10 by impact if more than 10 colors
        top_indices = np.argsort(-np.abs(drops))[:10]
        display_drops = [drops[i] for i in top_indices]
        display_colors = [palette_rgb[i] for i in top_indices]
        display_proportions = [proportions[i] for i in top_indices]
        display_palette_idx = list(top_indices)
    else:
        display_drops = drops
        display_colors = palette_rgb
        display_proportions = proportions
        display_palette_idx = list(range(k))
    
    # Create figure with 1 subplot - bars sorted by impact magnitude
    fig_height = max(10, 6 + display_k * 0.4)
    fig = plt.figure(figsize=(14, fig_height))
    ax_sorted = fig.add_subplot(111)
    sorted_indices = np.argsort(-np.abs(display_drops))
    sorted_drops = [display_drops[i] for i in sorted_indices]
    sorted_colors = [display_colors[i] for i in sorted_indices]
    sorted_palette_idx = [display_palette_idx[i] for i in sorted_indices]
    sorted_labels = [f"Color #{sorted_palette_idx[i]}\n({display_proportions[sorted_indices[i]]*100:.1f}% area)" 
                    for i in range(display_k)]
    
    y_pos_sorted = np.arange(display_k)
    bars_sorted = ax_sorted.barh(y_pos_sorted, sorted_drops, color=sorted_colors, 
                                 edgecolor='black', linewidth=1.5)
    ax_sorted.set_yticks(y_pos_sorted)
    ax_sorted.set_yticklabels(sorted_labels, fontsize=10)
    ax_sorted.set_xlabel("Drop (Impact)", fontsize=13, fontweight='bold')
    ax_sorted.set_title("Colors Ranked by Impact (Most influential at top)\n(Bars show actual extracted colors)", 
                        fontsize=13, fontweight='bold')
    ax_sorted.axvline(0, color='black', linestyle='-', linewidth=2)
    ax_sorted.grid(axis='x', alpha=0.3)
    
    # Add value labels on sorted bars with proper spacing
    for i, (bar, drop) in enumerate(zip(bars_sorted, sorted_drops)):
        width = bar.get_width()
        label_x = width + (0.002 if width > 0 else -0.002)
        ha = 'left' if width > 0 else 'right'
        ax_sorted.text(label_x, bar.get_y() + bar.get_height()/2.,
                      f'{drop:+.4f}', ha=ha, va='center', fontsize=9, fontweight='bold')
    
    # Expand xlim to accommodate labels without overlap
    current_xlim = ax_sorted.get_xlim()
    ax_sorted.set_xlim(current_xlim[0] - abs(current_xlim[0])*0.15, current_xlim[1] + abs(current_xlim[1])*0.15)
    
    fig.suptitle(title, fontsize=15, fontweight='bold', y=0.995)
    
    path = output_dir / "palette_importance.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_palette_swatches(
    output_dir: Path,
    palette_rgb: np.ndarray,
    drops: list[float],
    proportions: list[float],
):
    """Create color palette swatch visualization with detailed info."""
    k = palette_rgb.shape[0]
    
    # Limit to 10 colors max for readability
    display_k = min(k, 10)
    if k > 10:
        # Keep top 10 by impact if more than 10 colors
        top_indices = np.argsort(-np.abs(drops))[:10]
        display_drops = [drops[i] for i in top_indices]
        display_colors = [palette_rgb[i] for i in top_indices]
        display_proportions = [proportions[i] for i in top_indices]
        display_palette_idx = list(top_indices)
    else:
        display_drops = drops
        display_colors = palette_rgb
        display_proportions = proportions
        display_palette_idx = list(range(k))
    
    # Create figure with color palette swatches
    fig = plt.figure(figsize=(14, 6))
    ax_palette = fig.add_subplot(111)
    
    # Sort by drop for consistent display
    sorted_indices = np.argsort(-np.abs(display_drops))
    sorted_drops = [display_drops[i] for i in sorted_indices]
    sorted_colors = [display_colors[i] for i in sorted_indices]
    sorted_palette_idx = [display_palette_idx[i] for i in sorted_indices]
    
    for idx, i in enumerate(sorted_indices):
        orig_idx = sorted_palette_idx[idx]
        color = sorted_colors[idx]
        drop = sorted_drops[idx]
        area = display_proportions[i]
        
        # Draw larger color swatch with better spacing
        rect_height = 2.5
        rect_width = 1.1
        x_start = idx * 1.15
        
        ax_palette.add_patch(plt.Rectangle((x_start, 0), rect_width, rect_height, 
                                           facecolor=color, edgecolor='black', linewidth=2.5))
        
        # Add text info below swatch with better spacing
        ax_palette.text(x_start + rect_width/2, -0.2, f"#{orig_idx}", 
                       ha='center', va='top', fontsize=12, fontweight='bold')
        ax_palette.text(x_start + rect_width/2, -0.6, f"drop={drop:+.4f}", 
                       ha='center', va='top', fontsize=10, fontweight='bold')
        ax_palette.text(x_start + rect_width/2, -1.0, f"area={area*100:.1f}%", 
                       ha='center', va='top', fontsize=10, fontweight='bold')
    
    ax_palette.set_xlim(-1, display_k * 1.15 + 0.5)
    ax_palette.set_ylim(-1.5, rect_height + 0.5)
    ax_palette.set_title(f"Extracted Color Palette (Top {display_k} by Impact)\n" +
                         "Positive drop = color supports emotion | Negative drop = color suppresses emotion",
                         fontsize=13, fontweight='bold', pad=20)
    ax_palette.axis('off')
    
    path = output_dir / "palette_swatches.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_drop_bar(output_dir: Path, drops: list[float], palette_rgb: np.ndarray):
    """Bar chart showing drops with actual palette colors (up to 10 colors)."""
    k = len(drops)
    
    # Limit to 10 colors max for readability
    display_k = min(k, 10)
    if k > 10:
        # Keep top 10 by impact if more than 10 colors
        top_indices = np.argsort(-np.abs(drops))[:10]
        display_drops = [drops[i] for i in top_indices]
        display_colors = [palette_rgb[i] for i in top_indices]
        display_palette_idx = list(top_indices)
    else:
        display_drops = drops
        display_colors = palette_rgb
        display_palette_idx = list(range(k))
    
    # Create larger figure to accommodate up to 10 colors
    fig_width = max(12, 6 + display_k * 0.8)
    fig, ax = plt.subplots(figsize=(fig_width, 6))
    
    y_pos = np.arange(display_k)
    bars = ax.barh(y_pos, display_drops, color=display_colors, edgecolor='black', linewidth=1.5)
    
    ax.axvline(0, color='red', linestyle='--', linewidth=2, alpha=0.7)
    ax.set_xlabel("Drop (baseline - masked)", fontsize=13, fontweight='bold')
    ax.set_ylabel("Palette Color Index", fontsize=13, fontweight='bold')
    ax.set_title("Color Impact by Palette Index\n(Bars show actual extracted colors)", 
                 fontsize=14, fontweight='bold')
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"#{display_palette_idx[i]}" for i in range(display_k)], fontsize=11)
    ax.grid(axis='x', alpha=0.3)
    
    # Add value labels on bars with proper spacing
    for bar, drop in zip(bars, display_drops):
        width = bar.get_width()
        label_x = width + (0.012 if width > 0 else -0.012)
        ha = 'left' if width > 0 else 'right'
        ax.text(label_x, bar.get_y() + bar.get_height()/2.,
               f'{drop:+.4f}', ha=ha, va='center', fontsize=9, fontweight='bold')
    
    # Expand xlim to accommodate labels without overlap
    current_xlim = ax.get_xlim()
    ax.set_xlim(current_xlim[0] - abs(current_xlim[0])*0.15, current_xlim[1] + abs(current_xlim[1])*0.15)
    
    fig.tight_layout()
    path = output_dir / "color_drop_bar.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_masks_grid(
    output_dir: Path,
    rgb: np.ndarray,
    labels: np.ndarray,
    palette_rgb: np.ndarray,
    drops: list[float],
    baseline_rgb: np.ndarray,
):
    k = palette_rgb.shape[0]
    cols = min(5, k)
    rows = (k + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.2 * rows))
    axes = np.array(axes).reshape(-1)

    for i in range(k):
        ax = axes[i]
        mask = labels == i
        masked = rgb.copy()
        masked[mask] = baseline_rgb
        ax.imshow(masked)
        ax.set_title(f"i={i} drop={drops[i]:+.3f}")
        ax.axis("off")

    for j in range(k, len(axes)):
        axes[j].axis("off")

    fig.tight_layout()
    path = output_dir / "palette_masks.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_color_causality_checks(model, device, img: Image.Image, image_size: int, head: str, target_class: int | None, va_index: int | None, output_dir: Path):
    """Comprehensive color dimension analysis: chroma, luminance, and hue."""
    pre_tf = build_eval_transform(image_size)
    tensor_tf = build_tensor_transform()

    img_proc = pre_tf(img)
    rgb = np.asarray(img_proc).astype(np.float32) / 255.0
    lab = rgb2lab(rgb)
    hsv = rgb2hsv(rgb)

    variants = {}
    variants["original"] = img_proc
    
    # === CHROMA (color saturation) tests ===
    # Remove all chroma (a=b=0), keep lightness - tests if "having color" matters
    lab_no_chroma = lab.copy()
    lab_no_chroma[..., 1] = 0  # a = 0
    lab_no_chroma[..., 2] = 0  # b = 0
    rgb_no_chroma = np.clip(lab2rgb(lab_no_chroma), 0, 1)
    variants["no_chroma_L_only"] = Image.fromarray((rgb_no_chroma * 255).astype(np.uint8))
    
    # Reduce chroma by 50% - tests sensitivity to saturation level
    lab_half_chroma = lab.copy()
    lab_half_chroma[..., 1] *= 0.5
    lab_half_chroma[..., 2] *= 0.5
    rgb_half_chroma = np.clip(lab2rgb(lab_half_chroma), 0, 1)
    variants["half_chroma"] = Image.fromarray((rgb_half_chroma * 255).astype(np.uint8))
    
    # Boost chroma by 150% - tests saturation boost impact
    lab_boost_chroma = lab.copy()
    lab_boost_chroma[..., 1] *= 1.5
    lab_boost_chroma[..., 2] *= 1.5
    rgb_boost_chroma = np.clip(lab2rgb(lab_boost_chroma), 0, 1)
    variants["boost_chroma"] = Image.fromarray((rgb_boost_chroma * 255).astype(np.uint8))
    
    # === LUMINANCE (brightness) tests ===
    # Flatten luminance to mean, keep chroma - tests if "being bright/dark" matters
    mean_L = lab[..., 0].mean()
    lab_flat_L = lab.copy()
    lab_flat_L[..., 0] = mean_L
    rgb_flat_L = np.clip(lab2rgb(lab_flat_L), 0, 1)
    variants["flat_luminance_ab_only"] = Image.fromarray((rgb_flat_L * 255).astype(np.uint8))
    
    # Reduce luminance contrast (compress L range)
    L_min, L_max = lab[..., 0].min(), lab[..., 0].max()
    lab_compress_L = lab.copy()
    if L_max > L_min:
        lab_compress_L[..., 0] = mean_L + (lab[..., 0] - mean_L) * 0.3
    rgb_compress_L = np.clip(lab2rgb(lab_compress_L), 0, 1)
    variants["compress_luminance"] = Image.fromarray((rgb_compress_L * 255).astype(np.uint8))
    
    # Invert luminance (dark->bright, bright->dark), keep chroma
    lab_invert_L = lab.copy()
    lab_invert_L[..., 0] = 100 - lab[..., 0]
    rgb_invert_L = np.clip(lab2rgb(lab_invert_L), 0, 1)
    variants["invert_luminance"] = Image.fromarray((rgb_invert_L * 255).astype(np.uint8))
    
    # === HUE (which color) tests ===
    # Rotate hue by 30 degrees - tests if "which color" matters
    variants["hue_shift_30deg"] = TF.adjust_hue(img_proc, 30/360)
    
    # Rotate hue by 60 degrees
    variants["hue_shift_60deg"] = TF.adjust_hue(img_proc, 60/360)
    
    # Rotate hue by 180 degrees (complementary colors)
    variants["hue_shift_180deg"] = TF.adjust_hue(img_proc, 0.5)
    
    # === Combined tests ===
    variants["grayscale"] = TF.to_grayscale(img_proc, num_output_channels=3)

    results = []
    for name, im in variants.items():
        tensor = tensor_tf(im).unsqueeze(0)
        score, target_or_idx = evaluate_model(model, device, tensor, head, target_class, va_index)
        results.append((name, score, target_or_idx))

    # Save text results
    with open(output_dir / "color_causality.txt", "w") as f:
        f.write("=" * 70 + "\n")
        f.write("COLOR DIMENSION ANALYSIS\n")
        f.write("=" * 70 + "\n\n")
        
        original_score = results[0][1]
        target_or_idx = results[0][2]
        if head == "emotion":
            emotion_name = get_emotion_name(target_or_idx)
            f.write(f"Original: score={original_score:.4f} emotion={emotion_name}\n\n")
        else:
            f.write(f"Original: score={original_score:.4f} va_index={target_or_idx}\n\n")
        
        f.write("--- CHROMA (having color) ---\n")
        for name, score, target_or_idx in results:
            if "chroma" in name.lower() or name == "no_chroma_L_only":
                drop = original_score - score
                f.write(f"{name:30s}: score={score:.4f} drop={drop:+.4f}\n")
        
        f.write("\n--- LUMINANCE (bright/dark) ---\n")
        for name, score, target_or_idx in results:
            if "luminance" in name.lower():
                drop = original_score - score
                f.write(f"{name:30s}: score={score:.4f} drop={drop:+.4f}\n")
        
        f.write("\n--- HUE (which color) ---\n")
        for name, score, target_or_idx in results:
            if "hue" in name.lower():
                drop = original_score - score
                f.write(f"{name:30s}: score={score:.4f} drop={drop:+.4f}\n")
        
        f.write("\n--- OTHER ---\n")
        for name, score, target_or_idx in results:
            if name not in ["original"] and "chroma" not in name.lower() and "luminance" not in name.lower() and "hue" not in name.lower():
                drop = original_score - score
                f.write(f"{name:30s}: score={score:.4f} drop={drop:+.4f}\n")
    
    # Save visual comparison (skip original image)
    variants_to_show = [(name, im, score) for (name, im), (_, score, _) in zip(variants.items(), results) if name != "original"]
    n_variants = len(variants_to_show)
    cols = 5
    rows = 2
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    axes = np.array(axes).reshape(-1)
    
    for idx, (name, im, score) in enumerate(variants_to_show):
        ax = axes[idx]
        ax.imshow(np.asarray(im))
        drop = original_score - score
        ax.set_title(f"{name}\nscore={score:.3f} drop={drop:+.3f}", fontsize=9)
        ax.axis("off")
    
    for j in range(n_variants, len(axes)):
        axes[j].axis("off")
    
    fig.tight_layout()
    fig.savefig(output_dir / "color_dimension_analysis.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def compute_superpixels(rgb: np.ndarray, n_segments: int, compactness: float) -> np.ndarray:
    segments = slic(
        rgb,
        n_segments=n_segments,
        compactness=compactness,
        start_label=0,
        convert2lab=False,
        enforce_connectivity=True,
        channel_axis=-1,
        slic_zero=True,
    )
    return segments


def compute_saliency_map(rgb: np.ndarray) -> np.ndarray:
    """Compute saliency map to detect foreground objects using multi-scale approach.
    
    Enhanced detection combining:
    - Multi-scale edge detection (Sobel + Canny - detects object boundaries at multiple scales)
    - Center bias (objects often centered in scene images)
    - Color saturation contrast (colorful objects stand out from dull backgrounds)
    - Texture/local energy (objects have higher local intensity variation)
    - Background suppression (image borders likely belong to background)
    
    Returns binary mask where True = likely foreground object
    """
    h, w = rgb.shape[:2]
    
    # Convert to grayscale for edge detection
    gray = rgb.mean(axis=2)
    
    # === EDGE DETECTION: Multi-scale approach ===
    # 1a. Sobel edges (good for general boundaries)
    edges_sobel = filters.sobel(gray)
    
    # 1b. Canny edges (better for crisp object boundaries)
    # Auto-estimate thresholds based on image statistics
    sigma_canny = 1.0
    edges_canny = canny(gray, sigma=sigma_canny)
    
    # 1c. Prewitt edges (alternative, sometimes more robust)
    edges_prewitt = filters.prewitt(gray)
    
    # Combine edge maps (any strong edge is significant)
    edges_sobel_norm = (edges_sobel - edges_sobel.min()) / (edges_sobel.max() - edges_sobel.min() + 1e-8)
    edges_prewitt_norm = (edges_prewitt - edges_prewitt.min()) / (edges_prewitt.max() - edges_prewitt.min() + 1e-8)
    edges_canny_norm = edges_canny.astype(np.float32)
    
    # Weighted combination: emphasize Sobel/Prewitt for gradient strength, Canny for crisp edges
    edges = edges_sobel_norm * 0.4 + edges_prewitt_norm * 0.3 + edges_canny_norm * 0.3
    
    # 2. Center bias (Gaussian centered at image center, but with softer falloff)
    y, x = np.ogrid[:h, :w]
    center_y, center_x = h // 2, w // 2
    # Use larger sigma for gentler bias (not forcing centeredness too hard)
    center_bias = np.exp(-((x - center_x)**2 + (y - center_y)**2) / (0.35 * min(h, w)**2))
    
    # 3. Color saturation contrast (objects often more saturated)
    # Convert to HSV to get saturation
    from skimage.color import rgb2hsv
    hsv = rgb2hsv(rgb)
    saturation = hsv[..., 1]  # S channel
    
    # Compute saturation contrast (how much saturation deviates from background)
    # Border pixels (likely background) define baseline
    border_sat = np.concatenate([
        saturation[0, :],           # top
        saturation[-1, :],          # bottom
        saturation[:, 0],           # left
        saturation[:, -1]           # right
    ])
    background_sat = np.median(border_sat)
    saturation_contrast = np.abs(saturation - background_sat)
    saturation_contrast = (saturation_contrast - saturation_contrast.min()) / (saturation_contrast.max() - saturation_contrast.min() + 1e-8)
    
    # 4. Color distinctiveness (how different from image mean color - LAB space for perceptual uniformity)
    from skimage.color import rgb2lab
    lab = rgb2lab(rgb)
    mean_color_lab = lab.mean(axis=(0, 1))
    # Weight by a* and b* channels (color opponent channels, more perceptually relevant)
    color_dist = np.sqrt((lab[..., 1] - mean_color_lab[1])**2 + (lab[..., 2] - mean_color_lab[2])**2)
    color_dist = (color_dist - color_dist.min()) / (color_dist.max() - color_dist.min() + 1e-8)
    
    # 5. Texture/Local energy (objects have higher local intensity variation)
    # Use Laplacian to detect local edges/texture
    laplacian = filters.laplace(gray)
    local_energy = np.abs(laplacian)
    local_energy = (local_energy - local_energy.min()) / (local_energy.max() - local_energy.min() + 1e-8)
    
    # === COMBINE ALL SALIENCY CUES ===
    # Weights: edges are most important, then saturation, then local energy
    saliency = (
        edges * 0.35 +              # Strong gradients indicate object boundaries
        saturation_contrast * 0.25 + # Color saturation distinguishes objects
        local_energy * 0.15 +        # Texture/variation in object regions
        color_dist * 0.15 +          # Color distinctiveness from background
        center_bias * 0.10           # Weak center bias (don't force it)
    )
    
    # Smooth saliency map (adaptive sigma based on image size)
    smooth_sigma = max(1.0, min(h, w) / 50)
    saliency = ndimage.gaussian_filter(saliency, sigma=smooth_sigma)
    
    # === THRESHOLD COMPUTATION: Multi-level approach ===
    # Try both Otsu and percentile-based thresholding, pick more conservative
    try:
        otsu_thresh = threshold_otsu(saliency)
    except:
        otsu_thresh = saliency.mean()
    
    # Percentile-based threshold (keep top 30-40% of saliency values)
    percentile_thresh = np.percentile(saliency, 60)
    
    # Use whichever gives more conservative (larger) foreground
    threshold = min(otsu_thresh, percentile_thresh)
    object_mask = saliency > threshold
    
    # === MORPHOLOGICAL CLEANUP ===
    # Keep only reasonably-sized components (filter noise)
    # Use adaptive kernel size based on image size
    kernel_size = max(3, min(h, w) // 50 | 1)  # Ensure odd number
    kernel = ndimage.generate_binary_structure(2, 2)
    
    # Remove small noise (opening with small kernel)
    object_mask = ndimage.binary_opening(object_mask, structure=kernel, iterations=1)
    
    # Close small holes in foreground (closing)
    object_mask = ndimage.binary_closing(object_mask, structure=kernel, iterations=1)
    
    # Remove very small isolated components
    labeled, num_features = ndimage.label(object_mask)
    if num_features > 0:
        component_sizes = np.bincount(labeled.ravel())
        min_size = max(50, (h * w) // 5000)  # Keep components > 0.02% of image
        for component_id in range(1, num_features + 1):
            if component_sizes[component_id] < min_size:
                object_mask[labeled == component_id] = False
    
    # Dilate slightly to include edges of objects
    kernel_dilate = ndimage.generate_binary_structure(2, 2)
    object_mask = ndimage.binary_dilation(object_mask, structure=kernel_dilate, iterations=1)
    
    return object_mask


def compute_color_merged_superpixels(rgb: np.ndarray, n_segments: int, compactness: float, n_clusters: int) -> np.ndarray:
    segments = slic(
        rgb,
        n_segments=n_segments,
        compactness=compactness,
        start_label=0,
        convert2lab=False,
        enforce_connectivity=True,
        channel_axis=-1,
        slic_zero=True,
    )

    image_lab = rgb2lab(rgb)
    labels = np.unique(segments)
    feats = []
    for label in labels:
        mask = segments == label
        feats.append(image_lab[mask].mean(axis=0))
    feats = np.vstack(feats)

    k = min(n_clusters, len(labels))
    clustering = AgglomerativeClustering(n_clusters=k, linkage="average")
    cluster_ids = clustering.fit_predict(feats)

    max_label = int(labels.max())
    sp_to_cluster = np.zeros(max_label + 1, dtype=int)
    for label, cluster_id in zip(labels, cluster_ids):
        sp_to_cluster[int(label)] = int(cluster_id)

    merged_segments = sp_to_cluster[segments]
    return merged_segments


def run_hybrid_superpixel_ablation(
    output_dir: Path,
    model,
    device,
    rgb: np.ndarray,
    lab: np.ndarray,
    kmeans_labels: np.ndarray,
    palette_rgb: np.ndarray,
    palette_lab: np.ndarray,
    global_drops: list[float],
    head: str,
    target_class: int | None,
    va_index: int | None,
    n_segments: int,
    compactness: float,
    topk: int,
    mode: str,
    n_clusters: int,
    enable_fg_bg_split: bool = True,
):
    # Use SuperpixelPaletteExtractor for sophisticated segmentation and posterization
    if mode == "color_merge":
        extractor = SuperpixelPaletteExtractor(
            n_segments=n_segments,
            n_clusters=n_clusters,
            compactness=compactness,
        )
        # Convert rgb to tensor format (C,H,W) for extractor
        rgb_tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).float()  # (3,H,W) in [0,1]
        lab_palette, hsv_palette, rgb_palette, impacts, segments, posterized_rgb = extractor.extract_palette(rgb_tensor)
    else:
        segments = compute_superpixels(rgb, n_segments=n_segments, compactness=compactness)
        # For simple SLIC mode, create posterized version for visualization
        posterized_rgb = np.zeros_like(rgb)
        for seg_id in np.unique(segments):
            mask = segments == seg_id
            posterized_rgb[mask] = rgb[mask].mean(axis=0)
    
    unique_ids = np.unique(segments)
    total_pixels = segments.size

    tensor_tf = build_tensor_transform()
    base_tensor = tensor_tf(Image.fromarray((rgb * 255).astype(np.uint8))).unsqueeze(0)
    baseline_score, target_or_idx = evaluate_model(
        model,
        device,
        base_tensor,
        head,
        target_class,
        va_index,
    )

    # Compute foreground/background segmentation
    if enable_fg_bg_split:
        object_mask = compute_saliency_map(rgb)
        # For each superpixel, compute overlap with object mask
        fg_overlap = []
        for seg_id in unique_ids:
            mask = segments == seg_id
            overlap = (mask & object_mask).sum() / mask.sum()
            fg_overlap.append(overlap)
    else:
        fg_overlap = [0.5] * len(unique_ids)  # neutral if disabled

    drops = []
    areas = []
    dominant_palette_idx = []  # Store dominant K-means palette color index for each superpixel
    weighted_scores = []  # Store weighted impact scores for ranking
    color_regional_percentages = []  # Store percentage of dominant color in each superpixel
    
    tensor_tf = build_tensor_transform()
    
    for seg_id in unique_ids:
        mask = segments == seg_id
        areas.append(float(mask.sum() / total_pixels))
        
        # === COMPUTE PER-SUPERPIXEL DROP (location-specific impact) ===
        # Mask THIS specific superpixel and run model
        lab_masked = lab.copy()
        lab_masked[mask, 1] = 0  # Remove chroma from this superpixel only
        lab_masked[mask, 2] = 0
        rgb_masked = np.clip(lab2rgb(lab_masked), 0, 1)
        
        masked_tensor = tensor_tf(Image.fromarray((rgb_masked * 255).astype(np.uint8))).unsqueeze(0)
        masked_score, _ = evaluate_model(
            model,
            device,
            masked_tensor,
            head,
            target_or_idx if head == "emotion" else None,
            target_or_idx if head == "va" else None,
        )
        superpixel_drop = baseline_score - masked_score  # Location-specific drop
        
        # === FIND MOST IMPACTFUL COLOR using weighted score ===
        # Find which colors are present in this superpixel
        palette_labels_in_superpixel = kmeans_labels[mask]
        unique_colors_in_segment, color_counts = np.unique(palette_labels_in_superpixel, return_counts=True)
        total_pixels_in_segment = len(palette_labels_in_superpixel)
        
        # Calculate weighted score for each color: global_impact * regional_percentage
        # This identifies which color is BOTH globally important AND regionally present
        color_scores = []
        for color_idx, count in zip(unique_colors_in_segment, color_counts):
            regional_percentage = count / total_pixels_in_segment
            global_impact = abs(global_drops[color_idx])
            weighted_score = global_impact * regional_percentage
            color_scores.append((color_idx, global_drops[color_idx], regional_percentage, weighted_score))
        
        # Find color with highest weighted score (for labeling)
        most_impactful = max(color_scores, key=lambda x: x[3])
        color_idx, global_drop_value, regional_pct, weighted_score = most_impactful
        
        dominant_palette_idx.append(color_idx)
        drops.append(superpixel_drop)  # Store ACTUAL superpixel-specific drop for analysis
        weighted_scores.append(weighted_score)  # Store weighted score for color selection
        color_regional_percentages.append(regional_pct)  # Store regional percentage

    # Save CSV with foreground/background info
    superpixel_dir = output_dir / "superpixel"
    superpixel_dir.mkdir(parents=True, exist_ok=True)

    # Save object mask visualization
    if enable_fg_bg_split:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(rgb)
        axes[0].set_title("Original Image")
        axes[0].axis("off")
        axes[1].imshow(object_mask, cmap="gray")
        axes[1].set_title("Detected Objects (Foreground)")
        axes[1].axis("off")
        # Show superpixels colored by FG/BG
        fg_bg_vis = np.zeros_like(rgb)
        for idx, seg_id in enumerate(unique_ids):
            mask = segments == seg_id
            # Green for foreground (>70% overlap), red for background (<30%), yellow for mixed
            if fg_overlap[idx] > 0.7:
                fg_bg_vis[mask] = [0, 1, 0]  # green = foreground object
            elif fg_overlap[idx] < 0.3:
                fg_bg_vis[mask] = [1, 0, 0]  # red = background
            else:
                fg_bg_vis[mask] = [1, 1, 0]  # yellow = mixed
        axes[2].imshow(fg_bg_vis)
        axes[2].set_title("Superpixel Classification\\n(Green=Object, Red=Background)")
        axes[2].axis("off")
        fig.tight_layout()
        fig.savefig(superpixel_dir / "foreground_background_segmentation.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # Save posterized segmentation visualization with segment IDs and color impact
    fig, ax = plt.subplots(figsize=(16, 12))
    ax.imshow(posterized_rgb)
    
    # Add segment IDs with location-specific drop and selected color (via weighted score)
    for idx, seg_id in enumerate(unique_ids):
        mask = segments == seg_id
        y_coords, x_coords = np.where(mask)
        if len(y_coords) > 0:
            # Calculate centroid
            centroid_y = int(y_coords.mean())
            centroid_x = int(x_coords.mean())
            
            # Get pre-computed values
            color_idx = dominant_palette_idx[idx]  # Selected via weighted score
            superpixel_drop = drops[idx]  # Actual location-specific drop
            regional_pct = color_regional_percentages[idx]
            weighted_score = weighted_scores[idx]
            
            # Create label: seg_id + selected_color + location_specific_drop + regional percentage
            label_text = f"SG{int(seg_id)}\nC#{color_idx}\n({superpixel_drop:+.3f})\n{regional_pct*100:.0f}%"
            
            # Color code: use different text colors based on weighted score
            if weighted_score > 0.15:
                text_color = 'lime'  # Bright green for high weighted impact
                box_color = 'darkgreen'
            elif weighted_score > 0.05:
                text_color = 'yellow'  # Yellow for medium weighted impact
                box_color = 'orange'
            else:
                text_color = 'white'  # White for low weighted impact
                box_color = 'gray'
            
            # Add text label with segment info
            ax.text(centroid_x, centroid_y, label_text, 
                   fontsize=8, fontweight='bold', color=text_color,
                   ha='center', va='center',
                   bbox=dict(boxstyle='round,pad=0.4', facecolor=box_color, alpha=0.8, edgecolor=text_color, linewidth=2))
    
    ax.set_title("Superpixel Segments with Location-Specific Impact\n" +
                "SG=SegmentID | C#=Dominant color (selected via global×regional score) | (+/-) = location-specific drop | % = regional presence\n" +
                "(Green=high impact, Yellow=medium, Gray=low)",
                fontsize=12, fontweight='bold')
    ax.axis('off')
    fig.tight_layout()
    seg_path = superpixel_dir / "superpixel_segments.png"
    fig.savefig(seg_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    
    csv_path = superpixel_dir / "superpixel_drops.csv"
    with open(csv_path, "w") as f:
        f.write("segment_id,area,superpixel_drop,fg_overlap,category,palette_color_idx,L,a,b\\n")
        for idx, seg_id in enumerate(unique_ids):
            category = "foreground" if fg_overlap[idx] > 0.7 else "background" if fg_overlap[idx] < 0.3 else "mixed"
            palette_idx = dominant_palette_idx[idx]
            L, a, b = palette_lab[palette_idx]
            f.write(f"{seg_id},{areas[idx]:.6f},{drops[idx]:.6f},{fg_overlap[idx]:.4f},{category},{palette_idx},{L:.2f},{a:.2f},{b:.2f}\\n")

    # Bar plot (sorted by drop magnitude)
    order = np.argsort(-np.abs(drops))
    show_ids = order[:topk]
    show_drops = [drops[i] for i in show_ids]
    show_labels = [str(int(unique_ids[i])) for i in show_ids]
    
    # Get dominant palette colors for display
    show_colors = [palette_rgb[dominant_palette_idx[i]] for i in show_ids]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(show_labels, show_drops, color=show_colors, edgecolor='black', linewidth=1.5)
    ax.set_title(f"Hybrid Superpixel Color Ablation ({mode}, Top-K by |drop|)")
    ax.set_xlabel("Superpixel ID")
    ax.set_ylabel("Drop (baseline - masked)")
    ax.tick_params(axis="x", rotation=45)
    ax.axhline(0, color='black', linestyle='-', linewidth=2)
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(superpixel_dir / "superpixel_drop_bar.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Separate analysis for foreground vs background
    if enable_fg_bg_split:
        fg_indices = [i for i, overlap in enumerate(fg_overlap) if overlap > 0.7]
        bg_indices = [i for i, overlap in enumerate(fg_overlap) if overlap < 0.3]
        
        # Get palette colors for each superpixel
        superpixel_palette_colors = [palette_rgb[dominant_palette_idx[i]] for i in range(len(unique_ids))]
        
        # Calculate dynamic figure height based on number of segments
        max_segments = max(len(fg_indices), len(bg_indices), 5)
        bar_height = max(8, min(20, max_segments * 0.5))  # Scale with number of segments
        
        # Create comparison figure with color visualization
        fig = plt.figure(figsize=(18, bar_height + 6))
        gs = fig.add_gridspec(3, 2, height_ratios=[1, max(2, max_segments * 0.15), 0.8], hspace=0.35, wspace=0.3)
        
        # Top row: drop distributions
        ax_fg_hist = fig.add_subplot(gs[0, 0])
        ax_bg_hist = fig.add_subplot(gs[0, 1])
        
        if fg_indices:
            fg_drops = [drops[i] for i in fg_indices]
            ax_fg_hist.hist(fg_drops, bins=20, color='green', alpha=0.7, edgecolor='black')
            ax_fg_hist.set_title(f"Foreground Objects (n={len(fg_indices)})\\nMean location-specific drop: {np.mean(fg_drops):.4f}", fontsize=12, fontweight='bold')
            ax_fg_hist.set_xlabel("Superpixel Drop (actual location-specific impact)")
            ax_fg_hist.set_ylabel("Count")
            ax_fg_hist.axvline(0, color='red', linestyle='--', linewidth=2)
            ax_fg_hist.grid(alpha=0.3)
        
        if bg_indices:
            bg_drops = [drops[i] for i in bg_indices]
            ax_bg_hist.hist(bg_drops, bins=20, color='red', alpha=0.7, edgecolor='black')
            ax_bg_hist.set_title(f"Background (n={len(bg_indices)})\\nMean location-specific drop: {np.mean(bg_drops):.4f}", fontsize=12, fontweight='bold')
            ax_bg_hist.set_xlabel("Superpixel Drop (actual location-specific impact)")
            ax_bg_hist.set_ylabel("Count")
            ax_bg_hist.axvline(0, color='red', linestyle='--', linewidth=2)
            ax_bg_hist.grid(alpha=0.3)
        
        # Middle row: top impactful regions with color bars
        ax_fg_bar = fig.add_subplot(gs[1, 0])
        ax_bg_bar = fig.add_subplot(gs[1, 1])
        
        if fg_indices:
            # Rank by ACTUAL superpixel drop (location-specific impact)
            fg_order = sorted(fg_indices, key=lambda i: abs(drops[i]), reverse=True)
            # Label shows: segment ID, selected color (via weighted score), actual drop, regional %
            fg_labels = [f"SG{unique_ids[i]} C#{dominant_palette_idx[i]} ({color_regional_percentages[i]*100:.0f}%)" for i in fg_order]
            fg_vals = [drops[i] for i in fg_order]  # Use ACTUAL superpixel drops
            fg_colors_actual = [superpixel_palette_colors[i] for i in fg_order]
            
            # Create bars with actual superpixel colors
            y_pos = np.arange(len(fg_vals))
            ax_fg_bar.barh(y_pos, fg_vals, color=fg_colors_actual, edgecolor='black', linewidth=1.5, height=0.7)
            ax_fg_bar.set_yticks(y_pos)
            ax_fg_bar.set_yticklabels(fg_labels, fontsize=7)
            ax_fg_bar.set_title(f"All Foreground Regions by Location-Specific Impact (n={len(fg_indices)})\\n(SG=segment, C#=dominant color via weighted score, %=regional presence)", fontsize=11, fontweight='bold')
            ax_fg_bar.set_xlabel("Superpixel Drop (location-specific)", fontsize=10)
            ax_fg_bar.axvline(0, color='black', linewidth=2)
            ax_fg_bar.grid(axis='x', alpha=0.3)
            # Add value labels on bars for top 10
            for idx, (bar, val) in enumerate(zip(ax_fg_bar.patches[:10], fg_vals[:10])):
                width = bar.get_width()
                if abs(width) > 0.001:
                    label_x = width + (0.005 if width > 0 else -0.005)
                    ha = 'left' if width > 0 else 'right'
                    ax_fg_bar.text(label_x, bar.get_y() + bar.get_height()/2., f'{val:+.3f}',
                                  ha=ha, va='center', fontsize=7, fontweight='bold')
        
        if bg_indices:
            # Rank by ACTUAL superpixel drop (location-specific impact)
            bg_order = sorted(bg_indices, key=lambda i: abs(drops[i]), reverse=True)
            # Label shows: segment ID, selected color (via weighted score), actual drop, regional %
            bg_labels = [f"SG{unique_ids[i]} C#{dominant_palette_idx[i]} ({color_regional_percentages[i]*100:.0f}%)" for i in bg_order]
            bg_vals = [drops[i] for i in bg_order]  # Use ACTUAL superpixel drops
            bg_colors_actual = [superpixel_palette_colors[i] for i in bg_order]
            
            # Create bars with actual superpixel colors
            y_pos = np.arange(len(bg_vals))
            ax_bg_bar.barh(y_pos, bg_vals, color=bg_colors_actual, edgecolor='black', linewidth=1.5, height=0.7)
            ax_bg_bar.set_yticks(y_pos)
            ax_bg_bar.set_yticklabels(bg_labels, fontsize=7)
            ax_bg_bar.set_title(f"All Background Regions by Location-Specific Impact (n={len(bg_indices)})\\n(SG=segment, C#=dominant color via weighted score, %=regional presence)", fontsize=11, fontweight='bold')
            ax_bg_bar.set_xlabel("Superpixel Drop (location-specific)", fontsize=10)
            ax_bg_bar.axvline(0, color='black', linewidth=2)
            ax_bg_bar.grid(axis='x', alpha=0.3)
            # Add value labels on bars for top 10
            for idx, (bar, val) in enumerate(zip(ax_bg_bar.patches[:10], bg_vals[:10])):
                width = bar.get_width()
                if abs(width) > 0.001:
                    label_x = width + (0.005 if width > 0 else -0.005)
                    ha = 'left' if width > 0 else 'right'
                    ax_bg_bar.text(label_x, bar.get_y() + bar.get_height()/2., f'{val:+.3f}',
                                  ha=ha, va='center', fontsize=7, fontweight='bold')
        
        # Bottom row: color palette visualization (top 10 colors by impact)
        max_palette_items = 10
        ax_fg_palette = fig.add_subplot(gs[2, 0])
        ax_bg_palette = fig.add_subplot(gs[2, 1])
        
        if fg_indices:
            fg_palette_order = sorted(fg_indices, key=lambda i: abs(drops[i]), reverse=True)[:max_palette_items]
            fg_palette_colors = [superpixel_palette_colors[i] for i in fg_palette_order]
            fg_palette_drops = [drops[i] for i in fg_palette_order]  # Use actual superpixel drops
            
            # Create color swatches with better spacing
            for idx, (color, drop) in enumerate(zip(fg_palette_colors, fg_palette_drops)):
                rect_width = 0.9
                ax_fg_palette.add_patch(plt.Rectangle((idx, 0), rect_width, 1.2, 
                                                     facecolor=color, edgecolor='black', linewidth=1.5))
                ax_fg_palette.text(idx + rect_width/2, -0.15, f"{drop:+.3f}", 
                                  ha='center', va='top', fontsize=9, fontweight='bold')
            
            ax_fg_palette.set_xlim(-0.3, len(fg_palette_colors) + 0.3)
            ax_fg_palette.set_ylim(-0.5, 1.5)
            ax_fg_palette.set_title(f"Top 10 Foreground Colors (of {len(fg_indices)} total)", fontsize=12, fontweight='bold')
            ax_fg_palette.axis('off')
        
        if bg_indices:
            bg_palette_order = sorted(bg_indices, key=lambda i: abs(drops[i]), reverse=True)[:max_palette_items]
            bg_palette_colors = [superpixel_palette_colors[i] for i in bg_palette_order]
            bg_palette_drops = [drops[i] for i in bg_palette_order]  # Use actual superpixel drops
            
            # Create color swatches with better spacing
            for idx, (color, drop) in enumerate(zip(bg_palette_colors, bg_palette_drops)):
                rect_width = 0.9
                ax_bg_palette.add_patch(plt.Rectangle((idx, 0), rect_width, 1.2, 
                                                     facecolor=color, edgecolor='black', linewidth=1.5))
                ax_bg_palette.text(idx + rect_width/2, -0.15, f"{drop:+.3f}", 
                                  ha='center', va='top', fontsize=9, fontweight='bold')
            
            ax_bg_palette.set_xlim(-0.3, len(bg_palette_colors) + 0.3)
            ax_bg_palette.set_ylim(-0.5, 1.5)
            ax_bg_palette.set_title(f"Top 10 Background Colors (of {len(bg_indices)} total)", fontsize=12, fontweight='bold')
            ax_bg_palette.axis('off')
        
        fig.savefig(superpixel_dir / "foreground_vs_background_analysis.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        
        # Additional visualization: LAB color space scatter plot
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        
        # a* vs b* scatter (hue information)
        ax_ab = axes[0]
        if fg_indices:
            fg_a = [palette_lab[dominant_palette_idx[i]][1] for i in fg_indices]
            fg_b = [palette_lab[dominant_palette_idx[i]][2] for i in fg_indices]
            fg_drops_scatter = [drops[i] for i in fg_indices]
            fg_colors_scatter = [superpixel_palette_colors[i] for i in fg_indices]
            
            scatter_fg = ax_ab.scatter(fg_a, fg_b, c=fg_colors_scatter, s=100, 
                                       edgecolors='darkgreen', linewidths=2, 
                                       marker='o', alpha=0.8, label='Foreground')
        
        if bg_indices:
            bg_a = [palette_lab[dominant_palette_idx[i]][1] for i in bg_indices]
            bg_b = [palette_lab[dominant_palette_idx[i]][2] for i in bg_indices]
            bg_drops_scatter = [drops[i] for i in bg_indices]
            bg_colors_scatter = [superpixel_palette_colors[i] for i in bg_indices]
            
            scatter_bg = ax_ab.scatter(bg_a, bg_b, c=bg_colors_scatter, s=100,
                                       edgecolors='darkred', linewidths=2,
                                       marker='s', alpha=0.8, label='Background')
        
        ax_ab.axhline(0, color='gray', linestyle='--', linewidth=1, alpha=0.5)
        ax_ab.axvline(0, color='gray', linestyle='--', linewidth=1, alpha=0.5)
        ax_ab.set_xlabel("a* (green ← → red)", fontsize=11, fontweight='bold')
        ax_ab.set_ylabel("b* (blue ← → yellow)", fontsize=11, fontweight='bold')
        ax_ab.set_title("Color Distribution in LAB Space\\n(Fill=actual color, Circle=FG, Square=BG)", fontsize=12, fontweight='bold')
        ax_ab.legend(loc='upper right', fontsize=10)
        ax_ab.grid(alpha=0.3)
        
        # L* vs impact scatter (brightness vs impact)
        ax_impact = axes[1]
        if fg_indices:
            fg_L = [palette_lab[dominant_palette_idx[i]][0] for i in fg_indices]
            ax_impact.scatter(fg_L, fg_drops_scatter, c=fg_colors_scatter, s=100,
                            edgecolors='darkgreen', linewidths=2,
                            marker='o', alpha=0.8, label='Foreground')
        
        if bg_indices:
            bg_L = [palette_lab[dominant_palette_idx[i]][0] for i in bg_indices]
            ax_impact.scatter(bg_L, bg_drops_scatter, c=bg_colors_scatter, s=100,
                            edgecolors='darkred', linewidths=2,
                            marker='s', alpha=0.8, label='Background')
        
        ax_impact.axhline(0, color='red', linestyle='--', linewidth=2, alpha=0.7)
        ax_impact.set_xlabel("L* (Lightness: dark ← → bright)", fontsize=11, fontweight='bold')
        ax_impact.set_ylabel("Drop (Impact on prediction)", fontsize=11, fontweight='bold')
        ax_impact.set_title("Brightness vs Impact\\n(Above line = color supports emotion)", fontsize=12, fontweight='bold')
        ax_impact.legend(loc='upper right', fontsize=10)
        ax_impact.grid(alpha=0.3)
        
        fig.tight_layout()
        fig.savefig(superpixel_dir / "color_space_analysis.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        
        # === COLOR DISTRIBUTION ACROSS SUPERPIXELS ===
        # For each globally important color, show which superpixels contain it
        color_superpixel_distribution = []  # List of (color_idx, superpixel_ids, percentages)
        
        # Sort colors by global drop (most important first)
        color_importance_order = np.argsort(-np.abs(global_drops))
        
        for color_idx in color_importance_order[:5]:  # Top 5 most important colors
            color_mask = kmeans_labels == color_idx
            color_pixels = color_mask.sum()
            
            if color_pixels == 0:
                continue
            
            # Find which superpixels contain this color and how much
            containing_superpixels = []
            percentages = []
            
            for seg_idx, seg_id in enumerate(unique_ids):
                sp_mask = segments == seg_id
                overlap = (color_mask & sp_mask).sum()
                if overlap > 0:
                    percentage = overlap / sp_mask.sum() * 100
                    containing_superpixels.append((seg_id, seg_idx))
                    percentages.append(percentage)
            
            color_superpixel_distribution.append((color_idx, containing_superpixels, percentages))
        
        # Create comprehensive color distribution visualization
        fig, axes = plt.subplots(2, 1, figsize=(16, 10))
        
        # Top panel: Heatmap showing which superpixels contain which important colors
        ax_heatmap = axes[0]
        
        n_colors_to_show = len(color_superpixel_distribution)
        n_superpixels = len(unique_ids)
        
        # Create matrix: rows=colors, columns=superpixels
        distribution_matrix = np.zeros((n_colors_to_show, n_superpixels))
        
        for color_row_idx, (color_idx, containing_sps, percentages) in enumerate(color_superpixel_distribution):
            for (seg_id, seg_idx), pct in zip(containing_sps, percentages):
                distribution_matrix[color_row_idx, seg_idx] = pct
        
        im = ax_heatmap.imshow(distribution_matrix, aspect='auto', cmap='YlOrRd', interpolation='nearest')
        
        # Labels
        color_labels = [f"Color #{color_superpixel_distribution[i][0]}\\n(drop={global_drops[color_superpixel_distribution[i][0]]:+.4f})" 
                       for i in range(n_colors_to_show)]
        ax_heatmap.set_yticks(range(n_colors_to_show))
        ax_heatmap.set_yticklabels(color_labels, fontsize=9)
        
        # Add superpixel ID labels for each column
        ax_heatmap.set_xticks(range(n_superpixels))
        ax_heatmap.set_xticklabels([f"SP{int(unique_ids[i])}" for i in range(n_superpixels)], fontsize=7, rotation=90)
        
        ax_heatmap.set_xlabel("Superpixel ID (SP = superpixel segment identifier)", fontsize=11, fontweight='bold')
        ax_heatmap.set_title("Color Distribution Across Superpixels\\n(Heatmap shows % of superpixel occupied by each color | Each column = one superpixel region)", 
                            fontsize=12, fontweight='bold')
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax_heatmap, label='% of superpixel')
        
        # Add percentage labels on heatmap for significant values
        for i in range(n_colors_to_show):
            for j in range(n_superpixels):
                if distribution_matrix[i, j] > 5:  # Only label if >5%
                    ax_heatmap.text(j, i, f"{distribution_matrix[i, j]:.0f}%",
                                   ha="center", va="center", color="black", fontsize=7, fontweight='bold')
        
        # Bottom panel: Bar chart showing total pixels of each color and their distribution
        ax_bars = axes[1]
        
        color_indices_display = [color_superpixel_distribution[i][0] for i in range(n_colors_to_show)]
        color_global_percentages = [kmeans_labels.sum() if kmeans_labels.size > 0 else 1 for _ in range(n_colors_to_show)]
        
        for i, color_idx in enumerate(color_indices_display):
            color_global_pct = (kmeans_labels == color_idx).sum() / kmeans_labels.size * 100
            color_global_percentages[i] = color_global_pct
        
        x_pos = np.arange(n_colors_to_show)
        colors_actual = [palette_rgb[color_superpixel_distribution[i][0]] for i in range(n_colors_to_show)]
        drops_display = [global_drops[color_superpixel_distribution[i][0]] for i in range(n_colors_to_show)]
        
        bars = ax_bars.bar(x_pos, color_global_percentages, color=colors_actual, edgecolor='black', linewidth=2)
        
        ax_bars.set_xticks(x_pos)
        ax_bars.set_xticklabels([f"Color #{color_indices_display[i]}\\n(drop={drops_display[i]:+.4f})" 
                                for i in range(n_colors_to_show)], fontsize=10, fontweight='bold')
        ax_bars.set_ylabel("Global % of Image Pixels", fontsize=11, fontweight='bold')
        ax_bars.set_title("Top 5 Important Colors: Global Pixel Distribution\\n(Shows why color may not dominate any single superpixel)", 
                         fontsize=12, fontweight='bold')
        ax_bars.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar, pct in zip(bars, color_global_percentages):
            height = bar.get_height()
            ax_bars.text(bar.get_x() + bar.get_width()/2., height,
                        f'{pct:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        fig.tight_layout()
        fig.savefig(superpixel_dir / "color_distribution_across_superpixels.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        
        # Write explanation text file for color distribution
        with open(superpixel_dir / "color_distribution_explanation.txt", "w") as f:
            f.write("=" * 70 + "\\n")
            f.write("COLOR DISTRIBUTION ACROSS SUPERPIXELS - EXPLANATION\\n")
            f.write("=" * 70 + "\\n\\n")
            
            f.write("WHAT DOES THE HEATMAP SHOW?\\n")
            f.write("-" * 70 + "\\n")
            f.write("The heatmap in 'color_distribution_across_superpixels.png' shows:\\n\\n")
            
            f.write("ROWS (vertical): Top 5 most important colors by global impact\\n")
            f.write("  - Each row = one color (Color #X)\\n")
            f.write("  - Label shows: Color index, global drop value (impact)\\n")
            f.write("  - Higher drop values = more important for emotion\\n\\n")
            
            f.write("COLUMNS (horizontal): All superpixel regions in the image\\n")
            f.write("  - Each column = one superpixel (labeled SPx where x=segment_id)\\n")
            f.write("  - SPx means 'Superpixel segment x' (defined by SLIC algorithm)\\n")
            f.write("  - Superpixels = coherent image regions with similar colors\\n\\n")
            
            f.write("CELL VALUES (heatmap colors):\\n")
            f.write("  - Red intensity shows % of that superpixel occupied by that color\\n")
            f.write("  - Light/white = color not in superpixel (0%)\\n")
            f.write("  - Dark red = color dominates superpixel (~100%)\\n")
            f.write("  - Yellow/orange = color partially present in superpixel (5-30%)\\n\\n")
            
            f.write("WHY SOME COLORS NOT DOMINANT IN ANY SUPERPIXEL?\\n")
            f.write("-" * 70 + "\\n")
            f.write("Example: Color #9 is globally important (high drop) but missing from superpixel list\\n\\n")
            f.write("REASON:\\n")
            f.write("  - Color #9 is scattered across MANY superpixels (3-8% in each)\\n")
            f.write("  - In NO superpixel is it the dominant color (e.g., Color #1 dominates instead)\\n")
            f.write("  - Global drop = total emotional impact from all pixels of color #9\\n")
            f.write("  - Superpixel list = regions where that color DOMINATES\\n\\n")
            
            f.write("INTERPRETATION GUIDE:\\n")
            f.write("-" * 70 + "\\n")
            f.write("To answer: 'Does this color affect emotion more in objects or background?'\\n\\n")
            f.write("STEP 1: Find your color in the heatmap rows\\n")
            f.write("STEP 2: Look across the row to find superpixels containing it\\n")
            f.write("STEP 3: Cross-reference with superpixel_drops.csv to see if those superpixels\\n")
            f.write("        are FOREGROUND (green) or BACKGROUND (red) or MIXED (yellow)\\n")
            f.write("STEP 4: Check the 'drop' value for those superpixels\\n\\n")
            f.write("EXAMPLE:\\n")
            f.write("  If Color #9 appears in:\\n")
            f.write("    - SP45 (foreground, drop=+0.12) → supports emotion in object\\n")
            f.write("    - SP78 (background, drop=-0.02) → suppresses emotion in background\\n")
            f.write("  CONCLUSION: Color #9 emotionally important mainly in objects!\\n\\n")

    # Write summary text file
        with open(superpixel_dir / "foreground_background_summary.txt", "w") as f:
            f.write("=" * 70 + "\\n")
            f.write("FOREGROUND vs BACKGROUND COLOR IMPACT ANALYSIS\\n")
            f.write("=" * 70 + "\\n\\n")
            
            # Add emotion information
            if head == "emotion" and target_class is not None:
                emotion_name = get_emotion_name(target_class)
                f.write(f"ANALYZED EMOTION: {emotion_name}\\n")
                f.write(f"Target class index: {target_class}\\n\\n")
            elif head == "va" and va_index is not None:
                f.write(f"ANALYZED VA: index={va_index}\\n\\n")
            
            f.write("METHODOLOGY:\\n")
            f.write("-" * 70 + "\\n")
            f.write("1. Per-Superpixel Model Evaluation: Each superpixel masked individually\\n")
            f.write("   and model re-evaluated to get LOCATION-SPECIFIC impact\\n")
            f.write("2. Color Selection: Dominant color chosen via weighted score =\\n")
            f.write("   global_impact × regional_percentage (ensures both global\\n")
            f.write("   importance AND regional presence)\\n")
            f.write("3. Drops = ACTUAL location-specific emotional impact per superpixel\\n\\n")
            
            if fg_indices:
                fg_drops = [drops[i] for i in fg_indices]
                f.write(f"FOREGROUND OBJECTS (n={len(fg_indices)} superpixels):\\n")
                f.write(f"  Mean location-specific drop: {np.mean(fg_drops):.4f}\\n")
                f.write(f"  Std location-specific drop: {np.std(fg_drops):.4f}\\n")
                f.write(f"  Max impact: {max(fg_drops, key=abs):.4f}\\n")
                f.write(f"  Total area: {sum(areas[i] for i in fg_indices)*100:.1f}%\\n\\n")
            
            if bg_indices:
                bg_drops = [drops[i] for i in bg_indices]
                f.write(f"BACKGROUND (n={len(bg_indices)} superpixels):\\n")
                f.write(f"  Mean location-specific drop: {np.mean(bg_drops):.4f}\\n")
                f.write(f"  Std location-specific drop: {np.std(bg_drops):.4f}\\n")
                f.write(f"  Max impact: {max(bg_drops, key=abs):.4f}\\n")
                f.write(f"  Total area: {sum(areas[i] for i in bg_indices)*100:.1f}%\\n\\n")
            
            f.write("\\nINTERPRETATION:\\n")
            f.write("- superpixel_drop = baseline_score - score_with_superpixel_masked\\n")
            f.write("  (TRUE location-specific impact, not global average)\\n")
            f.write("- Positive drop = removing this region's color DECREASES the prediction\\n")
            f.write("  (the color in THIS location supported the predicted emotion)\\n")
            f.write("- Negative drop = removing this region's color INCREASES the prediction\\n")
            f.write("  (the color in THIS location suppressed the predicted emotion)\\n\\n")
            
            f.write("ANSWERING: 'Red in object drives anger, but red in background doesn't'\\n")
            f.write("- Compare FOREGROUND vs BACKGROUND mean drops\\n")
            f.write("- Higher foreground mean = colors in objects more emotionally impactful\\n")
            f.write("- Similar means = location doesn't matter, color itself drives emotion\\n")

    # Overlay grid for top-K (red overlay on posterized background)
    cols = min(5, topk)
    rows = (topk + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.2 * rows))
    axes = np.array(axes).reshape(-1)
    for idx, seg_idx in enumerate(show_ids):
        ax = axes[idx]
        seg_id = unique_ids[seg_idx]
        mask = segments == seg_id
        # Blend posterized (70%) with original image (30%), then add red overlay
        overlay = posterized_rgb * 0.7 + rgb * 0.3
        overlay[mask] = overlay[mask] * 0.3 + np.array([1.0, 0.0, 0.0]) * 0.7
        ax.imshow(overlay)
        category_label = "FG" if fg_overlap[seg_idx] > 0.7 else "BG" if fg_overlap[seg_idx] < 0.3 else "MIX"
        palette_idx = dominant_palette_idx[seg_idx]
        ax.set_title(f"[{category_label}] id={int(seg_id)} palette_id={palette_idx}\ndrop={drops[seg_idx]:+.3f} area={areas[seg_idx]*100:.1f}%", fontsize=9)
        ax.axis("off")
    for j in range(topk, len(axes)):
        axes[j].axis("off")
    fig.tight_layout()
    fig.savefig(superpixel_dir / "superpixel_overlays.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    paths = get_paths()
    default_checkpoint = str(get_checkpoint_dir("attention") / "best_model.pt")

    candidate_images = [
        paths.img_root / "joy/1.jpg",
        paths.img_root / "anger/anger_00042.jpg",
        paths.img_root / "sam-francis_untitled-1989.jpg"
    ]
    default_image_path = None
    for p in candidate_images:
        if p.exists():
            default_image_path = p
            break
    if default_image_path is None:
        for pattern in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
            for p in paths.img_root.rglob(pattern):
                default_image_path = p
                break
            if default_image_path is not None:
                break
    default_image = str(default_image_path) if default_image_path is not None else ""

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--image",
        default=default_image,
        help="Path to input image",
    )
    ap.add_argument(
        "--checkpoint",
        default=default_checkpoint,
        help="Path to model checkpoint",
    )
    ap.add_argument("--k", type=int, default=10, help="Palette size (default: 10 top colors)")
    ap.add_argument("--baseline", choices=["mean_rgb", "gray", "lab_mean", "lab_chroma"], default="lab_chroma")
    ap.add_argument("--head", choices=["emotion", "va"], default="emotion")
    ap.add_argument("--target_emotion", type=str, default=None, help="Emotion name")
    ap.add_argument("--va_index", type=int, default=None, help="VA index (0/1/2)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sample_size", type=int, default=8000, help="Pixels sampled for kmeans")
    ap.add_argument("--superpixels", type=int, default=50)
    ap.add_argument("--superpixel_compactness", type=float, default=5.0)
    ap.add_argument("--hybrid_topk", type=int, default=20)
    ap.add_argument("--hybrid_mode", choices=["slic", "color_merge"], default="color_merge")
    ap.add_argument("--hybrid_clusters", type=int, default=20, help="Merged region count for color_merge")
    ap.add_argument("--no-hybrid", action="store_false", dest="hybrid", default=True, help="Disable hybrid superpixel ablation (enabled by default)")
    ap.add_argument("--no-fg-bg-split", action="store_false", dest="fg_bg_split", default=True, help="Disable foreground/background separation (enabled by default)")
    args = ap.parse_args()

    target_class = get_emotion_index(args.target_emotion) if args.target_emotion else None

    cfg = AttentionModelConfig()
    device = cfg.device

    checkpoint_path = args.checkpoint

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
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model = model.to(device)
    model.eval()

    image_path = Path(args.image)
    img = Image.open(image_path).convert("RGB")

    pre_tf = build_eval_transform(cfg.image_size)
    img_proc = pre_tf(img)

    rgb = np.asarray(img_proc).astype(np.float32) / 255.0
    lab = rgb2lab(rgb)

    labels, centers_lab = compute_palette_kmeans(lab, k=args.k, seed=args.seed, sample_size=args.sample_size)
    palette_rgb = lab2rgb(centers_lab.reshape(1, -1, 3)).reshape(-1, 3)
    palette_rgb = np.clip(palette_rgb, 0, 1)

    base_rgb = make_baseline_rgb(rgb, lab, args.baseline)

    tensor_tf = build_tensor_transform()
    base_tensor = tensor_tf(Image.fromarray((rgb * 255).astype(np.uint8))).unsqueeze(0)

    baseline_score, target_or_idx = evaluate_model(
        model,
        device,
        base_tensor,
        args.head,
        target_class,
        args.va_index,
    )

    # Print analysis target information
    if args.head == "emotion":
        emotion_name = get_emotion_name(target_or_idx)
        print(f"Analyzing emotion: {emotion_name} (class {target_or_idx})")
        print(f"Baseline score: {baseline_score:.4f}")
    else:
        print(f"Analyzing VA dimension: index {target_or_idx}")
        print(f"Baseline score: {baseline_score:.4f}")
    print(f"Image: {image_path}")
    print(f"Palette size: {args.k} colors")
    print()

    drops = []
    proportions = []
    total_pixels = labels.size
    for i in range(args.k):
        rgb_masked = rgb.copy()
        mask = labels == i
        proportions.append(float(mask.sum() / total_pixels))
        if args.baseline == "lab_chroma":
            lab_masked = lab.copy()
            lab_masked[mask, 1] = 0
            lab_masked[mask, 2] = 0
            rgb_masked = np.clip(lab2rgb(lab_masked), 0, 1)
        else:
            rgb_masked[mask] = base_rgb

        masked_tensor = tensor_tf(Image.fromarray((rgb_masked * 255).astype(np.uint8))).unsqueeze(0)
        masked_score, _ = evaluate_model(
            model,
            device,
            masked_tensor,
            args.head,
            target_or_idx if args.head == "emotion" else None,
            target_or_idx if args.head == "va" else None,
        )
        drops.append(baseline_score - masked_score)

    out_dir = get_output_dir("color_importance")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Create k-means subfolder
    kmeans_dir = out_dir / "kmeans"
    kmeans_dir.mkdir(parents=True, exist_ok=True)

    if args.hybrid:
        run_hybrid_superpixel_ablation(
            output_dir=out_dir,
            model=model,
            device=device,
            rgb=rgb,
            lab=lab,
            kmeans_labels=labels,
            palette_rgb=palette_rgb,
            palette_lab=centers_lab,
            global_drops=drops,
            head=args.head,
            target_class=target_class,
            va_index=args.va_index,
            n_segments=args.superpixels,
            compactness=args.superpixel_compactness,
            topk=args.hybrid_topk,
            mode=args.hybrid_mode,
            n_clusters=args.hybrid_clusters,
            enable_fg_bg_split=args.fg_bg_split,
        )

    # Create title with emotion name if using emotion head
    if args.head == "emotion":
        emotion_name = get_emotion_name(target_or_idx)
        title = f"Palette Importance (emotion={emotion_name}, baseline={args.baseline})"
    else:
        title = f"Palette Importance (head={args.head}, va_index={target_or_idx}, baseline={args.baseline})"
    save_palette_figure(kmeans_dir, palette_rgb, drops, title, proportions)
    save_palette_swatches(kmeans_dir, palette_rgb, drops, proportions)
    save_masks_grid(kmeans_dir, rgb, labels, palette_rgb, drops, base_rgb if base_rgb is not None else np.array([0.5, 0.5, 0.5], dtype=np.float32))
    run_color_causality_checks(model, device, img, cfg.image_size, args.head, target_class, args.va_index, kmeans_dir)

    print("Saved:")
    print(f"\nK-Means Analysis:")
    print(f"  {kmeans_dir / 'palette_importance.png'}")
    print(f"  {kmeans_dir / 'palette_swatches.png'}")
    print(f"  {kmeans_dir / 'palette_masks.png'}")
    print(f"  {kmeans_dir / 'color_causality.txt'}")
    print(f"  {kmeans_dir / 'color_dimension_analysis.png'}")
    if args.hybrid:
        print(f"\nSuperpixel Analysis:")
        print(f"  {out_dir / 'superpixel' / 'superpixel_segments.png'}")
        print(f"  {out_dir / 'superpixel' / 'superpixel_drops.csv'}")
        print(f"  {out_dir / 'superpixel' / 'superpixel_drop_bar.png'}")
        print(f"  {out_dir / 'superpixel' / 'superpixel_overlays.png'}")
        if args.fg_bg_split:
            print(f"\nForeground vs Background Analysis:")
            print(f"  {out_dir / 'superpixel' / 'foreground_background_segmentation.png'}")
            print(f"  {out_dir / 'superpixel' / 'foreground_vs_background_analysis.png'}")
            print(f"  {out_dir / 'superpixel' / 'color_space_analysis.png'}")
            print(f"  {out_dir / 'superpixel' / 'color_distribution_across_superpixels.png'}")
            print(f"  {out_dir / 'superpixel' / 'color_distribution_explanation.txt'}")
            print(f"  {out_dir / 'superpixel' / 'foreground_background_summary.txt'}")


if __name__ == "__main__":
    main()
