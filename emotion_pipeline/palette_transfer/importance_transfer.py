"""
Emotion-aware palette transfer using color importance analysis.

Two transfer modes:
1. GLOBAL: Uses global color importance scores to select top-K colors from emotion palette
2. REGIONAL: Uses superpixel-based regional importance to recolor regions adaptively
"""

import numpy as np
import torch
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import torchvision.transforms.functional as TF
from skimage.color import rgb2lab, lab2rgb, rgb2hsv
from skimage.segmentation import slic
from sklearn.cluster import AgglomerativeClustering
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin

from ..superpixel_extractor import SuperpixelPaletteExtractor


class GlobalColorImportancePaletteTransfer:
    """Transfer based on global color importance: select emotionally impactful colors."""
    
    def __init__(self, palette_rgb, global_importance_scores, target_emotion=None):
        """
        Args:
            palette_rgb: (K, 3) RGB color palette
            global_importance_scores: (K,) importance score for each color (higher = more important)
            target_emotion: Emotion name for reference
        """
        self.palette_rgb = palette_rgb  # (K, 3)
        self.global_scores = np.array(global_importance_scores)
        self.target_emotion = target_emotion
        # Sort by importance (descending)
        self.sorted_indices = np.argsort(-np.abs(self.global_scores))
        
    def transfer(self, image_path, source_emotion_palette, source_importance_scores, 
                 top_k=5, output_path=None):
        """
        Transfer colors from source emotion to target emotion based on importance.
        
        Args:
            image_path: Path to input image
            source_emotion_palette: (C, 3) Source emotion palette
            source_importance_scores: (C,) Source importance scores
            top_k: Use top K most important colors from target emotion
            output_path: Where to save result
        """
        # Load image
        img = Image.open(image_path).convert("RGB")
        rgb = np.asarray(img).astype(np.float32) / 255.0
        lab = rgb2lab(rgb)
        
        # Get top-k most important colors from both palettes
        target_top_indices = self.sorted_indices[:top_k]
        source_top_indices = np.argsort(-np.abs(source_importance_scores))[:top_k]
        
        target_top_colors_lab = rgb2lab(self.palette_rgb[target_top_indices].reshape(-1, 1, 3)).squeeze(1)
        source_top_colors_lab = rgb2lab(source_emotion_palette[source_top_indices].reshape(-1, 1, 3)).squeeze(1)
        
        # Map source colors to target colors by similarity
        color_mapping = {}
        for src_idx, src_color_lab in enumerate(source_top_colors_lab):
            # Find closest target color in LAB space
            distances = np.linalg.norm(target_top_colors_lab - src_color_lab, axis=1)
            best_target_idx = np.argmin(distances)
            color_mapping[src_idx] = best_target_idx
        
        # Posterize image to source palette
        h, w = lab.shape[:2]
        lab_flat = lab.reshape(-1, 3)
        source_lab = rgb2lab(source_emotion_palette.reshape(-1, 1, 3)).squeeze(1)
        
        distances = np.linalg.norm(lab_flat[:, None, :] - source_lab[None, :, :], axis=2)  # (N, C)
        source_labels = np.argmin(distances, axis=1).reshape(h, w)
        
        # Apply color mapping
        result_lab = lab.copy()
        for src_idx, target_idx in color_mapping.items():
            mask = source_labels == src_idx
            target_color_lab = target_top_colors_lab[target_idx]
            result_lab[mask] = target_color_lab
        
        result_rgb = np.clip(lab2rgb(result_lab), 0, 1)
        result_img = Image.fromarray((result_rgb * 255).astype(np.uint8))
        
        if output_path:
            result_img.save(output_path)
        
        return result_img


class RegionalColorImportancePaletteTransfer:
    """Transfer based on regional/superpixel importance: adapt colors per region."""
    
    def __init__(self, palette_rgb, regional_importance_map=None, n_segments=80, n_clusters=12):
        """
        Args:
            palette_rgb: (K, 3) RGB color palette
            regional_importance_map: Dict mapping superpixel_id to importance score
            n_segments: SLIC superpixel count
            n_clusters: Merged region count
        """
        self.palette_rgb = palette_rgb
        self.regional_importance_map = regional_importance_map or {}
        self.n_segments = n_segments
        self.n_clusters = n_clusters
        self.extractor = SuperpixelPaletteExtractor(
            n_segments=n_segments,
            n_clusters=n_clusters,
            compactness=8.0
        )
    
    def compute_regional_importance(self, image_path, model, device, head="emotion", target_class=None):
        """
        Compute importance score for each superpixel region using model ablation.
        
        Args:
            image_path: Path to input image
            model: Emotion recognition model
            device: Torch device
            head: Analysis head ("emotion" or "va")
            target_class: Target class for emotion analysis
        """
        from ..run_color_importance import (
            build_eval_transform, build_tensor_transform, evaluate_model
        )
        
        img = Image.open(image_path).convert("RGB")

        # IMPORTANT: compute superpixels on the original image resolution (so importance-map keys
        # match the segmentation used during transfer()).
        rgb = np.asarray(img).astype(np.float32) / 255.0
        lab = rgb2lab(rgb)

        rgb_tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).float()
        _, _, _, _, segments, _ = self.extractor.extract_palette(rgb_tensor)

        pre_tf = build_eval_transform(224)
        tensor_tf = build_tensor_transform()
        base_tensor = tensor_tf(pre_tf(img)).unsqueeze(0)
        baseline_score, target_or_idx = evaluate_model(
            model, device, base_tensor, head, target_class, None
        )
        
        # Compute drop for each superpixel
        unique_ids = np.unique(segments)
        regional_importance = {}
        
        for seg_id in unique_ids:
            mask = segments == seg_id
            lab_masked = lab.copy()
            lab_masked[mask, 1] = 0  # Remove chroma
            lab_masked[mask, 2] = 0
            rgb_masked = np.clip(lab2rgb(lab_masked), 0, 1)

            masked_pil = Image.fromarray((rgb_masked * 255).astype(np.uint8))
            masked_tensor = tensor_tf(pre_tf(masked_pil)).unsqueeze(0)
            masked_score, _ = evaluate_model(
                model, device, masked_tensor, head, target_or_idx if head == "emotion" else None, None
            )
            drop = baseline_score - masked_score
            regional_importance[int(seg_id)] = float(drop)
        
        self.regional_importance_map = regional_importance
        return regional_importance
    
    def transfer(self, image_path, source_emotion_palette, source_regional_importance,
                 target_emotion_palette, target_regional_importance, output_path=None):
        """
        Transfer colors region-by-region based on importance weights.
        
        Args:
            image_path: Path to input image
            source_emotion_palette: (C, 3) Source palette
            source_regional_importance: dict of regional scores
            target_emotion_palette: (C, 3) Target palette
            target_regional_importance: dict of regional scores
            output_path: Output path
        """
        img = Image.open(image_path).convert("RGB")
        rgb = np.asarray(img).astype(np.float32) / 255.0
        lab = rgb2lab(rgb)
        
        # Extract target image superpixels
        rgb_tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).float()
        _, _, _, _, segments, _ = self.extractor.extract_palette(rgb_tensor)
        
        # Posterize to source palette
        h, w = lab.shape[:2]
        lab_flat = lab.reshape(-1, 3)
        source_lab = rgb2lab(source_emotion_palette.reshape(-1, 1, 3)).squeeze(1)
        
        distances = np.linalg.norm(lab_flat[:, None, :] - source_lab[None, :, :], axis=2)
        source_labels = np.argmin(distances, axis=1).reshape(h, w)
        
        # For each superpixel, select best target color based on regional importance
        result_lab = lab.copy()
        unique_segments = np.unique(segments)
        
        for seg_id in unique_segments:
            mask = segments == seg_id
            seg_importance = target_regional_importance.get(int(seg_id), 0.0)
            
            # Dominant source color in this region
            region_source_labels = source_labels[mask]
            dominant_source = np.bincount(region_source_labels).argmax()
            
            # Map to best target color (weighted by regional importance)
            # High importance → choose more saturated/impactful target colors
            # Low importance → choose neutral colors
            if abs(seg_importance) > 0.05:  # Significant region
                # Weight by importance - more important regions get stronger colors
                target_color_idx = min(len(target_emotion_palette) - 1, 
                                     int((abs(seg_importance) / 0.2) * len(target_emotion_palette)))
            else:
                target_color_idx = len(target_emotion_palette) // 2  # Neutral
            
            target_color_lab = rgb2lab(target_emotion_palette[target_color_idx].reshape(1, 1, 3))[0, 0]
            result_lab[mask] = target_color_lab
        
        result_rgb = np.clip(lab2rgb(result_lab), 0, 1)
        result_img = Image.fromarray((result_rgb * 255).astype(np.uint8))
        
        if output_path:
            result_img.save(output_path)
        
        return result_img


def run_transfer_with_importance(
    cfg, model, image_path, source_emotion_name, target_emotion_name,
    emotion_palettes, emotion_importance_scores, emotion_regional_importance,
    output_dir, transfer_mode="global", **kwargs
):
    """
    High-level function to run emotion-aware palette transfer using importance.
    
    Args:
        cfg: Config object
        model: Emotion recognition model
        image_path: Input image
        source_emotion_name: Source emotion (e.g., "joy")
        target_emotion_name: Target emotion (e.g., "sadness")
        emotion_palettes: Dict[emotion_name -> (K, 3) palette]
        emotion_importance_scores: Dict[emotion_name -> (K,) scores]
        emotion_regional_importance: Dict[emotion_name -> dict[seg_id -> score]]
        output_dir: Output directory
        transfer_mode: "global" or "regional"
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if transfer_mode == "global":
        transfer_obj = GlobalColorImportancePaletteTransfer(
            emotion_palettes[target_emotion_name],
            emotion_importance_scores[target_emotion_name],
            target_emotion=target_emotion_name
        )
        result = transfer_obj.transfer(
            image_path,
            emotion_palettes[source_emotion_name],
            emotion_importance_scores[source_emotion_name],
            top_k=kwargs.get("top_k", 5),
            output_path=output_dir / f"transfer_global_{source_emotion_name}_to_{target_emotion_name}.png"
        )
    else:  # regional
        transfer_obj = RegionalColorImportancePaletteTransfer(
            emotion_palettes[target_emotion_name],
            regional_importance_map=emotion_regional_importance.get(target_emotion_name, {}),
            n_segments=kwargs.get("n_segments", 80),
            n_clusters=kwargs.get("n_clusters", 12)
        )
        result = transfer_obj.transfer(
            image_path,
            emotion_palettes[source_emotion_name],
            emotion_regional_importance.get(source_emotion_name, {}),
            emotion_palettes[target_emotion_name],
            emotion_regional_importance.get(target_emotion_name, {}),
            output_path=output_dir / f"transfer_regional_{source_emotion_name}_to_{target_emotion_name}.png"
        )
    
    return result


def save_multi_emotion_preview(output_dir: Path, rgb_out_list: list[np.ndarray], labels: list[str], prefix: str = "transfer"):
    """
    Create and save a composite image showing multiple emotion transfers.
    
    Args:
        output_dir: Directory to save the composite preview
        rgb_out_list: List of (H, W, 3) RGB arrays [0..1]
        labels: Emotion labels for each transfer
        prefix: Prefix for the output filename
    """
    if not rgb_out_list:
        return
    
    # Convert to PIL images
    images = [Image.fromarray((rgb * 255).astype(np.uint8)) for rgb in rgb_out_list]
    w, h = images[0].size
    
    # Create canvas with space for text labels below
    text_height = 40
    preview = Image.new("RGB", (w * len(images), h + text_height), color=(255, 255, 255))
    
    # Paste images horizontally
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
        draw.text((x, y), label, fill=(0, 0, 0), font=font, anchor="mm")
    
    out_path = output_dir / f"{prefix}_all_emotions_preview.png"
    preview.save(out_path)
    return out_path


def run_transfer_global_multi_preview(
    image_path: Path,
    source_emotion: str,
    target_emotions: list[str],
    emotion_palettes: dict,
    emotion_global_importance: dict,
    output_dir: Path,
    top_k: int = 5,
):
    """
    Generate global importance transfers for all target emotions and save as composite image.
    
    Args:
        image_path: Path to input image
        source_emotion: Source emotion name
        target_emotions: List of target emotion names
        emotion_palettes: Dict mapping emotion -> (K, 3) RGB palette
        emotion_global_importance: Dict mapping emotion -> (K,) importance scores
        output_dir: Output directory for composite preview
        top_k: Number of top colors to use for transfer
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    rgb_out_list = []
    labels = []
    
    # Prepare source emotion data (fallback if the requested source isn't available)
    if source_emotion not in emotion_palettes:
        candidates = [e for e in target_emotions if e in emotion_palettes]
        if candidates:
            fallback = candidates[0]
        else:
            fallback = sorted(emotion_palettes.keys())[0]
        print(f"Warning: Source emotion '{source_emotion}' not found in palettes; using '{fallback}' as source")
        source_emotion = fallback
    
    source_palette = emotion_palettes[source_emotion]
    source_importance = emotion_global_importance.get(source_emotion, np.ones(len(source_palette)))
    
    # Load image once
    img = Image.open(image_path).convert("RGB")
    
    # Process each target emotion
    for target_emotion in target_emotions:
        if target_emotion.lower() == source_emotion.lower():
            continue
        
        if target_emotion not in emotion_palettes:
            print(f"Skipping {target_emotion}: not found in palettes")
            continue
        
        target_palette = emotion_palettes[target_emotion]
        target_importance = emotion_global_importance.get(target_emotion, np.ones(len(target_palette)))
        
        # Perform transfer
        try:
            transfer_obj = GlobalColorImportancePaletteTransfer(
                palette_rgb=target_palette,
                global_importance_scores=target_importance,
                target_emotion=target_emotion
            )
            result_img = transfer_obj.transfer(
                image_path=image_path,
                source_emotion_palette=source_palette,
                source_importance_scores=source_importance,
                top_k=top_k,
                output_path=None  # Don't save individual files
            )
            rgb_out = np.asarray(result_img).astype(np.float32) / 255.0
            rgb_out_list.append(rgb_out)
            labels.append(target_emotion)
        except Exception as e:
            print(f"Failed to transfer to {target_emotion}: {str(e)}")
    
    # Save composite preview
    if rgb_out_list:
        out_path = save_multi_emotion_preview(output_dir, rgb_out_list, labels, prefix="transfer_global")
        print(f"✓ Composite preview saved: {out_path}")
        return out_path
    return None


def run_transfer_regional_multi_preview(
    image_path: Path,
    source_emotion: str,
    target_emotions: list[str],
    emotion_palettes: dict,
    emotion_regional_importance: dict,
    output_dir: Path,
    n_segments: int = 80,
    n_clusters: int = 12,
):
    """
    Generate regional importance transfers for all target emotions and save as composite image.
    
    Args:
        image_path: Path to input image
        source_emotion: Source emotion name
        target_emotions: List of target emotion names
        emotion_palettes: Dict mapping emotion -> (K, 3) RGB palette
        emotion_regional_importance: Dict mapping emotion -> dict of regional scores
        output_dir: Output directory for composite preview
        n_segments: SLIC superpixel count
        n_clusters: Merged region count
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    rgb_out_list = []
    labels = []
    
    # Prepare source emotion data (fallback if the requested source isn't available)
    if source_emotion not in emotion_palettes:
        candidates = [e for e in target_emotions if e in emotion_palettes]
        if candidates:
            fallback = candidates[0]
        else:
            fallback = sorted(emotion_palettes.keys())[0]
        print(f"Warning: Source emotion '{source_emotion}' not found in palettes; using '{fallback}' as source")
        source_emotion = fallback
    
    source_palette = emotion_palettes[source_emotion]
    source_regional_imp = emotion_regional_importance.get(source_emotion, {})
    
    # Process each target emotion
    for target_emotion in target_emotions:
        if target_emotion.lower() == source_emotion.lower():
            continue
        
        if target_emotion not in emotion_palettes:
            print(f"Skipping {target_emotion}: not found in palettes")
            continue
        
        target_palette = emotion_palettes[target_emotion]
        target_regional_imp = emotion_regional_importance.get(target_emotion, {})
        
        # Perform transfer
        try:
            transfer_obj = RegionalColorImportancePaletteTransfer(
                palette_rgb=target_palette,
                regional_importance_map=target_regional_imp,
                n_segments=n_segments,
                n_clusters=n_clusters
            )
            result_img = transfer_obj.transfer(
                image_path=image_path,
                source_emotion_palette=source_palette,
                source_regional_importance=source_regional_imp,
                target_emotion_palette=target_palette,
                target_regional_importance=target_regional_imp,
                output_path=None  # Don't save individual files
            )
            rgb_out = np.asarray(result_img).astype(np.float32) / 255.0
            rgb_out_list.append(rgb_out)
            labels.append(target_emotion)
        except Exception as e:
            print(f"Failed to transfer to {target_emotion}: {str(e)}")
    
    # Save composite preview
    if rgb_out_list:
        out_path = save_multi_emotion_preview(output_dir, rgb_out_list, labels, prefix="transfer_regional")
        print(f"✓ Composite preview saved: {out_path}")
        return out_path
    return None
