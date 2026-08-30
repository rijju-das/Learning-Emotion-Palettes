"""
Build baseline color palettes (k-means and frequency-based) without importance weighting.
These serve as baselines to prove that importance-based learning matters.
"""
import argparse
import numpy as np
from pathlib import Path
from collections import Counter
from tqdm import tqdm

from emotion_pipeline.config import get_paths_for
from emotion_pipeline.dataset_registry import get_dataset_info
from emotion_pipeline.palette_transfer.importance_transfer import build_eval_transform
from skimage.color import rgb2lab
from sklearn.cluster import KMeans


def extract_colors_per_emotion(dataset, class_names, eval_transform, n_samples=500, seed=42, 
                               max_pixels_per_image=20000, max_pixels_per_class=20000):
    """
    Extract RGB colors from images grouped by emotion.
    Returns dict: emotion_name -> list of RGB colors
    """
    colors_by_emotion = {name: [] for name in class_names}
    
    indices_by_emotion = {}
    for idx in range(len(dataset)):
        img, y, _ = dataset[idx]
        y_int = int(y.item())
        emotion_name = class_names[y_int]
        if emotion_name not in indices_by_emotion:
            indices_by_emotion[emotion_name] = []
        indices_by_emotion[emotion_name].append(idx)
    
    # Sample images per emotion and extract colors
    rng = np.random.default_rng(seed)
    for emotion_name, indices in tqdm(indices_by_emotion.items(), desc="Extracting colors"):
        sampled_indices = rng.choice(
            indices, 
            size=min(len(indices), n_samples), 
            replace=False
        )
        
        total_pixels_for_class = 0
        for idx in sampled_indices:
            if total_pixels_for_class >= max_pixels_per_class:
                break
                
            img, _, _ = dataset[idx]
            img_proc = eval_transform(img)
            rgb01 = np.asarray(img_proc).astype(np.float32) / 255.0
            
            # Flatten and sample colors
            h, w, c = rgb01.shape
            rgb_flat = rgb01.reshape(-1, 3)
            
            # Limit pixels per image
            n_pixels = len(rgb_flat)
            if n_pixels > max_pixels_per_image:
                sampled_pixel_indices = rng.choice(n_pixels, size=max_pixels_per_image, replace=False)
                rgb_flat = rgb_flat[sampled_pixel_indices]
            
            # Limit total pixels per class
            available_budget = max_pixels_per_class - total_pixels_for_class
            if len(rgb_flat) > available_budget:
                rgb_flat = rgb_flat[:available_budget]
            
            colors_by_emotion[emotion_name].extend(rgb_flat)
            total_pixels_for_class += len(rgb_flat)
    
    # Convert to numpy and ensure correct shape
    for emotion_name in colors_by_emotion:
        colors_by_emotion[emotion_name] = np.array(colors_by_emotion[emotion_name], dtype=np.float32)
    
    return colors_by_emotion


def build_kmeans_prototypes(colors_by_emotion, n_colors=8, seed=42):
    """
    Build K-means based palettes (no importance).
    All colors have uniform importance weight (1/n_colors).
    """
    prototypes = {}
    
    for emotion_name, colors_rgb in tqdm(colors_by_emotion.items(), desc="K-means clustering"):
        if len(colors_rgb) == 0:
            print(f"  WARNING: No colors for {emotion_name}")
            continue
        
        # Cluster into k_colors groups
        kmeans = KMeans(n_clusters=n_colors, random_state=seed, n_init=10)
        kmeans.fit(colors_rgb)
        
        # Convert cluster centers from RGB to LAB
        centers_rgb = kmeans.cluster_centers_  # Shape: (n_colors, 3)
        centers_lab = rgb2lab(centers_rgb[np.newaxis, :, :]).squeeze(0)  # Shape: (n_colors, 3)
        
        # Uniform weights (all colors equally important)
        weights = np.ones(n_colors, dtype=np.float32) / n_colors
        
        # Dummy covariance (not used in transfer, but keep format consistent)
        cov_diag = np.ones(n_colors, dtype=np.float32)
        
        prototypes[emotion_name] = {
            "centers_lab": centers_lab,
            "weights": weights,
            "cov_diag": cov_diag,
        }
    
    return prototypes


def build_frequency_prototypes(colors_by_emotion, n_colors=8, grid_size=16):
    """
    Build frequency-based palettes: top-k most frequent colors.
    Uses color quantization (grid-based binning) to define "frequent colors".
    All colors have uniform importance weight (1/n_colors).
    """
    prototypes = {}
    
    for emotion_name, colors_rgb in tqdm(colors_by_emotion.items(), desc="Frequency binning"):
        if len(colors_rgb) == 0:
            print(f"  WARNING: No colors for {emotion_name}")
            continue
        
        # Quantize colors into a grid (grid_size^3 bins)
        quantized = (colors_rgb * (grid_size - 1)).astype(np.int32)
        quantized = np.clip(quantized, 0, grid_size - 1)
        
        # Convert to single index and count frequency
        flat_indices = (
            quantized[:, 0] * (grid_size ** 2) +
            quantized[:, 1] * grid_size +
            quantized[:, 2]
        )
        
        freq_counter = Counter(flat_indices)
        
        # Get top-k most frequent colors
        top_k_indices = freq_counter.most_common(n_colors)
        top_colors_quantized = []
        
        for idx, count in top_k_indices:
            # Dequantize
            r = (idx // (grid_size ** 2)) / (grid_size - 1)
            g = ((idx % (grid_size ** 2)) // grid_size) / (grid_size - 1)
            b = (idx % grid_size) / (grid_size - 1)
            top_colors_quantized.append([r, g, b])
        
        # Pad if fewer than n_colors found
        while len(top_colors_quantized) < n_colors:
            # Pad with mean color
            mean_color = colors_rgb.mean(axis=0)
            top_colors_quantized.append(mean_color)
        
        centers_rgb = np.array(top_colors_quantized[:n_colors], dtype=np.float32)
        
        # Convert to LAB
        centers_lab = rgb2lab(centers_rgb[np.newaxis, :, :]).squeeze(0)
        
        # Uniform weights
        weights = np.ones(n_colors, dtype=np.float32) / n_colors
        cov_diag = np.ones(n_colors, dtype=np.float32)
        
        prototypes[emotion_name] = {
            "centers_lab": centers_lab,
            "weights": weights,
            "cov_diag": cov_diag,
        }
    
    return prototypes


def save_prototypes(prototypes, class_names, output_path):
    """Save prototypes in NPZ format matching importance_transfer.py format."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    save_dict = {"class_names": class_names}
    
    for emotion_name, data in prototypes.items():
        save_dict[f"{emotion_name}_centers"] = data["centers_lab"]
        save_dict[f"{emotion_name}_weights"] = data["weights"]
        save_dict[f"{emotion_name}_cov_diag"] = data["cov_diag"]
    
    np.savez(output_path, **save_dict)
    print(f"Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Build baseline color prototypes (k-means and frequency).")
    parser.add_argument("--dataset", default="emoset_new")
    parser.add_argument("--split", choices=["train", "test"], default="train")  # Must match importance-based prototypes
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--n_samples_per_emotion", type=int, default=200)
    parser.add_argument("--n_colors", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_pixels_per_image", type=int, default=20000)
    parser.add_argument("--max_pixels_per_class", type=int, default=20000)
    
    args = parser.parse_args()
    
    # Setup paths
    info = get_dataset_info(args.dataset)
    paths = get_paths_for(args.dataset)
    csv_path = paths.train_csv if args.split == "train" else paths.test_csv
    
    output_dir = (
        Path(args.output_dir) 
        if args.output_dir 
        else Path("outputs") / args.dataset / "palette_prototypes"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load dataset
    print(f"Loading {args.dataset} ({args.split}) dataset...")
    dataset = info.dataset_cls(
        csv_path=str(csv_path),
        img_root=str(paths.img_root),
        transform=None,
        use_scaled_va=True,
    )
    class_names = info.class_names
    eval_tf = build_eval_transform(256)
    
    # Extract colors per emotion
    print(f"Extracting colors from {len(dataset)} images...")
    colors_by_emotion = extract_colors_per_emotion(
        dataset, class_names, eval_tf, 
        n_samples=args.n_samples_per_emotion,
        seed=args.seed,
        max_pixels_per_image=args.max_pixels_per_image,
        max_pixels_per_class=args.max_pixels_per_class
    )
    
    # Build k-means prototypes
    print(f"Building k-means prototypes (n_colors={args.n_colors})...")
    kmeans_prototypes = build_kmeans_prototypes(colors_by_emotion, n_colors=args.n_colors, seed=args.seed)
    save_prototypes(kmeans_prototypes, class_names, output_dir / "prototypes_baseline_kmeans.npz")
    
    # Build frequency prototypes
    print(f"Building frequency-based prototypes (n_colors={args.n_colors})...")
    freq_prototypes = build_frequency_prototypes(colors_by_emotion, n_colors=args.n_colors, grid_size=16)
    save_prototypes(freq_prototypes, class_names, output_dir / "prototypes_baseline_frequency.npz")
    
    print(f"\nBaseline prototypes created in: {output_dir}")
    print(f"  - prototypes_baseline_kmeans.npz")
    print(f"  - prototypes_baseline_frequency.npz")
    print("\nThese have uniform weights (1/{n_colors}) to serve as baselines.")


if __name__ == "__main__":
    main()
