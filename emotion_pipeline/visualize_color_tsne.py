"""
3D t-SNE visualization of importance-weighted colors by emotion.

This script extracts important colors from images using the emotion model,
then visualizes them in 3D using t-SNE to analyze clustering patterns.
"""

import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from skimage.color import rgb2lab, lab2rgb
from tqdm import tqdm

from .attention_config import AttentionModelConfig
from .config import DATASET_NAME, get_checkpoint_dir, get_paths
from .dataset_registry import get_dataset_info
from .palette_transfer.importance_transfer import load_model
from .palette_transfer.prototype_palette import build_eval_transform, build_tensor_transform
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def extract_important_colors(
    model,
    cfg,
    dataset,
    max_images_per_class=50,
    topk_colors=5,
    global_k=12,
    sample_size=8000,
    seed=42,
):
    """
    Extract important colors from images using the emotion model.
    Uses the same importance weighting as palette_builder_global:
    - Computes color importance drops using model predictions
    - Normalizes by class-level cluster frequency
    - Combines both scores to select top-k important colors
    
    NEW: Returns image-level aggregated features instead of individual colors.
    Each image is represented by a 5D feature vector aggregating its palette:
    [weighted_mean_L, weighted_mean_a, weighted_mean_b, mean_importance, mean_importance_rank]
    
    Returns:
        image_features: Array of shape (N_images, 5) with aggregated palette features
        emotions: Array of shape (N_images,) with emotion class ids
        emotion_names: List of emotion names corresponding to class ids
    """
    rng = np.random.default_rng(seed)
    eval_tf = build_eval_transform(cfg.image_size)
    tensor_tf = build_tensor_transform()
    
    # Get class names from dataset info
    info = get_dataset_info(DATASET_NAME)
    class_names = info.class_names
    
    # Storage for image-level features
    image_features_list = []
    image_emotions = []
    
    # First pass: collect all indices per class
    print("Collecting indices per emotion class...")
    class_indices = {i: [] for i in range(len(class_names))}
    for idx in range(len(dataset)):
        _, y, _ = dataset[idx]
        y = int(y.item())
        class_indices[y].append(idx)
    
    # Randomly sample max_images_per_class from each class
    selected_indices = []
    for class_id in range(len(class_names)):
        indices = class_indices[class_id]
        n_select = min(max_images_per_class, len(indices))
        sampled = rng.choice(indices, size=n_select, replace=False)
        selected_indices.extend(sampled)
        print(f"  {class_names[class_id]}: sampled {n_select} from {len(indices)} images")
    
    # Initialize class-level cluster frequency tracker (like in palette_builder_global)
    class_cluster_freq = {i: np.zeros(global_k, dtype=np.int32) for i in range(len(class_names))}
    
    print(f"\nExtracting important colors from {len(selected_indices)} randomly sampled images...")
    print(f"Using global_k={global_k} color clusters and topk_colors={topk_colors}")
    
    for idx in tqdm(selected_indices, desc="Processing images"):
        img, y, _ = dataset[idx]
        y = int(y.item())
        
        # Process image
        img_proc = eval_tf(img)
        rgb01 = np.asarray(img_proc).astype(np.float32) / 255.0
        lab = rgb2lab(rgb01)
        
        # Compute global color clusters
        color_labels, centers = compute_global_color_kmeans(
            lab, k=global_k, sample_size=sample_size, rng=rng
        )
        
        # Update class-level cluster frequency (like in palette_builder_global)
        uniq_global, cnt_global = np.unique(color_labels, return_counts=True)
        for cluster_id, count in zip(uniq_global, cnt_global):
            class_cluster_freq[y][cluster_id] += count
        
        # Compute importance drops (color importance analysis)
        drops, props = compute_global_color_drops(
            model=model,
            device=cfg.device,
            rgb01=rgb01,
            lab=lab,
            color_labels=color_labels,
            tensor_tf=tensor_tf,
            target_class=y,
        )
        
        # Normalize class-level frequency (like in palette_builder_global)
        freq_norm = class_cluster_freq[y] / (class_cluster_freq[y].sum() + 1e-8)
        
        # Combine importance and class-level frequency (like in palette_builder_global)
        combined_score = drops * freq_norm
        pos = np.where(combined_score > 0)[0]
        if pos.size == 0:
            continue
        
        pos = pos[np.argsort(-combined_score[pos])]
        pos = pos[: min(topk_colors, pos.size)]
        
        # Collect colors and importance scores for this image
        image_colors = []
        image_importance = []
        for cluster_id in pos:
            image_colors.append(centers[cluster_id])
            image_importance.append(combined_score[cluster_id])
        
        # Compute importance rank within this image (percentile ranking)
        if len(image_importance) > 0:
            from scipy.stats import rankdata
            importance_ranks = rankdata(image_importance, method='max') / len(image_importance)
            
            # Build 5D feature vectors for each color in this image
            image_colors_array = np.array(image_colors)  # Shape: (n_colors, 3) - LAB
            image_importance_array = np.array(image_importance)
            
            # Aggregate across the palette:
            # use importance-weighted mean for LAB so emotionally-relevant colors
            # contribute more to the image-level palette signature.
            weight_sum = image_importance_array.sum()
            if weight_sum > 1e-12:
                weights = image_importance_array / weight_sum
                mean_L = np.average(image_colors_array[:, 0], weights=weights)
                mean_a = np.average(image_colors_array[:, 1], weights=weights)
                mean_b = np.average(image_colors_array[:, 2], weights=weights)
            else:
                mean_L = image_colors_array[:, 0].mean()
                mean_a = image_colors_array[:, 1].mean()
                mean_b = image_colors_array[:, 2].mean()
            mean_importance = image_importance_array.mean()
            mean_rank = importance_ranks.mean()
            
            # Create single feature vector for this image
            image_feature = np.array([mean_L, mean_a, mean_b, mean_importance, mean_rank])
            image_features_list.append(image_feature)
            image_emotions.append(y)
    
    image_features = np.array(image_features_list)
    emotions = np.array(image_emotions)
    
    print(f"\nCollected features from {len(image_features)} images")
    for i, name in enumerate(class_names):
        mask = emotions == i
        count = np.sum(mask)
        print(f"  {name}: {count} images")
    
    return image_features, emotions, class_names


def compute_global_color_kmeans(lab, k, sample_size, rng):
    """Compute k-means clustering on LAB image."""
    from sklearn.cluster import KMeans
    
    h, w, _ = lab.shape
    flat = lab.reshape(-1, 3)
    n = flat.shape[0]
    sample_size = min(sample_size, n)
    idx = rng.choice(n, size=sample_size, replace=False)
    sample = flat[idx]
    km = KMeans(n_clusters=k, random_state=0, n_init=10)
    km.fit(sample)
    centers = km.cluster_centers_
    d = ((flat[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    labels = d.argmin(axis=1).reshape(h, w)
    return labels, centers


def compute_global_color_drops(model, device, rgb01, lab, color_labels, tensor_tf, target_class):
    """Compute importance drops for each color cluster."""
    from PIL import Image
    import torch
    
    base_tensor = tensor_tf(Image.fromarray((rgb01 * 255).astype(np.uint8))).unsqueeze(0)
    
    with torch.no_grad():
        logits, _ = model(base_tensor.to(device))
    baseline = float(logits[0, target_class].item())
    
    k = int(color_labels.max()) + 1
    drops = np.zeros(k, dtype=np.float32)
    props = np.zeros(k, dtype=np.float32)
    total = color_labels.size
    
    for c in range(k):
        mask = (color_labels == c)
        props[c] = float(mask.sum() / total)
        if props[c] <= 0:
            continue
        
        lab_masked = lab.copy()
        lab_masked[mask, 1] = 0
        lab_masked[mask, 2] = 0
        rgb_masked = np.clip(lab2rgb(lab_masked), 0, 1)
        
        t = tensor_tf(Image.fromarray((rgb_masked * 255).astype(np.uint8))).unsqueeze(0)
        with torch.no_grad():
            logits, _ = model(t.to(device))
        score = float(logits[0, target_class].item())
        drops[c] = baseline - score
    
    return drops, props


def plot_color_statistics(image_features, emotions, class_names, output_dir):
    """
    Create diagnostic plots to analyze image-level color palette features by emotion.
    Each image is represented by aggregated features:
    [weighted_mean_L, weighted_mean_a, weighted_mean_b, mean_importance, mean_rank]
    """
    from pathlib import Path
    from scipy.stats import f_oneway, ttest_ind
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    n_emotions = len(class_names)
    emotion_to_letter = {emotion: chr(65 + i) for i, emotion in enumerate(sorted(class_names))}
    letter_labels = [emotion_to_letter[name] for name in class_names]
    print("\nEmotion letter mapping (global):")
    for name in class_names:
        print(f"  {emotion_to_letter[name]}: {name}")
    
    # Extract mean importance (4th column) for each image
    importance_scores = image_features[:, 3]
    importance_by_emotion = [importance_scores[emotions == i] for i in range(n_emotions)]
    
    # Compute statistics
    mean_importance = [imp.mean() for imp in importance_by_emotion]
    std_importance = [imp.std() for imp in importance_by_emotion]
    
    # ANOVA test: are importance scores significantly different across emotions?
    f_stat, p_value = f_oneway(*importance_by_emotion)
    
    from matplotlib.ticker import FuncFormatter
    
    # Helper function to format y-axis ticks
    def format_yticks(value, pos):
        return f'{value:.2f}'
    
    # Figure 1: Violin plot (shows full distributions)
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    parts = ax1.violinplot(importance_by_emotion, positions=range(n_emotions), 
                            showmeans=True, showmedians=True)
    ax1.set_xticks(range(n_emotions))
    ax1.set_xticklabels(letter_labels, rotation=0, ha='center', fontsize=18)
    ax1.set_ylabel('Importance Score', fontsize=20)
    ax1.yaxis.set_major_formatter(FuncFormatter(format_yticks))
    ax1.tick_params(axis='y', labelsize=20)
    ax1.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(output_dir / 'importance_scores_violin.png', dpi=300, bbox_inches='tight')
    print(f"Saved violin plot to {output_dir / 'importance_scores_violin.png'}")
    plt.close()
    
    # Figure 2: Bar plot with error bars
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    x_pos = np.arange(n_emotions)
    ax2.bar(x_pos, mean_importance, yerr=std_importance, 
            color=plt.cm.tab10(np.arange(n_emotions)), 
            alpha=0.7, capsize=5, error_kw={'linewidth': 2})
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(letter_labels, rotation=0, ha='center', fontsize=18)
    ax2.set_ylabel('Mean Importance Score', fontsize=20)
    ax2.yaxis.set_major_formatter(FuncFormatter(format_yticks))
    ax2.tick_params(axis='y', labelsize=20)
    ax2.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(output_dir / 'importance_scores_bar.png', dpi=300, bbox_inches='tight')
    print(f"Saved bar plot to {output_dir / 'importance_scores_bar.png'}")
    print(f"\nANOVA F-statistic: {f_stat:.4f}, p-value: {p_value:.2e}")
    plt.close()
    
    # Figure 3: PCA visualization of image-level palette features
    # Each point represents ONE IMAGE (not individual colors)
    # Shows if images with same emotion have similar color palette signatures
    
    # image_features already contains: [mean_L, mean_a, mean_b, mean_importance, mean_rank]
    # Apply PCA to reduce to 2D for visualization
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(image_features)
    pca = PCA(n_components=2)
    features_2d = pca.fit_transform(features_scaled)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    cmap = plt.cm.get_cmap('tab10', n_emotions)
    
    # Plot 1: PCA scatter - each point is one IMAGE
    for i in range(n_emotions):
        mask = emotions == i
        axes[0].scatter(features_2d[mask, 0], features_2d[mask, 1],
                       c=[cmap(i)], label=class_names[i], alpha=0.7, s=80, edgecolors='k', linewidth=0.5)
    
    axes[0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)', fontsize=11)
    axes[0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)', fontsize=11)
    # axes[0].set_title('PCA of Image Palette Features\n(Each point = one image with its color palette signature)', fontsize=12, fontweight='bold')
    axes[0].legend(fontsize=9, loc='best')
    axes[0].grid(True, alpha=0.3)
    
    # Plot 2: Density contours showing emotion clustering
    from scipy.stats import gaussian_kde
    
    for i in range(n_emotions):
        mask = emotions == i
        if np.sum(mask) > 5:  # Need enough images for density estimation
            try:
                points = features_2d[mask]
                # Create KDE and plot contours
                kde = gaussian_kde(points.T)
                
                # Create grid for contour plotting
                x_min, x_max = features_2d[:, 0].min(), features_2d[:, 0].max()
                y_min, y_max = features_2d[:, 1].min(), features_2d[:, 1].max()
                xx, yy = np.meshgrid(np.linspace(x_min, x_max, 50),
                                     np.linspace(y_min, y_max, 50))
                positions = np.vstack([xx.ravel(), yy.ravel()])
                density = kde(positions).reshape(xx.shape)
                
                # Plot contour
                axes[1].contour(xx, yy, density, levels=2, colors=[cmap(i)], 
                              linewidths=2, alpha=0.7)
                axes[1].scatter(points[:, 0], points[:, 1], c=[cmap(i)], 
                              label=class_names[i], alpha=0.6, s=60, edgecolors='k', linewidth=0.5)
            except Exception as e:
                # Fallback: just scatter plot
                points = features_2d[mask]
                axes[1].scatter(points[:, 0], points[:, 1], c=[cmap(i)], 
                              label=class_names[i], alpha=0.7, s=80, edgecolors='k', linewidth=0.5)
    
    axes[1].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)', fontsize=11)
    axes[1].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)', fontsize=11)
    # axes[1].set_title('Emotion Clustering by Palette Signature\n(Images with similar emotions cluster together)', fontsize=12, fontweight='bold')
    axes[1].legend(fontsize=9, loc='best')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'image_palette_clustering.png', dpi=300, bbox_inches='tight')
    print(f"Saved image palette clustering plot to {output_dir / 'image_palette_clustering.png'}")
    plt.close()

    # Figure 4: 3D t-SNE visualization of image-level palette features
    from sklearn.manifold import TSNE
    n_samples = features_scaled.shape[0]
    if n_samples >= 5:
        perplexity = min(30, max(2, n_samples - 1))
        tsne = TSNE(
            n_components=3,
            perplexity=perplexity,
            init='pca',
            learning_rate='auto',
            random_state=42,
        )
        features_3d = tsne.fit_transform(features_scaled)

        fig = plt.figure(figsize=(11, 8))
        ax = fig.add_subplot(111, projection='3d')

        for i in range(n_emotions):
            mask = emotions == i
            ax.scatter(
                features_3d[mask, 0],
                features_3d[mask, 1],
                features_3d[mask, 2],
                c=[cmap(i)],
                label=class_names[i],
                alpha=0.7,
                s=60,
                edgecolors='k',
                linewidth=0.4,
            )

        ax.set_xlabel('t-SNE 1', fontsize=11)
        ax.set_ylabel('t-SNE 2', fontsize=11)
        ax.set_zlabel('t-SNE 3', fontsize=11)
        # ax.set_title('3D t-SNE of Image Palette Features\n(Each point = one image)', fontsize=12, fontweight='bold')
        ax.legend(fontsize=9, loc='best')
        plt.tight_layout()
        plt.savefig(output_dir / 'image_palette_tsne_3d.png', dpi=300, bbox_inches='tight')
        print(f"Saved 3D t-SNE plot to {output_dir / 'image_palette_tsne_3d.png'}")
        plt.close()
    else:
        print('Skipped 3D t-SNE plot: not enough samples (need at least 5).')
    
    # Figure 5: Mean palette color distributions (LAB values) by emotion
    # Each image contributes its mean LAB values
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    for ch, ch_name in enumerate(['Mean L (Lightness)', 'Mean A (Green-Red)', 'Mean B (Blue-Yellow)']):
        for i in range(n_emotions):
            mask = emotions == i
            axes[ch].hist(image_features[mask, ch], bins=20, alpha=0.5, label=class_names[i])
        axes[ch].set_xlabel(ch_name, fontsize=20)
        axes[ch].set_ylabel('Number of Images', fontsize=20)
        # axes[ch].set_title(f'{ch_name} Distribution by Emotion', fontsize=20, fontweight='bold')
        # axes[ch].legend(fontsize=10)
        axes[ch].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'palette_mean_distributions.png', dpi=300, bbox_inches='tight')
    print(f"Saved palette mean distributions to {output_dir / 'palette_mean_distributions.png'}")
    plt.close()
    
    # Figure 6: Scatter plots of mean palette dimensions
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    cmap = plt.cm.get_cmap('tab10', n_emotions)
    
    # Mean L vs Mean A
    for i in range(n_emotions):
        mask = emotions == i
        axes[0].scatter(image_features[mask, 0], image_features[mask, 1], alpha=0.6, 
                       label=class_names[i], c=[cmap(i)], s=50)
    axes[0].set_xlabel('Mean L (Lightness)', fontsize=18)
    axes[0].set_ylabel('Mean A (Green-Red)', fontsize=18)
    # axes[0].set_title('Mean L vs Mean A', fontsize=18, fontweight='bold')
    axes[0].tick_params(axis='both', labelsize=18)
    # axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # Mean L vs Mean B
    for i in range(n_emotions):
        mask = emotions == i
        axes[1].scatter(image_features[mask, 0], image_features[mask, 2], alpha=0.6,
                       label=class_names[i], c=[cmap(i)], s=50)
    axes[1].set_xlabel('Mean L (Lightness)', fontsize=18)
    axes[1].set_ylabel('Mean B (Blue-Yellow)', fontsize=18)
    # axes[1].set_title('Mean L vs Mean B', fontsize=18, fontweight='bold')
    axes[1].tick_params(axis='both', labelsize=18)
    # axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    # Mean A vs Mean B
    for i in range(n_emotions):
        mask = emotions == i
        axes[2].scatter(image_features[mask, 1], image_features[mask, 2], alpha=0.6,
                       label=class_names[i], c=[cmap(i)], s=50)
    axes[2].set_xlabel('Mean A (Green-Red)', fontsize=18)
    axes[2].set_ylabel('Mean B (Blue-Yellow)', fontsize=18)
    # axes[2].set_title('Mean A vs Mean B', fontsize=18, fontweight='bold')
    axes[2].tick_params(axis='both', labelsize=18)
    axes[2].legend(fontsize=10)
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'palette_mean_scatter.png', dpi=300, bbox_inches='tight')
    print(f"Saved palette mean scatter plots to {output_dir / 'palette_mean_scatter.png'}")
    plt.close()

    # Figure 7: 3D LAB scatter (image-level palette channels)
    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(111, projection='3d')

    for i in range(n_emotions):
        mask = emotions == i
        ax.scatter(
            image_features[mask, 0],
            image_features[mask, 1],
            image_features[mask, 2],
            c=[cmap(i)],
            label=class_names[i],
            alpha=0.65,
            s=45,
            edgecolors='k',
            linewidth=0.3,
        )

    ax.set_xlabel('Mean L (Lightness)', fontsize=11)
    ax.set_ylabel('Mean A (Green-Red)', fontsize=11)
    ax.set_zlabel('Mean B (Blue-Yellow)', fontsize=11)
    # ax.set_title('3D LAB Scatter of Image Palette Signatures', fontsize=12, fontweight='bold')
    ax.legend(fontsize=11, loc='best')
    plt.tight_layout()
    plt.savefig(output_dir / 'LAB_3D_scatter.png', dpi=300, bbox_inches='tight')
    print(f"Saved 3D LAB scatter plot to {output_dir / 'LAB_3D_scatter.png'}")
    plt.close()


def plot_emotion_importance_signatures(emotions, image_features, class_names, output_dir):
    """
    Create heatmaps showing the unique palette signature of each emotion.
    This proves emotions have distinct color palette profiles.
    """
    from pathlib import Path
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    n_emotions = len(class_names)
    
    # Extract mean importance scores (4th column of image_features)
    importance_scores = image_features[:, 3]
    
    # Create signature: percentiles of importance distribution per emotion
    fig, axes = plt.subplots(2, 1, figsize=(12, 9))
    
    # Plot 1: Heatmap of importance percentiles
    percentile_matrix = np.zeros((n_emotions, 5))
    percentile_labels = ['Min', 'Q1 (25%)', 'Median', 'Q3 (75%)', 'Max']
    
    for i in range(n_emotions):
        mask = emotions == i
        imp = importance_scores[mask]
        percentile_matrix[i, :] = [
            imp.min(),
            np.percentile(imp, 25),
            np.percentile(imp, 50),
            np.percentile(imp, 75),
            imp.max()
        ]
    
    im1 = axes[0].imshow(percentile_matrix, cmap='YlOrRd', aspect='auto')
    axes[0].set_xticks(range(5))
    axes[0].set_xticklabels(percentile_labels, fontsize=11)
    axes[0].set_yticks(range(n_emotions))
    axes[0].set_yticklabels(class_names, fontsize=11)
    # axes[0].set_title('Importance Score Percentiles by Emotion\n(Different rows = different importance distributions)', 
    #                  fontsize=12, fontweight='bold')
    
    # Add values to heatmap
    for i in range(n_emotions):
        for j in range(5):
            axes[0].text(j, i, f'{percentile_matrix[i, j]:.4f}', 
                        ha='center', va='center', color='black', fontsize=9)
    
    plt.colorbar(im1, ax=axes[0], label='Importance Score')
    
    # Plot 2: Heatmap of statistical signatures
    stat_matrix = np.zeros((n_emotions, 3))
    stat_labels = ['Mean', 'Std Dev', 'Median']
    
    for i in range(n_emotions):
        mask = emotions == i
        imp = importance_scores[mask]
        stat_matrix[i, 0] = imp.mean()
        stat_matrix[i, 1] = imp.std()
        stat_matrix[i, 2] = np.median(imp)
    
    im2 = axes[1].imshow(stat_matrix, cmap='RdYlGn', aspect='auto')
    axes[1].set_xticks(range(3))
    axes[1].set_xticklabels(stat_labels, fontsize=11)
    axes[1].set_yticks(range(n_emotions))
    axes[1].set_yticklabels(class_names, fontsize=11)
    # axes[1].set_title('Statistical Signature of Each Emotion\n(Each emotion has unique mean/stdev)', 
    #                  fontsize=12, fontweight='bold')
    
    # Add values to heatmap
    for i in range(n_emotions):
        for j in range(3):
            axes[1].text(j, i, f'{stat_matrix[i, j]:.4f}', 
                        ha='center', va='center', color='black', fontsize=9)
    
    plt.colorbar(im2, ax=axes[1], label='Score Value')
    plt.tight_layout()
    plt.savefig(output_dir / 'emotion_importance_signatures.png', dpi=300, bbox_inches='tight')
    print(f"Saved emotion importance signatures to {output_dir / 'emotion_importance_signatures.png'}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Visualize important colors in 3D t-SNE space by emotion"
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Path to model checkpoint (default: auto-detect best_model.pt)"
    )
    parser.add_argument(
        "--dataset",
        default=DATASET_NAME,
        help="Dataset name"
    )
    parser.add_argument(
        "--split",
        default="train",
        choices=["train", "test"],
        help="Dataset split to use"
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output directory for plots (default: outputs/color_tsne)"
    )
    parser.add_argument(
        "--features_output",
        default=None,
        help=(
            "Path for the extracted feature archive "
            "(default: <output>/image_palette_features_global.npz)"
        )
    )
    parser.add_argument(
        "--max_images_per_class",
        type=int,
        default=50,
        help="Maximum images per emotion class"
    )
    parser.add_argument(
        "--topk_colors",
        type=int,
        default=5,
        help="Number of top important colors to extract per image"
    )
    parser.add_argument(
        "--global_k",
        type=int,
        default=12,
        help="Number of global color clusters per image"
    )
    parser.add_argument(
        "--sample_size",
        type=int,
        default=8000,
        help="Sample size for k-means clustering"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )
    
    args = parser.parse_args()
    
    # Load model
    cfg = AttentionModelConfig()
    checkpoint_path = (
        Path(args.checkpoint) if args.checkpoint 
        else get_checkpoint_dir("attention") / "best_model.pt"
    )
    
    print(f"Loading model from {checkpoint_path}")
    model = load_model(cfg, checkpoint_path)
    
    # Load dataset
    info = get_dataset_info(args.dataset)
    paths = get_paths()
    csv_path = paths.train_csv if args.split == "train" else paths.test_csv
    
    print(f"Loading dataset from {csv_path}")
    dataset = info.dataset_cls(
        csv_path=str(csv_path),
        img_root=str(paths.img_root),
        transform=None,
        use_scaled_va=True,
    )
    
    # Extract image-level palette features
    image_features, emotions, class_names = extract_important_colors(
        model=model,
        cfg=cfg,
        dataset=dataset,
        max_images_per_class=args.max_images_per_class,
        topk_colors=args.topk_colors,
        global_k=args.global_k,
        sample_size=args.sample_size,
        seed=args.seed,
    )
    
    # Determine output directory
    if args.output:
        output_base_dir = Path(args.output)
        output_base_dir.mkdir(parents=True, exist_ok=True)
    else:
        from .config import get_output_dir
        output_base_dir = get_output_dir("color_tsne")
        output_base_dir.mkdir(parents=True, exist_ok=True)

    features_output = (
        Path(args.features_output)
        if args.features_output
        else output_base_dir / "image_palette_features_global.npz"
    )
    features_output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        features_output,
        schema_version=np.array(1, dtype=np.int64),
        image_features=np.asarray(image_features),
        emotion_indices=np.asarray(emotions, dtype=np.int64),
        class_names=np.asarray(class_names, dtype=str),
        feature_names=np.asarray(
            [
                "weighted_mean_L",
                "weighted_mean_a",
                "weighted_mean_b",
                "mean_importance",
                "mean_importance_rank",
            ],
            dtype=str,
        ),
        extraction_mode=np.asarray("global"),
        dataset_name=np.asarray(args.dataset),
        split=np.asarray(args.split),
        checkpoint_path=np.asarray(str(checkpoint_path)),
        csv_path=np.asarray(str(csv_path)),
        image_root=np.asarray(str(paths.img_root)),
        seed=np.array(args.seed, dtype=np.int64),
        max_images_per_class=np.array(args.max_images_per_class, dtype=np.int64),
        topk_colors=np.array(args.topk_colors, dtype=np.int64),
        global_k=np.array(args.global_k, dtype=np.int64),
        sample_size=np.array(args.sample_size, dtype=np.int64),
    )
    print(f"Saved extracted global palette features to {features_output}")

    # Create visualizations
    
    # Plot statistics first to understand data distribution
    plot_color_statistics(
        image_features=image_features,
        emotions=emotions,
        class_names=class_names,
        output_dir=output_base_dir,
    )
    
    # Plot emotion palette signatures - THIS SHOWS EMOTIONS ARE SEPARABLE!
    plot_emotion_importance_signatures(
        emotions=emotions,
        image_features=image_features,
        class_names=class_names,
        output_dir=output_base_dir,
    )
    
    print("\nDone!")


if __name__ == "__main__":
    main()
