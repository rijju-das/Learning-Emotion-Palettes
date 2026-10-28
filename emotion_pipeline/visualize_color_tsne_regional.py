"""
Regional visualization of importance-weighted colors by emotion.

This script extracts important colors from image regions (superpixels) using the emotion model,
then visualizes them to analyze regional clustering patterns.

Uses the same concept as palette_builder_regional:
- Extracts superpixels from images
- Computes per-superpixel color importance
- Aggregates importance across regions for each emotion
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
from .superpixel_extractor import SuperpixelPaletteExtractor
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def extract_important_colors_regional(
    model,
    cfg,
    dataset,
    max_images_per_class=50,
    topk_colors=5,
    n_segments=80,
    n_clusters=12,
    compactness=8.0,
    seed=42,
):
    """
    Extract important colors from image regions (superpixels) using the emotion model.
    Similar to palette_builder_regional but for visualization.
    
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
    
    # Initialize superpixel extractor
    extractor = SuperpixelPaletteExtractor(
        n_segments=n_segments,
        n_clusters=n_clusters,
        compactness=compactness,
    )
    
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
    
    print(f"\nExtracting regional important colors from {len(selected_indices)} randomly sampled images...")
    print(f"Using n_segments={n_segments}, n_clusters={n_clusters}, compactness={compactness}")
    
    for idx in tqdm(selected_indices, desc="Processing images (regional)"):
        img, y, _ = dataset[idx]
        y = int(y.item())
        
        # Process image
        img_proc = eval_tf(img)
        rgb01 = np.asarray(img_proc).astype(np.float32) / 255.0
        lab = rgb2lab(rgb01)
        
        # Extract superpixels and palette
        try:
            import torch
            
            # Convert to torch tensor for extract_palette
            img_tensor = torch.from_numpy(rgb01.transpose(2, 0, 1)).float()
            
            # Extract palette using SuperpixelPaletteExtractor
            lab_palette, hsv_palette, rgb_palette, impacts, merged_segments, posterized = extractor.extract_palette(img_tensor)
            
            # Get superpixel segments
            segments = merged_segments.numpy() if isinstance(merged_segments, torch.Tensor) else merged_segments
            
            # Compute importance for each superpixel
            n_superpixels = int(segments.max()) + 1
            superpixel_importance = np.zeros(n_superpixels, dtype=np.float32)
            superpixel_colors = []
            
            # Convert lab_palette to numpy
            lab_palette_np = lab_palette.numpy() if isinstance(lab_palette, torch.Tensor) else lab_palette
            
            # Baseline prediction with full image
            from PIL import Image
            img_pil = Image.fromarray((rgb01 * 255).astype(np.uint8))
            base_tensor = tensor_tf(img_pil).unsqueeze(0)
            with torch.no_grad():
                logits, _ = model(base_tensor.to(cfg.device))
            baseline = float(logits[0, y].item())
            
            # Compute importance for each superpixel region
            import torch
            for sp_id in range(n_superpixels):
                mask = (segments == sp_id)
                if not np.any(mask):
                    continue
                
                # Get color of this superpixel from palette
                if sp_id < len(lab_palette_np):
                    sp_color = lab_palette_np[sp_id]
                else:
                    # Fallback: compute mean color
                    sp_lab = lab[mask]
                    sp_color = sp_lab.mean(axis=0)
                
                superpixel_colors.append(sp_color)
                
                # Compute importance: remove this superpixel and check prediction change
                lab_masked = lab.copy()
                lab_masked[mask, 1] = 0  # Remove chromatic info
                lab_masked[mask, 2] = 0
                rgb_masked = np.clip(lab2rgb(lab_masked), 0, 1)
                
                from PIL import Image
                img_pil = Image.fromarray((rgb_masked * 255).astype(np.uint8))
                t = tensor_tf(img_pil).unsqueeze(0)
                
                with torch.no_grad():
                    logits, _ = model(t.to(cfg.device))
                score = float(logits[0, y].item())
                superpixel_importance[sp_id] = baseline - score
            
            if len(superpixel_colors) == 0:
                continue
            
            # Select top-k important superpixels
            pos = np.where(superpixel_importance > 0)[0]
            if pos.size == 0:
                # If no positive importance, use top-k by absolute importance
                pos = np.argsort(-np.abs(superpixel_importance))[:topk_colors]
            else:
                pos = pos[np.argsort(-superpixel_importance[pos])]
                pos = pos[: min(topk_colors, pos.size)]
            
            # Build image-level palette signature from selected superpixels
            image_colors = []
            image_importance = []
            for sp_id in pos:
                if sp_id < len(superpixel_colors):
                    image_colors.append(superpixel_colors[sp_id])
                    image_importance.append(superpixel_importance[sp_id])

            if len(image_importance) > 0:
                from scipy.stats import rankdata
                importance_ranks = rankdata(image_importance, method='max') / len(image_importance)

                image_colors_array = np.array(image_colors)
                image_importance_array = np.array(image_importance)

                # Importance-weighted LAB mean (use magnitude for stable non-negative weights)
                lab_weights = np.abs(image_importance_array)
                weight_sum = lab_weights.sum()
                if weight_sum > 1e-12:
                    lab_weights = lab_weights / weight_sum
                    mean_L = np.average(image_colors_array[:, 0], weights=lab_weights)
                    mean_a = np.average(image_colors_array[:, 1], weights=lab_weights)
                    mean_b = np.average(image_colors_array[:, 2], weights=lab_weights)
                else:
                    mean_L = image_colors_array[:, 0].mean()
                    mean_a = image_colors_array[:, 1].mean()
                    mean_b = image_colors_array[:, 2].mean()

                mean_importance = image_importance_array.mean()
                mean_rank = importance_ranks.mean()

                image_feature = np.array([mean_L, mean_a, mean_b, mean_importance, mean_rank])
                image_features_list.append(image_feature)
                image_emotions.append(y)
            
        except Exception as e:
            print(f"  Warning: Error processing image {idx}: {str(e)}")
            continue
    
    image_features = np.array(image_features_list)
    emotions = np.array(image_emotions)
    
    print(f"\nCollected features from {len(image_features)} images")
    for i, name in enumerate(class_names):
        mask = emotions == i
        count = np.sum(mask)
        print(f"  {name}: {count} images")
    
    return image_features, emotions, class_names


# Import visualization functions from the global script
def plot_color_statistics(image_features, emotions, class_names, output_dir):
    """
    Create diagnostic plots to analyze image-level color palette features by emotion (REGIONAL variant).
    Each image is represented by aggregated features:
    [weighted_mean_L, weighted_mean_a, weighted_mean_b, mean_importance, mean_rank]
    """
    from pathlib import Path
    from scipy.stats import f_oneway
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    n_emotions = len(class_names)
    emotion_to_letter = {emotion: chr(65 + i) for i, emotion in enumerate(sorted(class_names))}
    letter_labels = [emotion_to_letter[name] for name in class_names]
    print("\nEmotion letter mapping (regional):")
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
    plt.savefig(output_dir / 'importance_scores_violin_regional.png', dpi=300, bbox_inches='tight')
    print(f"Saved violin plot to {output_dir / 'importance_scores_violin_regional.png'}")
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
    plt.savefig(output_dir / 'importance_scores_bar_regional.png', dpi=300, bbox_inches='tight')
    print(f"Saved bar plot to {output_dir / 'importance_scores_bar_regional.png'}")
    print(f"\nANOVA F-statistic: {f_stat:.4f}, p-value: {p_value:.2e}")
    plt.close()
    
    # Figure 3: PCA visualization of image-level palette features
    # Each point represents ONE IMAGE (not individual colors)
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
    # axes[0].set_title('PCA of Regional Image Palette Features\n(Each point = one image)', fontsize=12, fontweight='bold')
    axes[0].legend(fontsize=9, loc='best')
    axes[0].grid(True, alpha=0.3)
    
    # Plot 2: Density contours
    from scipy.stats import gaussian_kde
    
    for i in range(n_emotions):
        mask = emotions == i
        if np.sum(mask) > 5:
            try:
                points = features_2d[mask]
                kde = gaussian_kde(points.T)
                
                x_min, x_max = features_2d[:, 0].min(), features_2d[:, 0].max()
                y_min, y_max = features_2d[:, 1].min(), features_2d[:, 1].max()
                xx, yy = np.meshgrid(np.linspace(x_min, x_max, 50),
                                     np.linspace(y_min, y_max, 50))
                positions = np.vstack([xx.ravel(), yy.ravel()])
                density = kde(positions).reshape(xx.shape)
                
                axes[1].contour(xx, yy, density, levels=2, colors=[cmap(i)], 
                              linewidths=2, alpha=0.7)
                axes[1].scatter(points[:, 0], points[:, 1], c=[cmap(i)], 
                              label=class_names[i], alpha=0.6, s=60, edgecolors='k', linewidth=0.5)
            except Exception as e:
                points = features_2d[mask]
                axes[1].scatter(points[:, 0], points[:, 1], c=[cmap(i)], 
                              label=class_names[i], alpha=0.7, s=80, edgecolors='k', linewidth=0.5)
    
    axes[1].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)', fontsize=11)
    axes[1].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)', fontsize=11)
    # axes[1].set_title('Regional Image Clustering by Palette Signature\n(Overlapping = similar profiles)', fontsize=12, fontweight='bold')
    axes[1].legend(fontsize=9, loc='best')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'image_palette_clustering_regional.png', dpi=300, bbox_inches='tight')
    print(f"Saved regional image palette clustering plot to {output_dir / 'image_palette_clustering_regional.png'}")
    plt.close()

    # Figure 4: 3D t-SNE visualization of image-level regional palette features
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
        # ax.set_title('3D t-SNE of Regional Image Palette Features\n(Each point = one image)', fontsize=12, fontweight='bold')
        ax.legend(fontsize=9, loc='best')
        plt.tight_layout()
        plt.savefig(output_dir / 'image_palette_tsne_3d_regional.png', dpi=300, bbox_inches='tight')
        print(f"Saved regional 3D t-SNE plot to {output_dir / 'image_palette_tsne_3d_regional.png'}")
        plt.close()
    else:
        print('Skipped regional 3D t-SNE plot: not enough samples (need at least 5).')
    
    # Figure 5: Mean palette color distributions (LAB values) by emotion
    # Each image contributes its weighted mean LAB values
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    for ch, ch_name in enumerate(['Mean L (Lightness)', 'Mean A (Green-Red)', 'Mean B (Blue-Yellow)']):
        for i in range(n_emotions):
            mask = emotions == i
            axes[ch].hist(image_features[mask, ch], bins=20, alpha=0.5, label=class_names[i])
        axes[ch].set_xlabel(ch_name, fontsize=20)
        axes[ch].set_ylabel('Number of Images', fontsize=20)
        # axes[ch].set_title(f'{ch_name} Distribution by Emotion (Regional)', fontsize=20, fontweight='bold')
        # axes[ch].legend(fontsize=10)
        axes[ch].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'palette_mean_distributions_regional.png', dpi=300, bbox_inches='tight')
    print(f"Saved palette mean distributions to {output_dir / 'palette_mean_distributions_regional.png'}")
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
    axes[0].tick_params(axis='both', labelsize=18)
    # axes[0].set_title('Mean L vs Mean A (Regional)', fontsize=12, fontweight='bold')
    # axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # Mean L vs Mean B
    for i in range(n_emotions):
        mask = emotions == i
        axes[1].scatter(image_features[mask, 0], image_features[mask, 2], alpha=0.6,
                       label=class_names[i], c=[cmap(i)], s=50)
    axes[1].set_xlabel('Mean L (Lightness)', fontsize=18)
    axes[1].set_ylabel('Mean B (Blue-Yellow)', fontsize=18)
    axes[1].tick_params(axis='both', labelsize=18)
    # axes[1].set_title('Mean L vs Mean B (Regional)', fontsize=18, fontweight='bold')
    # axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    # Mean A vs Mean B
    for i in range(n_emotions):
        mask = emotions == i
        axes[2].scatter(image_features[mask, 1], image_features[mask, 2], alpha=0.6,
                       label=class_names[i], c=[cmap(i)], s=50)
    axes[2].set_xlabel('Mean A (Green-Red)', fontsize=18)
    axes[2].set_ylabel('Mean B (Blue-Yellow)', fontsize=18)
    axes[2].tick_params(axis='both', labelsize=18)
    # axes[2].set_title('Mean A vs Mean B (Regional)', fontsize=18, fontweight='bold')
    axes[2].legend(fontsize=10)
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'palette_mean_scatter_regional.png', dpi=300, bbox_inches='tight')
    print(f"Saved palette mean scatter plots to {output_dir / 'palette_mean_scatter_regional.png'}")
    plt.close()

    # Figure 7: 3D LAB scatter (image-level regional palette channels)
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
    # ax.set_title('3D LAB Scatter of Regional Image Palette Signatures', fontsize=12, fontweight='bold')
    ax.legend(fontsize=11, loc='best')
    plt.tight_layout()
    plt.savefig(output_dir / 'LAB_3D_scatter_regional.png', dpi=300, bbox_inches='tight')
    print(f"Saved regional 3D LAB scatter plot to {output_dir / 'LAB_3D_scatter_regional.png'}")
    plt.close()


def plot_emotion_importance_signatures(emotions, image_features, class_names, output_dir):
    """
    Create heatmaps showing the unique regional importance 'signature' of each emotion.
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
    # axes[0].set_title('Regional Importance Score Percentiles by Emotion\n(Different rows = different regional importance distributions)', 
    #                  fontsize=12, fontweight='bold')
    
    # Add values to heatmap
    for i in range(n_emotions):
        for j in range(5):
            axes[0].text(j, i, f'{percentile_matrix[i, j]:.4f}', 
                        ha='center', va='center', color='black', fontsize=9)
    
    plt.colorbar(im1, ax=axes[0], label='Regional Importance Score')
    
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
    # axes[1].set_title('Regional Statistical Signature of Each Emotion\n(Each emotion has unique regional mean/stdev)', 
    #                  fontsize=12, fontweight='bold')
    
    # Add values to heatmap
    for i in range(n_emotions):
        for j in range(3):
            axes[1].text(j, i, f'{stat_matrix[i, j]:.4f}', 
                        ha='center', va='center', color='black', fontsize=9)
    
    plt.colorbar(im2, ax=axes[1], label='Regional Score Value')
    plt.tight_layout()
    plt.savefig(output_dir / 'emotion_importance_signatures_regional.png', dpi=300, bbox_inches='tight')
    print(f"Saved regional emotion importance signatures to {output_dir / 'emotion_importance_signatures_regional.png'}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Visualize important colors from image regions by emotion (Regional variant)"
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
        help="Output directory for plots (default: outputs/color_tsne_regional)"
    )
    parser.add_argument(
        "--features_output",
        default=None,
        help=(
            "Path for the extracted feature archive "
            "(default: <output>/image_palette_features_regional.npz)"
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
        help="Number of top important regions to extract per image"
    )
    parser.add_argument(
        "--n_segments",
        type=int,
        default=80,
        help="Number of superpixel segments"
    )
    parser.add_argument(
        "--n_clusters",
        type=int,
        default=12,
        help="Number of color clusters per superpixel"
    )
    parser.add_argument(
        "--compactness",
        type=float,
        default=8.0,
        help="Superpixel compactness parameter"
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
    
    # Extract image-level palette features (regional variant)
    image_features, emotions, class_names = extract_important_colors_regional(
        model=model,
        cfg=cfg,
        dataset=dataset,
        max_images_per_class=args.max_images_per_class,
        topk_colors=args.topk_colors,
        n_segments=args.n_segments,
        n_clusters=args.n_clusters,
        compactness=args.compactness,
        seed=args.seed,
    )
    
    # Determine output directory
    if args.output:
        output_base_dir = Path(args.output)
        output_base_dir.mkdir(parents=True, exist_ok=True)
    else:
        from .config import get_output_dir
        output_base_dir = get_output_dir("color_tsne_regional")
        output_base_dir.mkdir(parents=True, exist_ok=True)

    features_output = (
        Path(args.features_output)
        if args.features_output
        else output_base_dir / "image_palette_features_regional.npz"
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
        extraction_mode=np.asarray("regional"),
        dataset_name=np.asarray(args.dataset),
        split=np.asarray(args.split),
        checkpoint_path=np.asarray(str(checkpoint_path)),
        csv_path=np.asarray(str(csv_path)),
        image_root=np.asarray(str(paths.img_root)),
        seed=np.array(args.seed, dtype=np.int64),
        max_images_per_class=np.array(args.max_images_per_class, dtype=np.int64),
        topk_colors=np.array(args.topk_colors, dtype=np.int64),
        n_segments=np.array(args.n_segments, dtype=np.int64),
        n_clusters=np.array(args.n_clusters, dtype=np.int64),
        compactness=np.array(args.compactness, dtype=np.float64),
    )
    print(f"Saved extracted regional palette features to {features_output}")

    # Create visualizations
    
    # Plot statistics first to understand data distribution
    plot_color_statistics(
        image_features=image_features,
        emotions=emotions,
        class_names=class_names,
        output_dir=output_base_dir,
    )
    
    # Plot emotion importance signatures - THIS SHOWS REGIONAL EMOTIONS ARE SEPARABLE!
    plot_emotion_importance_signatures(
        emotions=emotions,
        image_features=image_features,
        class_names=class_names,
        output_dir=output_base_dir,
    )
    
    print("\nDone!")


if __name__ == "__main__":
    main()
