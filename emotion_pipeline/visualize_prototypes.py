import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pathlib import Path
import os
from emotion_pipeline.palette_transfer.importance_transfer import load_prototypes
from emotion_pipeline.config import DATASET_NAME, get_output_dir



sns.set(style='whitegrid', font_scale=1.2)

# Read dataset name and paths from config
PROTOTYPE_PATH = f'outputs/{DATASET_NAME}/palette_prototypes/prototypes_global.npz' # Change to prototypes_regional.npz or prototypes_global.npz as needed
prototypes = load_prototypes(Path(PROTOTYPE_PATH))

# Create output directory using config
output_dir = get_output_dir('prototype')
output_dir.mkdir(parents=True, exist_ok=True)

# Determine suffix for saving files
if 'regional' in PROTOTYPE_PATH: 
    suffix = '_regional'
elif 'global' in PROTOTYPE_PATH:
    suffix = '_global'
else:
    suffix = ''

features = {
    'emotion': [],
    'mean_chroma': [],
    'std_chroma': [],
    'mean_brightness': [],
    'std_brightness': [],
    'colorfulness': [],
}

for emotion, palette in prototypes.items():
    labs = palette.centers_lab
    L = labs[:, 0]
    a = labs[:, 1]
    b = labs[:, 2]
    chroma = np.sqrt(a**2 + b**2)
    colorfulness = np.sqrt(np.std(a)**2 + np.std(b)**2) + 0.3 * np.sqrt(np.mean(a)**2 + np.mean(b)**2)
    features['emotion'].append(emotion)
    features['mean_chroma'].append(np.mean(chroma))
    features['std_chroma'].append(np.std(chroma))
    features['mean_brightness'].append(np.mean(L))
    features['std_brightness'].append(np.std(L))
    features['colorfulness'].append(colorfulness)

df = pd.DataFrame(features)
melted = df.melt(id_vars='emotion', var_name='feature', value_name='value')

# Create emotion-to-letter mapping for cleaner plots
emotions_unique = df['emotion'].unique().tolist()
emotion_to_letter = {emotion: chr(65 + i) for i, emotion in enumerate(sorted(emotions_unique))}  # A, B, C, ...
letter_to_emotion = {v: k for k, v in emotion_to_letter.items()}  # for reference

# Print mapping for caption
print("Emotion to Letter Mapping for Caption:")
for emotion in sorted(emotions_unique):
    print(f"  {emotion_to_letter[emotion]}: {emotion}")

plt.figure(figsize=(14, 6))
custom_palette = {
    'mean_chroma': '#66c2a5',
    'std_chroma': '#fc8d62',
    'mean_brightness': '#ffd92f',  # Bright yellow for brightness
    'std_brightness': '#8da0cb',
    'colorfulness': '#e78ac3',
}
emotion_order = df['emotion'].tolist()
letter_order = [emotion_to_letter[e] for e in emotion_order]
ax = sns.barplot(data=melted, x='emotion', y='value', hue='feature',
                 palette=custom_palette, order=emotion_order)
ax.set_xticks(np.arange(len(emotion_order)))
ax.set_xticklabels(letter_order, rotation=0, ha='center', fontsize=26)
plt.yticks(fontsize=26)
plt.xlabel('')
plt.ylabel('', fontsize=26)
# plt.title('Palette Feature Comparison by Emotion')
plt.legend(bbox_to_anchor=(0.5, 1.05), loc='upper center', ncol=5, frameon=True, fontsize=16)
plt.tight_layout()
plt.savefig(output_dir / f'plot_palette_features{suffix}.png')
plt.show()

import seaborn as sns
from scipy.spatial.distance import pdist, squareform

# Use mean_chroma, mean_brightness, colorfulness as feature vector
feature_matrix = df[['mean_chroma', 'mean_brightness', 'colorfulness']].values
dist_matrix = squareform(pdist(feature_matrix))
letter_labels = [emotion_to_letter[e] for e in df['emotion'].tolist()]
plt.figure(figsize=(8, 6))
sns.heatmap(dist_matrix, xticklabels=letter_labels, yticklabels=letter_labels, annot=True, cmap='viridis')
# plt.title('Pairwise Feature Distance Between Emotions')
plt.tight_layout()
plt.savefig(output_dir / f'palette_distance_heatmap{suffix}.png')
plt.show()

from skimage.color import lab2rgb

# Plot all prototype color swatches in one image, with emotion labels, weights, and cov_diag
# Plot all prototype color swatches in one image, with emotion labels, weights, and cov_diag (fixed layout)
swatch_height = 60
swatch_width = 60
label_pad = 0  # vertical space for labels
row_gap = 18  # reduce row gap for compactness
emotions = list(prototypes.keys())
num_emotions = len(emotions)
max_colors = max(palette.centers_lab.shape[0] for palette in prototypes.values())

fig_height = num_emotions * (swatch_height + 2 * label_pad + row_gap) / 60 + 1.5
fig_width = max_colors * swatch_width / 60 + 6
plt.figure(figsize=(fig_width, fig_height))

for row, emotion in enumerate(emotions):
    palette = prototypes[emotion]
    labs = palette.centers_lab
    weights = palette.weights if hasattr(palette, 'weights') else np.ones(labs.shape[0]) / labs.shape[0]
    cov_diag = palette.cov_diag if hasattr(palette, 'cov_diag') else np.zeros_like(labs)
    rgbs = np.clip(lab2rgb(labs[np.newaxis, :, :]), 0, 1)[0]
    n_colors = rgbs.shape[0]
    y0 = row * (swatch_height + 2 * label_pad + row_gap) + label_pad
    # Draw swatches
    for i, (color, w, cov) in enumerate(zip(rgbs, weights, cov_diag)):
        x0 = i * swatch_width + 100 # reduce left margin for emotion label
        # # Weight above swatch (top line)
        # plt.text(x0 + swatch_width/2, y0 + swatch_height + label_pad/2 + 14, f'w={w:.2f}', ha='center', va='bottom', fontsize=20)
        # # Covariance above swatch (second line)
        # plt.text(x0 + swatch_width/2, y0 + swatch_height + 4, f'cov={np.mean(cov):.1f}', ha='center', va='bottom', fontsize=20, color='gray')
        # Swatch
        plt.gca().add_patch(plt.Rectangle((x0, y0), swatch_width, swatch_height, color=color, ec='k'))
    # Emotion label with letter code (closer to swatch row)
    letter_label = emotion_to_letter[emotion]
    plt.text(10, y0 + swatch_height/2, letter_label, ha='left', va='center', fontsize=20, fontweight='bold')

    plt.axis('off')
    plt.xlim(0, max_colors * swatch_width + 100)
    plt.ylim(0, num_emotions * (swatch_height + 2 * label_pad + row_gap))
    plt.tight_layout()
    plt.savefig(output_dir / f'prototype_swatches{suffix}.png')
    plt.show()