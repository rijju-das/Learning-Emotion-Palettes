import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pathlib import Path
from emotion_pipeline.palette_transfer.importance_transfer import load_prototypes

sns.set(style='whitegrid', font_scale=1.2)
PROTOTYPE_PATH = 'outputs/dvisa/palette_prototypes/prototypes_global.npz'
prototypes = load_prototypes(Path(PROTOTYPE_PATH))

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

plt.figure(figsize=(14, 6))
custom_palette = {
    'mean_chroma': '#66c2a5',
    'std_chroma': '#fc8d62',
    'mean_brightness': '#ffd92f',  # Bright yellow for brightness
    'std_brightness': '#8da0cb',
    'colorfulness': '#e78ac3',
}
sns.barplot(data=melted, x='emotion', y='value', hue='feature', palette=custom_palette)
plt.xticks(rotation=0)
# plt.title('Palette Feature Comparison by Emotion')
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig('outputs/prototype/plot_palette_features.png')
plt.show()

import seaborn as sns
from scipy.spatial.distance import pdist, squareform

# Use mean_chroma, mean_brightness, colorfulness as feature vector
feature_matrix = df[['mean_chroma', 'mean_brightness', 'colorfulness']].values
dist_matrix = squareform(pdist(feature_matrix))
plt.figure(figsize=(8, 6))
sns.heatmap(dist_matrix, xticklabels=df['emotion'], yticklabels=df['emotion'], annot=True, cmap='viridis')
# plt.title('Pairwise Feature Distance Between Emotions')
plt.tight_layout()
plt.savefig('outputs/prototype/palette_distance_heatmap.png')
plt.show()