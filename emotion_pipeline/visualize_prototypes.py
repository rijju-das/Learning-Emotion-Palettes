import numpy as np
import matplotlib.pyplot as plt
from skimage.color import lab2rgb
from pathlib import Path
from sklearn.decomposition import PCA
from emotion_pipeline.palette_transfer.importance_transfer import load_prototypes

PROTOTYPE_PATH = 'outputs/dvisa/palette_prototypes/prototypes_global.npz'
prototypes = load_prototypes(Path(PROTOTYPE_PATH))

# Gather all centers and labels
all_centers = []
all_labels = []
for emotion, palette in prototypes.items():
    all_centers.append(palette.centers_lab)
    all_labels.extend([emotion] * palette.centers_lab.shape[0])
all_centers = np.vstack(all_centers)

# PCA to 2D
pca = PCA(n_components=2)
centers_2d = pca.fit_transform(all_centers)

# Plot
plt.figure(figsize=(8, 6))
for emotion in set(all_labels):
    idx = [i for i, label in enumerate(all_labels) if label == emotion]
    plt.scatter(centers_2d[idx, 0], centers_2d[idx, 1], label=emotion)
plt.legend()
plt.title('Palette Centers (PCA projection)')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.savefig('prototype_palette_pca.png')
plt.show()