from abc import ABC, abstractmethod
import numpy as np
from sklearn.cluster import KMeans
from skimage.color import rgb2lab

class AbstractPaletteBuilder(ABC):
    def compute_global_color_drops(self, model, device, rgb01, lab, color_labels, tensor_tf, target_class: int):
        from skimage.color import lab2rgb
        from PIL import Image
        base_tensor = tensor_tf(Image.fromarray((rgb01 * 255).astype(np.uint8))).unsqueeze(0)
        baseline = self.eval_emotion_logit(model, device, base_tensor, target_class)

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
            score = self.eval_emotion_logit(model, device, t, target_class)
            drops[c] = baseline - score

        return drops, props

    def eval_emotion_logit(self, model, device, tensor, target_class: int) -> float:
        import torch
        with torch.no_grad():
            logits, _ = model(tensor.to(device))
        return float(logits[0, target_class].item())
    def __init__(self, model, cfg, class_names, seed=42):
        self.model = model
        self.cfg = cfg
        self.class_names = class_names
        self.rng = np.random.default_rng(seed)

    def compute_global_color_kmeans(self, lab, k, sample_size):
        h, w, _ = lab.shape
        flat = lab.reshape(-1, 3)
        n = flat.shape[0]
        sample_size = min(sample_size, n)
        idx = self.rng.choice(n, size=sample_size, replace=False)
        sample = flat[idx]
        km = KMeans(n_clusters=k, random_state=0, n_init=10)
        km.fit(sample)
        centers = km.cluster_centers_
        d = ((flat[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = d.argmin(axis=1).reshape(h, w)
        return labels, centers

    @abstractmethod
    def build(self, dataset, output_path, **kwargs):
        pass

