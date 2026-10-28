from abc import ABC, abstractmethod
import numpy as np
from sklearn.cluster import KMeans
from skimage.color import rgb2lab
from .aligned_frequency import (
    ImageColorPartition,
    fit_aligned_class_frequency,
    nearest_reference_ids,
)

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
        self.seed = int(seed)
        self.rng = np.random.default_rng(seed)

    def prepare_aligned_frequency(self, dataset, eval_tf, global_k, sample_size, max_images_per_class):
        """Freeze class frequencies before critic scoring or region iteration.

        Use the first at most `max_images_per_class` images per class from the
        supplied training dataset, including images with no positive critic
        drops. Store centroids, not full images, and reuse these partitions in
        the second pass. Thus the reference is independent of critic scores,
        the number of superpixels, and the order of prototype-score updates.
        """
        if max_images_per_class < 1:
            raise ValueError("max_images_per_class must be positive")
        counts = {i: 0 for i in range(len(self.class_names))}
        partitions = []
        # The repository datasets expose labels without decoding an image.
        # Class-sorted manifests previously decoded thousands of capped rows.
        label_ids = None
        if hasattr(dataset, "df") and "label_str" in dataset.df:
            mapping = {name: i for i, name in enumerate(self.class_names)}
            label_ids = dataset.df["label_str"].map(mapping).to_numpy()
            if not np.isfinite(label_ids).all():
                raise ValueError("Dataset labels do not match builder class_names")
        for idx in range(len(dataset)):
            if label_ids is not None and counts[int(label_ids[idx])] >= max_images_per_class:
                continue
            img, y, _ = dataset[idx]
            y = int(y.item())
            if counts[y] >= max_images_per_class:
                continue
            rgb01 = np.asarray(eval_tf(img)).astype(np.float32) / 255.0
            lab = rgb2lab(rgb01)
            labels, centers = self.compute_global_color_kmeans(lab, global_k, sample_size)
            proportions = np.bincount(labels.ravel(), minlength=len(centers)) / labels.size
            partitions.append(ImageColorPartition(idx, y, centers, proportions))
            counts[y] += 1
            if len(partitions) % 25 == 0:
                print(f"Colour-reference pass: {len(partitions)} images", flush=True)
            if all(count >= max_images_per_class for count in counts.values()):
                break

        references = {}
        for class_id in counts:
            selected = [p for p in partitions if p.class_id == class_id]
            if selected:
                references[class_id] = fit_aligned_class_frequency(selected, global_k, self.seed)
        if not references:
            raise ValueError("No images available for fitting class colour frequencies")
        print(f"Frozen colour references: {len(partitions)} images, {len(references)} classes", flush=True)
        return partitions, references

    def compute_global_color_kmeans(self, lab, k, sample_size):
        h, w, _ = lab.shape
        flat = lab.reshape(-1, 3)
        n = flat.shape[0]
        if k < 1 or sample_size < 1 or n < 1:
            raise ValueError("Colour clustering requires positive k, sample_size and image size")
        sample_size = min(sample_size, n)
        idx = self.rng.choice(n, size=sample_size, replace=False)
        sample = flat[idx]
        k = min(k, len(np.unique(sample, axis=0)))
        km = KMeans(n_clusters=k, random_state=0, n_init=10)
        km.fit(sample)
        centers = km.cluster_centers_
        labels = nearest_reference_ids(flat, centers).reshape(h, w)
        return labels, centers

    @abstractmethod
    def build(self, dataset, output_path, **kwargs):
        pass
