import json
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans
from .prototype_palette import (
    PrototypePalette,
    build_eval_transform,
    build_tensor_transform,
    collect_weighted_lab_samples,
    compute_region_drops,
)

class PrototypePaletteBuilder:
    def __init__(self, model, cfg, dataset_info, extractor, rng):
        self.model = model
        self.cfg = cfg
        self.info = dataset_info
        self.extractor = extractor
        self.rng = rng

    def build(self, dataset, split, output_path, n_segments, n_clusters, compactness, topk_regions, palette_k, max_images_per_class, max_pixels_per_class, seed):
        class_names = self.info.class_names
        class_samples = {i: [] for i in range(len(class_names))}
        class_counts = {i: 0 for i in range(len(class_names))}
        eval_tf = build_eval_transform(self.cfg.image_size)
        tensor_tf = build_tensor_transform()

        for idx in range(len(dataset)):
            img, y, _ = dataset[idx]
            y = int(y.item())
            if class_counts[y] >= max_images_per_class:
                continue
            img_proc = eval_tf(img)
            rgb01 = np.asarray(img_proc).astype(np.float32) / 255.0
            from skimage.color import rgb2lab
            lab = rgb2lab(rgb01)
            import torch
            rgb_tensor = torch.from_numpy(rgb01.transpose(2, 0, 1)).float()
            _, _, _, _, segments, _ = self.extractor.extract_palette(rgb_tensor)
            drops, areas = compute_region_drops(
                self.model,
                self.cfg.device,
                rgb01,
                lab,
                segments,
                target_class=y,
                tensor_tf=tensor_tf,
            )
            unique_ids = np.unique(segments)
            drops_arr = np.asarray(drops)
            areas_arr = np.asarray(areas)
            positive_mask = drops_arr > 0
            if positive_mask.any():
                pos_ids = unique_ids[positive_mask]
                pos_weights = drops_arr[positive_mask] * areas_arr[positive_mask]
                top_ids = [int(x) for x in pos_ids]
            else:
                top_ids = []
            if top_ids:
                top_mask = np.isin(unique_ids, top_ids)
                seg_ids = unique_ids[top_mask]
                seg_weights = drops_arr[top_mask] * areas_arr[top_mask]
                samples = collect_weighted_lab_samples(
                    lab,
                    segments,
                    seg_ids=seg_ids,
                    seg_weights=seg_weights,
                    max_pixels=max_pixels_per_class,
                    rng=self.rng,
                )
            else:
                samples = np.empty((0, 3), dtype=lab.dtype)
            if samples.size > 0:
                class_samples[y].append(samples)
                class_counts[y] += 1
        palettes = {}
        for class_id, name in enumerate(class_names):
            if len(class_samples[class_id]) == 0:
                continue
            samples = np.vstack(class_samples[class_id])
            if samples.shape[0] > max_pixels_per_class:
                idx = self.rng.choice(samples.shape[0], size=max_pixels_per_class, replace=False)
                samples = samples[idx]
            k = min(palette_k, samples.shape[0])
            kmeans = KMeans(n_clusters=k, random_state=seed, n_init=10)
            labels = kmeans.fit_predict(samples)
            centers = kmeans.cluster_centers_
            weights = np.zeros(k, dtype=np.float32)
            cov_diag = np.zeros((k, 3), dtype=np.float32)
            for i in range(k):
                cluster_samples = samples[labels == i]
                if cluster_samples.shape[0] == 0:
                    continue
                weights[i] = float(cluster_samples.shape[0]) / float(samples.shape[0])
                cov = np.var(cluster_samples, axis=0)
                cov_diag[i] = cov
            palettes[name] = PrototypePalette(
                centers_lab=centers.astype(np.float32),
                weights=weights.astype(np.float32),
                cov_diag=cov_diag.astype(np.float32),
            )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        npz_data = {
            "class_names": np.array(class_names, dtype=object),
            "dataset_name": self.info.dataset_name if hasattr(self.info, 'dataset_name') else None,
        }
        for name, palette in palettes.items():
            npz_data[f"{name}_centers"] = palette.centers_lab
            npz_data[f"{name}_weights"] = palette.weights
            npz_data[f"{name}_cov_diag"] = palette.cov_diag
        np.savez(output_path, **npz_data)
        meta = {
            "dataset_name": self.info.dataset_name if hasattr(self.info, 'dataset_name') else None,
            "split": split,
            "n_segments": n_segments,
            "n_clusters": n_clusters,
            "compactness": compactness,
            "topk_regions": topk_regions,
            "palette_k": palette_k,
            "max_images_per_class": max_images_per_class,
            "max_pixels_per_class": max_pixels_per_class,
            "seed": seed,
        }
        with open(output_path.with_suffix(".json"), "w") as f:
            json.dump(meta, f, indent=2)
