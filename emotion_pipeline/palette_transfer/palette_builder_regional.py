from .palette_builder_base import AbstractPaletteBuilder
from .palette_builder_global import GlobalPaletteBuilder
import numpy as np
from sklearn.cluster import KMeans
from skimage.color import rgb2lab, lab2rgb

class RegionalPaletteBuilder(GlobalPaletteBuilder):
    def build(self, dataset, output_path, palette_k, global_k, k_colors_per_sp, sample_size, max_images_per_class, max_pixels_per_image, max_pixels_per_bucket, extractor):
        from .prototype_palette import build_eval_transform, build_tensor_transform, PrototypePalette
        rng = self.rng
        eval_tf = build_eval_transform(self.cfg.image_size)
        tensor_tf = build_tensor_transform()
        class_samples = {i: [] for i in range(len(self.class_names))}
        class_w = {i: [] for i in range(len(self.class_names))}
        class_counts = {i: 0 for i in range(len(self.class_names))}
        # Initialize class-level cluster frequency tracker
        class_cluster_freq = {i: np.zeros(global_k, dtype=np.int32) for i in range(len(self.class_names))}
        for idx in range(len(dataset)):
            img, y, _ = dataset[idx]
            y = int(y.item())
            if class_counts[y] >= max_images_per_class:
                continue
            img_proc = eval_tf(img)
            rgb01 = np.asarray(img_proc).astype(np.float32) / 255.0
            lab = rgb2lab(rgb01)
            # (1) global color clusters
            color_labels, _ = self.compute_global_color_kmeans(lab, k=global_k, sample_size=sample_size)
            # (2) global importance drops
            drops, props = self.compute_global_color_drops(
                model=self.model,
                device=self.cfg.device,
                rgb01=rgb01,
                lab=lab,
                color_labels=color_labels,
                tensor_tf=tensor_tf,
                target_class=y,
            )
            # (3) superpixel segmentation
            import torch
            rgb_tensor = torch.from_numpy(rgb01.transpose(2, 0, 1)).float()
            _, _, _, _, segments, _ = extractor.extract_palette(rgb_tensor)
            # (4) for each superpixel, select top-N important global color clusters (by drop*ratio)
            for seg_id in np.unique(segments):
                mask = segments == seg_id
                sp_colors = color_labels[mask]
                uniq, cnt = np.unique(sp_colors, return_counts=True)
                ratio = cnt.astype(np.float32) / float(mask.sum())
                # Update class-level cluster frequency
                uniq_global, cnt_global = np.unique(color_labels, return_counts=True)
                for cluster_id, count in zip(uniq_global, cnt_global):
                    class_cluster_freq[y][cluster_id] += count
                # Normalize class-level frequency for these clusters
                freq_norm = class_cluster_freq[y][uniq] / (class_cluster_freq[y].sum() + 1e-8)
                # Combine importance, region frequency, and class-level frequency
                scores = drops[uniq] * ratio * freq_norm  # importance * region frequency * class-level frequency
                keep_n = min(k_colors_per_sp, uniq.size)
                keep_idx = np.argsort(-scores)[:keep_n]
                keep_colors = uniq[keep_idx]
                seg_weights = scores[keep_idx].astype(np.float32)
                # sample LAB pixels from selected color clusters within this superpixel
                sel_mask = np.isin(sp_colors, keep_colors)
                samples = lab[mask][sel_mask].reshape(-1, 3)
                sample_w = np.full(samples.shape[0], seg_weights.sum() / max(1, samples.shape[0]), dtype=np.float32) if samples.size > 0 else np.array([], dtype=np.float32)
                if samples.size > 0:
                    class_samples[y].append(samples)
                    class_w[y].append(sample_w)
            class_counts[y] += 1
        palettes = {}
        for class_id, name in enumerate(self.class_names):
            if not class_samples[class_id]:
                continue
            samples = np.vstack(class_samples[class_id])
            sample_w = np.concatenate(class_w[class_id]).astype(np.float32)
            if samples.shape[0] > max_pixels_per_bucket:
                keep = rng.choice(samples.shape[0], size=max_pixels_per_bucket, replace=False)
                samples = samples[keep]
                sample_w = sample_w[keep]
            k = min(palette_k, samples.shape[0])
            km = KMeans(n_clusters=k, random_state=self.rng.integers(0, 10000), n_init=10)
            labels = km.fit_predict(samples)
            centers = km.cluster_centers_
            cluster_mass = np.zeros(k, dtype=np.float32)
            cov_diag = np.zeros((k, 3), dtype=np.float32)
            for i in range(k):
                m = (labels == i)
                if not np.any(m):
                    continue
                cluster_mass[i] = float(sample_w[m].sum())
                cov_diag[i] = np.var(samples[m], axis=0).astype(np.float32)
            weights = cluster_mass / (cluster_mass.sum() + 1e-8)
            palettes[name] = PrototypePalette(
                centers_lab=centers.astype(np.float32),
                weights=weights.astype(np.float32),
                cov_diag=cov_diag.astype(np.float32),
            )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        npz = {"class_names": np.array(self.class_names, dtype=object)}
        for name, pal in palettes.items():
            npz[f"{name}_centers"] = pal.centers_lab
            npz[f"{name}_weights"] = pal.weights
            npz[f"{name}_cov_diag"] = pal.cov_diag
        np.savez(output_path, **npz)
