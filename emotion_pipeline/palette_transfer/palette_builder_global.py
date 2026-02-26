from .palette_builder_base import AbstractPaletteBuilder
import numpy as np
from sklearn.cluster import KMeans
from skimage.color import rgb2lab, lab2rgb

class GlobalPaletteBuilder(AbstractPaletteBuilder):
    def build(self, dataset, output_path, palette_k, global_k, topk_colors, sample_size, max_images_per_class, max_pixels_per_image, max_pixels_per_class):
        from .prototype_palette import build_eval_transform, build_tensor_transform, collect_weighted_lab_samples, PrototypePalette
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

            color_labels, _ = self.compute_global_color_kmeans(lab, k=global_k, sample_size=sample_size)
            # Update class-level cluster frequency
            uniq_global, cnt_global = np.unique(color_labels, return_counts=True)
            for cluster_id, count in zip(uniq_global, cnt_global):
                class_cluster_freq[y][cluster_id] += count

            drops, props = self.compute_global_color_drops(
                model=self.model,
                device=self.cfg.device,
                rgb01=rgb01,
                lab=lab,
                color_labels=color_labels,
                tensor_tf=tensor_tf,
                target_class=y,
            )

            # Normalize class-level frequency
            freq_norm = class_cluster_freq[y] / (class_cluster_freq[y].sum() + 1e-8)
            # Combine importance and class-level frequency
            combined_score = drops * freq_norm
            pos = np.where(combined_score > 0)[0]
            if pos.size == 0:
                continue

            pos = pos[np.argsort(-combined_score[pos])]
            pos = pos[: min(topk_colors, pos.size)]

            seg_ids = pos.astype(int)
            seg_weights = combined_score[seg_ids].astype(np.float32)

            samples, sample_weights = collect_weighted_lab_samples(
                lab=lab,
                segments=color_labels,
                seg_ids=seg_ids,
                seg_weights=seg_weights,
                max_pixels=max_pixels_per_image,
                rng=rng
            )

            if samples.size > 0:
                class_samples[y].append(samples)
                # Use actual importance weights
                class_w[y].append(sample_weights.astype(np.float32))
                class_counts[y] += 1

        palettes = {}
        for class_id, name in enumerate(self.class_names):
            if not class_samples[class_id]:
                continue

            samples = np.vstack(class_samples[class_id])
            sample_w = np.concatenate(class_w[class_id]).astype(np.float32)

            if samples.shape[0] > max_pixels_per_class:
                keep = rng.choice(samples.shape[0], size=max_pixels_per_class, replace=False)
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
