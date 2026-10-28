from .palette_builder_base import AbstractPaletteBuilder
from .palette_builder_global import GlobalPaletteBuilder
import numpy as np
from sklearn.cluster import KMeans
from skimage.color import rgb2lab, lab2rgb
from .aligned_frequency import frequency_metadata, nearest_reference_ids

class RegionalPaletteBuilder(GlobalPaletteBuilder):
    def build(self, dataset, output_path, palette_k, global_k, k_colors_per_sp, sample_size, max_images_per_class, max_pixels_per_image, max_pixels_per_bucket, extractor, importance_weighting=True):
        from .prototype_palette import build_eval_transform, build_tensor_transform, collect_weighted_lab_samples, PrototypePalette
        rng = self.rng
        eval_tf = build_eval_transform(self.cfg.image_size)
        tensor_tf = build_tensor_transform()
        class_samples = {i: [] for i in range(len(self.class_names))}
        class_w = {i: [] for i in range(len(self.class_names))}
        class_counts = {i: 0 for i in range(len(self.class_names))}
        partitions, references = self.prepare_aligned_frequency(
            dataset, eval_tf, global_k, sample_size, max_images_per_class
        )
        for image_number, partition in enumerate(partitions, start=1):
            if image_number == 1 or image_number % 25 == 0:
                print(f"Regional critic pass: {image_number}/{len(partitions)}", flush=True)
            img, _, _ = dataset[partition.dataset_index]
            y = partition.class_id
            img_proc = eval_tf(img)
            rgb01 = np.asarray(img_proc).astype(np.float32) / 255.0
            lab = rgb2lab(rgb01)
            # (1) global color clusters
            color_labels = nearest_reference_ids(
                lab.reshape(-1, 3), partition.centers_lab
            ).reshape(lab.shape[:2])
            local_frequency = references[y].for_local_centers(partition.centers_lab)
            # (2) global importance drops
            drops, props = self.compute_global_color_drops(
                model=self.model,
                device=self.cfg.device,
                rgb01=rgb01,
                lab=lab,
                color_labels=color_labels,
                tensor_tf=tensor_tf,
                target_class=y,
            ) if importance_weighting else (np.ones(len(partition.centers_lab)), partition.proportions)
            # (3) superpixel segmentation
            import torch
            rgb_tensor = torch.from_numpy(rgb01.transpose(2, 0, 1)).float()
            _, _, _, _, segments, _ = extractor.extract_palette(rgb_tensor)
            # (4) for each superpixel, select top-N important global color clusters (by drop*ratio)
            region_ids = np.unique(segments)
            budget, remainder = divmod(max_pixels_per_image, len(region_ids))
            image_contributed = False
            for region_number, seg_id in enumerate(region_ids):
                mask = segments == seg_id
                sp_colors = color_labels[mask]
                uniq, cnt = np.unique(sp_colors, return_counts=True)
                ratio = cnt.astype(np.float32) / float(mask.sum())
                # Reuse the frozen reference: never recount an image per region.
                freq_norm = local_frequency[uniq]
                # Combine importance, region frequency, and class-level frequency
                scores = drops[uniq] * ratio * freq_norm  # importance * region frequency * class-level frequency
                supportive = np.flatnonzero(scores > 0)
                keep_n = min(k_colors_per_sp, supportive.size)
                keep_idx = supportive[np.argsort(-scores[supportive])[:keep_n]]
                keep_colors = uniq[keep_idx]
                seg_weights = scores[keep_idx].astype(np.float32)
                # Preserve each selected colour's mass, not just their pooled
                # sum. Regional evidence must not introduce negative weights.
                samples, sample_w = collect_weighted_lab_samples(
                    lab=lab[mask], segments=sp_colors, seg_ids=keep_colors,
                    seg_weights=seg_weights,
                    max_pixels=budget + int(region_number < remainder), rng=rng,
                )
                if samples.size > 0:
                    class_samples[y].append(samples)
                    class_w[y].append(sample_w)
                    image_contributed = True
            class_counts[y] += int(image_contributed)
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
            km = KMeans(n_clusters=k, random_state=int(self.rng.integers(0, 10000)), n_init=10)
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
        npz["importance_weighting"] = np.array(importance_weighting)
        npz.update(frequency_metadata(partitions, references, self.class_names, self.seed))
        npz["contributing_image_counts"] = np.array([class_counts[i] for i in range(len(self.class_names))])
        for name, pal in palettes.items():
            npz[f"{name}_centers"] = pal.centers_lab
            npz[f"{name}_weights"] = pal.weights
            npz[f"{name}_cov_diag"] = pal.cov_diag
        np.savez(output_path, **npz)
