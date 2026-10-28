"""Class colour frequencies with explicit matching of image-local clusters.

Local K-means labels have no meaning across images. Each class therefore gets
a fixed reference codebook fitted to its training-image centroids, weighted by
their within-image pixel proportions. Local centroids are matched to their
nearest reference colour in CIELAB; frequencies are accumulated only after
this matching, and frozen before either prototype builder scores any image.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans


FREQUENCY_SCHEME = "matched_class_centroids_v1"


def nearest_reference_ids(samples, centers):
    """Return nearest-centre IDs; these IDs refer to this fixed codebook only."""
    samples = np.asarray(samples)
    centers = np.asarray(centers)
    if samples.ndim != 2 or samples.shape[1] != 3:
        raise ValueError("samples must have shape (N, 3)")
    if centers.ndim != 2 or centers.shape[1] != 3 or not len(centers):
        raise ValueError("centers must have nonempty shape (K, 3)")
    if not np.isfinite(samples).all() or not np.isfinite(centers).all():
        raise ValueError("CIELAB values must be finite")
    distances = ((samples[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    return distances.argmin(axis=1)


@dataclass
class ImageColorPartition:
    dataset_index: int
    class_id: int
    centers_lab: np.ndarray
    proportions: np.ndarray


@dataclass
class AlignedClassFrequency:
    centers_lab: np.ndarray
    frequencies: np.ndarray

    def for_local_centers(self, centers_lab):
        """Look up class frequency by colour, never by the local integer ID."""
        return self.frequencies[nearest_reference_ids(centers_lab, self.centers_lab)]


def fit_aligned_class_frequency(partitions, n_clusters, seed=42):
    """Fit one reference and its frequencies from one class's fixed image set.

    Every image contributes unit area mass. Matching is many-to-one: different
    image-local centroids can occupy the same reference bin. Duplicate training
    colours are merged and sorted before fitting so input-label permutations
    cannot change the fitted reference through K-means initialisation.
    """
    partitions = list(partitions)
    if not partitions or n_clusters < 1:
        raise ValueError("At least one partition and one reference colour are required")
    if len({p.class_id for p in partitions}) != 1:
        raise ValueError("A class frequency must be fitted from a single class")

    centers_list, proportions_list = [], []
    for partition in partitions:
        centers = np.asarray(partition.centers_lab, dtype=np.float64)
        proportions = np.asarray(partition.proportions, dtype=np.float64)
        if centers.ndim != 2 or centers.shape[1] != 3 or not len(centers):
            raise ValueError("Local centroids must have nonempty shape (K, 3)")
        if proportions.shape != (len(centers),):
            raise ValueError("One pixel proportion is required per local centroid")
        if (not np.isfinite(centers).all() or not np.isfinite(proportions).all()
                or np.any(proportions < 0) or not np.isclose(proportions.sum(), 1.0)):
            raise ValueError("Pixel proportions must be finite, nonnegative and sum to one")
        centers_list.append(centers)
        proportions_list.append(proportions)

    all_centers = np.vstack(centers_list)
    all_proportions = np.concatenate(proportions_list)
    nonempty = all_proportions > 0
    unique_centers, inverse = np.unique(all_centers[nonempty], axis=0, return_inverse=True)
    masses = np.bincount(inverse, weights=all_proportions[nonempty])
    k = min(int(n_clusters), len(unique_centers))
    if k == len(unique_centers):
        reference = unique_centers
    else:
        km = KMeans(n_clusters=k, random_state=int(seed), n_init=10)
        km.fit(unique_centers, sample_weight=masses)
        reference = km.cluster_centers_
        reference = reference[np.lexsort(reference.T[::-1])]

    matched_ids = nearest_reference_ids(unique_centers, reference)
    frequency_mass = np.bincount(matched_ids, weights=masses, minlength=len(reference))
    return AlignedClassFrequency(
        centers_lab=reference,
        frequencies=frequency_mass / frequency_mass.sum(),
    )


def frequency_metadata(partitions, references, class_names, seed):
    """Store the actual reference, frequencies and source indices in the NPZ."""
    metadata = {
        "frequency_scheme": np.array(FREQUENCY_SCHEME),
        "frequency_seed": np.array(seed),
    }
    for class_id, reference in references.items():
        name = class_names[class_id]
        metadata[f"{name}_frequency_centers"] = reference.centers_lab
        metadata[f"{name}_frequency_weights"] = reference.frequencies
        metadata[f"{name}_frequency_source_indices"] = np.array(
            [p.dataset_index for p in partitions if p.class_id == class_id], dtype=np.int64
        )
    return metadata
