"""Sampling, training-only colour support, and crossed image/seed uncertainty."""

from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.color import rgb2lab

from .core import fingerprint, write_json, write_npz


def sample_up_to(labels, cap, seed):
    """A declared upper cap, not an assertion that every class has that size.

    cap=0 uses every row. Permutations make increasing caps nested at a fixed seed.
    """
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    ids = []
    for value in np.unique(labels):
        available = np.flatnonzero(labels == value)
        ids.extend(rng.permutation(available)[:cap or len(available)].tolist())
    return sorted(ids)


class SelectedImages:
    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = list(indices)
        self.df = dataset.df.iloc[self.indices].reset_index(drop=True)
        self.paths = [dataset.paths[i] for i in self.indices]
        self.labels = dataset.labels[self.indices]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.dataset[self.indices[index]]


def crossed_summary(rows, group_keys, fields, replicates, seed):
    """Average repeated target/mask rows BEFORE resampling palette seeds/images.

    Evaluation images must be fixed across seeds. Missing numeric outcomes use
    only images complete across all recorded seeds; coverage is always reported.
    CIs do not include independently retrained-model uncertainty.
    """
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row.get(k) for k in group_keys)].append(row)
    results = []
    for key, group in groups.items():
        seeds = sorted(set(row["seed"] for row in group))
        images = sorted(set(row["image_index"] for row in group))
        metrics = {}
        for field in fields:
            buckets = defaultdict(list)
            for row in group:
                if row.get(field) is not None and np.isfinite(row[field]):
                    buckets[(row["seed"], row["image_index"])].append(row[field])
            complete = [image for image in images if all((s, image) in buckets for s in seeds)]
            if not complete:
                metrics[field] = dict(mean=None, ci95=None, n_complete_images=0, n_available_images=len(images))
                continue
            matrix = np.array([[np.mean(buckets[(s, image)]) for image in complete] for s in seeds])
            rng = np.random.default_rng(seed)
            estimates = []
            # Bound temporary memory for --eval-per-class 0 on the full split.
            for start in range(0,replicates,100):
                count=min(100,replicates-start)
                ss=rng.integers(len(seeds),size=(count,len(seeds)))
                ii=rng.integers(len(complete),size=(count,len(complete)))
                estimates.extend(matrix[ss[:,:,None],ii[:,None,:]].mean(axis=(1,2)).tolist())
            means = matrix.mean(axis=1)
            metrics[field] = dict(mean=float(matrix.mean()), ci95=np.quantile(estimates, [.025, .975]).tolist(),
                                  per_seed_means=dict(zip(map(str, seeds), means.tolist())),
                                  seed_sd=float(means.std(ddof=1)) if len(seeds) > 1 else None,
                                  n_complete_images=len(complete), n_available_images=len(images),
                                  n_rows=sum(len(buckets[(s, i)]) for s in seeds for i in complete))
        results.append(dict(group=dict(zip(group_keys, key)), seeds=seeds, metrics=metrics))
    return results


def paired_factorial_rows(rows, metric, factors):
    """All main effects/interactions for a fully crossed binary method design."""
    from itertools import combinations
    groups = defaultdict(list)
    for row in rows:
        if row.get("factorial"):
            groups[(row["seed"], row["image_index"], row["target"], row["evaluator"])].append(row)
    output = []
    for count in range(1, len(factors) + 1):
        for selected in combinations(factors, count):
            for (seed, image, target, evaluator), group in groups.items():
                if len(group) != 2 ** len(factors) or any(row.get(metric) is None for row in group):
                    continue
                if len(set(tuple(row[f] for f in factors) for row in group)) != 2 ** len(factors):
                    raise ValueError("Duplicate or absent factorial cell")
                effect = sum(np.prod([1 if row[f] == factors[f] else -1 for f in selected]) * row[metric]
                             for row in group) / (2 ** (len(factors) - 1))
                output.append(dict(seed=seed, image_index=image, target=target, evaluator=evaluator,
                                   effect=" x ".join(selected), value=float(effect)))
    return output


class ChromaPrior:
    """Training-only smoothed LAB-ab histogram, a distribution-support proxy.

    This is NOT a validated perceptual naturalness score. It measures whether
    generated chroma is supported by this dataset's real training images.
    """
    def __init__(self, histogram):
        smoothed = gaussian_filter(np.asarray(histogram, dtype=np.float64), 1.) + 1e-8
        self.probabilities = smoothed / smoothed.sum()

    @staticmethod
    def bins(rgb):
        ab = rgb2lab(np.asarray(rgb) / 255.)[..., 1:3]
        return np.clip(((ab + 128) / 256 * 32).astype(int), 0, 31)

    def nll(self, rgb):
        bins = self.bins(rgb)
        return float(-np.log(self.probabilities[bins[..., 0], bins[..., 1]]).mean())


def fit_chroma_prior(dataset, indices, size, output):
    from .runtime import read_image
    if output.is_file():
        with np.load(output, allow_pickle=False) as saved:
            if saved["indices"].tolist() != indices:
                raise ValueError("Stale chroma-prior training subset")
            return ChromaPrior(saved["histogram"])
    histogram = np.zeros((32, 32), dtype=np.float64)
    for index in indices:
        rgb = read_image(dataset, index, size)
        bins = ChromaPrior.bins(rgb)
        counts = np.bincount((bins[..., 0] * 32 + bins[..., 1]).ravel(), minlength=1024).reshape(32, 32)
        histogram += counts / counts.sum()  # equal image mass, not raw image size
    write_npz(output, histogram=histogram, indices=indices)
    return ChromaPrior(histogram)


def content_overlap_audit(data, selected_train, selected_eval, directory):
    """Exact file hashes of the explicitly supplied train/evaluation indices.

    Cache includes file size/mtime, so interrupted scans can resume. This catches
    renamed byte-identical images, not near duplicates or recompressed copies.
    """
    from ..run_revision_prototypes import sha256
    from .core import write_json
    import json
    directory.mkdir(parents=True, exist_ok=True)
    dataset = data["train"]
    train_paths = [dataset.paths[i] for i in selected_train]
    eval_paths = [data["evaluation"].paths[i] for i in selected_eval]
    cache_path = directory / "hash_cache.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    groups = defaultdict(set)
    for position, (split, path) in enumerate([(s, p) for s, paths in (("train", train_paths), ("evaluation", eval_paths)) for p in paths]):
        stat = Path(path).stat()
        signature = [stat.st_size, stat.st_mtime_ns]
        if path not in cache or cache[path]["stat"] != signature:
            cache[path] = dict(stat=signature, sha256=sha256(Path(path)))
        groups[cache[path]["sha256"]].add(split)
        if position % 100 == 0:
            write_json(cache_path, cache)
    write_json(cache_path, cache)
    overlaps = [key for key, split in groups.items() if len(split) > 1]
    report = dict(n_train_files=len(train_paths), n_evaluation_files=len(eval_paths),
                  overlapping_sha256=overlaps, scope="provided training / evaluation paths, exact bytes only; no near-duplicate detection")
    write_json(directory / "summary.json", report)
    if overlaps:
        raise ValueError("Exact image content overlaps between selected training/evaluation sets; fix splits before running")
    return report
