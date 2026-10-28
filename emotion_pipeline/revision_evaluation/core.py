"""Persistence, deterministic sampling, and image-level uncertainty estimates."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n")
    temporary.replace(path)


def write_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def balanced_indices(labels, per_class, seed, require_all=None):
    labels = np.asarray(labels)
    classes = np.unique(labels) if require_all is None else np.arange(require_all)
    rng = np.random.default_rng(seed)
    selected = []
    for class_id in classes:
        indices = np.flatnonzero(labels == class_id)
        if not len(indices):
            raise ValueError(f"No images for class {class_id}")
        if per_class is not None:
            if len(indices) < per_class:
                raise ValueError(f"Class {class_id}: requested {per_class}, available {len(indices)}")
            indices = rng.choice(indices, per_class, replace=False)
        selected.extend(indices.tolist())
    return sorted(selected)


def softmax(logits):
    logits = np.asarray(logits, dtype=np.float64)
    exps = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return exps / exps.sum(axis=-1, keepdims=True)


def classification_metrics(y, logits, bins=15):
    y = np.asarray(y, dtype=int)
    logits = np.asarray(logits, dtype=np.float64)
    probs = softmax(logits)
    if len(y) == 0 or len(y) != len(probs) or not np.isfinite(probs).all():
        raise ValueError("Expected nonempty finite predictions matching labels")
    k = probs.shape[1]
    pred = probs.argmax(axis=1)
    confusion = np.bincount(y * k + pred, minlength=k * k).reshape(k, k)
    support = confusion.sum(axis=1)
    tp = confusion.diagonal()
    precision = np.divide(tp, confusion.sum(axis=0), out=np.zeros(k), where=confusion.sum(axis=0) > 0)
    recall = np.divide(tp, support, out=np.zeros(k), where=support > 0)
    f1 = np.divide(2 * tp, support + confusion.sum(axis=0), out=np.zeros(k),
                   where=(support + confusion.sum(axis=0)) > 0)
    confidence = probs.max(axis=1)
    correct = pred == y
    bin_id = np.minimum((confidence * bins).astype(int), bins - 1)
    calibration = []
    ece = 0.0
    for b in range(bins):
        mask = bin_id == b
        n = int(mask.sum())
        acc = float(correct[mask].mean()) if n else None
        conf = float(confidence[mask].mean()) if n else None
        if n:
            ece += n / len(y) * abs(acc - conf)
        calibration.append(dict(lower=b / bins, upper=(b + 1) / bins, n=n,
                                accuracy=acc, confidence=conf))
    maximum = logits.max(axis=1)
    log_normalizer = maximum + np.log(np.exp(logits - maximum[:, None]).sum(axis=1))
    values = dict(accuracy=float(correct.mean()), macro_f1=float(f1.mean()),
                  nll=float((log_normalizer - logits[np.arange(len(y)), y]).mean()),
                  brier=float(np.square(probs - np.eye(k)[y]).sum(axis=1).mean()),
                  ece=float(ece))
    for c in range(k):
        values[f"class_{c}_precision"] = float(precision[c])
        values[f"class_{c}_recall"] = float(recall[c])
        values[f"class_{c}_f1"] = float(f1[c])
    return values, confusion, calibration


def critic_report(y, logits, names, bootstrap, seed):
    """Stratified image bootstrap, conditional on fixed trained checkpoints."""
    y = np.asarray(y)
    values, confusion, calibration = classification_metrics(y, logits)
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(y == c) for c in range(len(names))]
    if any(not len(group) for group in groups):
        raise ValueError("Every class must be present for class-wise evaluation")
    samples = {key: [] for key in values}
    for _ in range(bootstrap):
        ids = np.concatenate([rng.choice(group, len(group), replace=True) for group in groups])
        result, _, _ = classification_metrics(y[ids], logits[ids])
        for key, value in result.items():
            samples[key].append(value)
    return dict(n_images=len(y), class_names=list(names),
                class_counts=[len(g) for g in groups],
                metrics={key: dict(value=value, ci95=np.quantile(samples[key], [.025, .975]).tolist())
                         for key, value in values.items()},
                confusion_matrix=confusion.tolist(), calibration_bins=calibration,
                uncertainty="95% percentile stratified image bootstrap; fixed checkpoint; not training-seed uncertainty",
                calibration="uncalibrated checkpoint probabilities; 15 equal-width confidence bins; multiclass sum Brier")


def image_mean_ci(rows, field, bootstrap, seed):
    """Average target/mask rows within source image before resampling images."""
    grouped = {}
    for row in rows:
        value = row.get(field)
        if value is not None and np.isfinite(value):
            grouped.setdefault(row["image_index"], []).append(float(value))
    if not grouped:
        return dict(mean=None, ci95=None, n_images=0, n_rows=0)
    values = np.array([np.mean(grouped[key]) for key in sorted(grouped)])
    rng = np.random.default_rng(seed)
    resampled = rng.integers(0, len(values), size=(bootstrap, len(values)))
    estimates = values[resampled].mean(axis=1)
    return dict(mean=float(values.mean()), ci95=np.quantile(estimates, [.025, .975]).tolist(),
                n_images=len(values), n_rows=sum(map(len, grouped.values())))


def grouped_report(rows, group_fields, metrics, bootstrap, seed):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row.get(key) for key in group_fields), []).append(row)
    return [dict(group=dict(zip(group_fields, key)),
                 metrics={metric: image_mean_ci(group, metric, bootstrap, seed) for metric in metrics})
            for key, group in groups.items()]


def factorial_contrasts(rows, metric, bootstrap, seed):
    """Paired 2^3 main effects and interactions; resample source images."""
    from itertools import combinations
    factors = ["extraction", "weighting", "assignment"]
    positive = dict(extraction="regional", weighting="importance", assignment="soft")
    pairs = {}
    for row in rows:
        if row.get("factorial", False):
            pairs.setdefault((row["image_index"], row["target"]), []).append(row)
    results = {}
    for count in range(1, 4):
        for selected in combinations(factors, count):
            contrasts = []
            for (image_index, _), group in pairs.items():
                if len(group) != 8 or any(row.get(metric) is None for row in group):
                    continue
                value = sum(np.prod([1 if row[f] == positive[f] else -1 for f in selected])
                            * row[metric] for row in group) / 4
                contrasts.append(dict(image_index=image_index, value=float(value)))
            results[" x ".join(selected)] = image_mean_ci(contrasts, "value", bootstrap, seed)
    return results
