"""Independently checkpointed evaluation stages for Reviewer 2 comments 1–5."""

import copy
import hashlib
import json
import time
from itertools import product
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from skimage.color import lab2rgb, rgb2lab

from ..palette_transfer.palette_builder_global import GlobalPaletteBuilder
from ..palette_transfer.palette_builder_regional import RegionalPaletteBuilder
from ..superpixel_extractor import SuperpixelPaletteExtractor
from .colour import CONTROL_NAMES, image_quality, intervention, lab_to_image, transfer
from .core import (critic_report, factorial_contrasts, grouped_report, softmax,
                   write_csv, write_json, write_npz)
from .runtime import predict, read_image


QUALITY_FIELDS = ["ssim_rgb", "ssim_l", "lpips", "dino_cosine", "mean_delta_e76",
                  "mean_abs_l_change", "gamut_fraction", "boundary_channel_fraction", "colourfulness_change"]
TRANSFER_FIELDS = ["logit_gain", "probability_gain", "target_hit", "target_failure",
                   "operational_failure", "quality_warning"] + QUALITY_FIELDS


def extractor(args):
    return SuperpixelPaletteExtractor(n_segments=args.segments, n_clusters=args.regions, compactness=8.)


def get_segments(rgb, args):
    tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float() / 255
    return extractor(args).extract_palette(tensor)[4]


def critic_stage(data, model, variant, directory, args):
    directory.mkdir(parents=True, exist_ok=True)
    dataset = data["evaluation"]
    indices = data["metadata"]["critic_indices"]
    collected = []
    started = time.perf_counter()
    for start in range(0, len(indices), args.batch_size):
        ids = indices[start:start + args.batch_size]
        cache = directory / "batches" / f"{start:07d}.npz"
        if cache.is_file():
            with np.load(cache, allow_pickle=False) as saved:
                if saved["indices"].tolist() != ids:
                    raise ValueError(f"Stale critic cache: {cache}")
                logits = saved["logits"]
        else:
            images = [read_image(dataset, i, args.image_size) for i in ids]
            logits = predict(model, images, args)
            write_npz(cache, indices=ids, logits=logits)
        collected.append(logits)
        if start % (args.batch_size * 20) == 0:
            print(f"Critic {data['info'].name}/{variant}: {min(start + len(ids), len(indices))}/{len(indices)}", flush=True)
    logits = np.concatenate(collected)
    labels = dataset.labels[indices]
    report = critic_report(labels, logits, data["info"].class_names, args.bootstrap, args.seed)
    report.update(variant=variant, dataset=data["info"].name, mode=args.mode,
                  architecture=type(model).__name__, eval_role=data["metadata"]["eval_role"],
                  elapsed_seconds_this_invocation=time.perf_counter() - started,
                  checkpoint=data["metadata"]["checkpoints"][variant],
                  scope="subset; NOT a full evaluation-split result" if args.critic_per_class is not None else "full configured evaluation split")
    write_npz(directory / "predictions.npz", indices=indices, labels=labels, logits=logits,
              probabilities=softmax(logits), class_names=np.array(data["info"].class_names))
    write_json(directory / "summary.json", report)
    metric_rows = [dict(metric=key, value=value["value"], ci95_low=value["ci95"][0], ci95_high=value["ci95"][1])
                   for key, value in report["metrics"].items()]
    write_csv(directory / "metrics.csv", metric_rows)
    write_csv(directory / "class_metrics.csv", [dict(
        class_id=c, emotion=name, n_images=report["class_counts"][c],
        **{f"{metric}_{suffix}": report["metrics"][f"class_{c}_{metric}"]["value"] if suffix == "value"
           else report["metrics"][f"class_{c}_{metric}"]["ci95"][0 if suffix == "low" else 1]
           for metric in ("precision", "recall", "f1") for suffix in ("value", "low", "high")})
        for c, name in enumerate(data["info"].class_names)])
    plot_critic(report, directory)
    return report


def plot_critic(report, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 2, figsize=(13, 5))
    bins = [b for b in report["calibration_bins"] if b["n"]]
    axes[0].plot([0, 1], [0, 1], "--", color="grey")
    axes[0].plot([b["confidence"] for b in bins], [b["accuracy"] for b in bins], "o-")
    axes[0].set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted confidence", ylabel="Observed accuracy",
                title=f"Reliability, n={report['n_images']} (15 bins)")
    matrix = np.array(report["confusion_matrix"])
    axes[1].imshow(matrix, cmap="Blues")
    ticks = np.arange(len(report["class_names"]))
    axes[1].set(xticks=ticks, yticks=ticks, xticklabels=report["class_names"], yticklabels=report["class_names"],
                xlabel="Predicted label", ylabel="True label", title="Confusion matrix (counts)")
    plt.setp(axes[1].get_xticklabels(), rotation=55, ha="right")
    for (r, c), value in np.ndenumerate(matrix):
        axes[1].text(c, r, str(value), ha="center", va="center", fontsize=8,
                     color="white" if value > matrix.max() / 2 else "black")
    figure.suptitle(f"{report['dataset']} / {report['variant']} — {report['eval_role']} ({report['mode']})")
    figure.tight_layout()
    figure.savefig(directory / "calibration_confusion.png", dpi=160)
    plt.close(figure)


class CachedBuilderMixin:
    """Share critic colour drops and identical reference fits across four builds."""

    def prepare_aligned_frequency(self, *args, **kwargs):
        if "reference" not in self.shared:
            result = super().prepare_aligned_frequency(*args, **kwargs)
            self.shared["reference"] = result, copy.deepcopy(self.rng.bit_generator.state)
        result, rng_state = self.shared["reference"]
        self.rng.bit_generator.state = copy.deepcopy(rng_state)
        return result

    def compute_global_color_drops(self, model, device, rgb01, lab, color_labels, tensor_tf, target_class):
        key = hashlib.sha256(rgb01.tobytes() + color_labels.tobytes() + str(target_class).encode()).hexdigest()
        cache = self.drop_dir / f"{key}.npz"
        if cache.is_file():
            with np.load(cache, allow_pickle=False) as saved:
                return saved["drops"], saved["proportions"]
        count = int(color_labels.max()) + 1
        images = [(rgb01 * 255).astype(np.uint8)]
        props = np.bincount(color_labels.ravel(), minlength=count) / color_labels.size
        for color_id in range(count):
            masked = lab.copy()
            masked[color_labels == color_id, 1:3] = 0
            images.append((np.clip(lab2rgb(masked), 0, 1) * 255).astype(np.uint8))
        logits = predict(model, images, self.run_args)[:, target_class]
        drops = logits[0] - logits[1:]
        write_npz(cache, drops=drops, proportions=props)
        return drops, props


class RevisionGlobalBuilder(CachedBuilderMixin, GlobalPaletteBuilder):
    pass


class RevisionRegionalBuilder(CachedBuilderMixin, RegionalPaletteBuilder):
    pass


def prototype_stage(data, model, cfg, directory, args):
    directory.mkdir(parents=True, exist_ok=True)
    shared = {}
    audit = {}
    reference_check = None
    for mode, weighting in product(("global", "regional"), ("frequency", "importance")):
        key = f"{mode}_{weighting}"
        output = directory / f"{key}.npz"
        started = time.perf_counter()
        if not output.is_file():
            print(f"Prototypes {data['info'].name}/{key}", flush=True)
            builder_type = RevisionGlobalBuilder if mode == "global" else RevisionRegionalBuilder
            builder = builder_type(model, cfg, data["info"].class_names, seed=args.seed)
            builder.shared = shared
            builder.run_args = args
            builder.drop_dir = directory / "neutralisation_cache"
            pending = directory / f"{key}.pending.npz"
            kwargs = dict(dataset=data["train"], output_path=pending, palette_k=args.palette_k,
                          global_k=args.global_k, sample_size=args.kmeans_samples,
                          max_images_per_class=args.train_per_class,
                          max_pixels_per_image=args.pixels_per_image, importance_weighting=weighting == "importance")
            if mode == "global":
                kwargs.update(topk_colors=8, max_pixels_per_class=args.pixels_per_class)
            else:
                kwargs.update(k_colors_per_sp=2, max_pixels_per_bucket=args.pixels_per_class, extractor=extractor(args))
            builder.build(**kwargs)
            write_json(directory / f"{key}.timing.json", dict(elapsed_seconds=time.perf_counter() - started))
            pending.replace(output)
        with np.load(output, allow_pickle=False) as saved:
            references = {name: saved[name] for name in saved.files if "_frequency_" in name}
            if reference_check is None:
                reference_check = references
            elif any(name not in references or not np.array_equal(value, references[name]) for name, value in reference_check.items()):
                raise ValueError("Factorial builds do not share identical colour-frequency references")
            missing = []
            for name in data["info"].class_names:
                if f"{name}_centers" not in saved:
                    missing.append(name)
                    continue
                centers, weights = saved[f"{name}_centers"], saved[f"{name}_weights"]
                if not np.isfinite(centers).all() or not np.isfinite(weights).all() or np.any(weights < 0) or not np.isclose(weights.sum(), 1, atol=1e-5):
                    raise ValueError(f"Invalid prototype: {key}/{name}")
            audit[key] = dict(missing_classes=missing, contributing_image_counts=saved["contributing_image_counts"].tolist(),
                              timing=json.loads((directory / f"{key}.timing.json").read_text()))
    write_json(directory / "audit.json", audit)
    return load_palettes(data, directory)


def load_palettes(data, directory):
    result = {}
    for mode, weighting in product(("global", "regional"), ("frequency", "importance")):
        key = f"{mode}_{weighting}"
        with np.load(directory / f"{key}.npz", allow_pickle=False) as saved:
            result[key] = {name: (saved[f"{name}_centers"], saved[f"{name}_weights"])
                           for name in data["info"].class_names if f"{name}_centers" in saved}
    return result


def method_specs():
    methods = [dict(method=f"{extraction}_{weighting}_{assignment}", extraction=extraction,
                    weighting=weighting, assignment=assignment, factorial=True)
               for extraction, weighting, assignment in product(("global", "regional"), ("frequency", "importance"), ("hard", "soft"))]
    # Literal Euclidean NN on importance-derived palettes is separately reported.
    methods += [dict(method=f"{extraction}_importance_nearest", extraction=extraction,
                     weighting="importance", assignment="nearest", factorial=False)
                for extraction in ("global", "regional")]
    return methods


def transfer_stage(data, model, palettes, quality, directory, args):
    dataset = data["evaluation"]
    names = data["info"].class_names
    all_rows = []
    for number, index in enumerate(data["metadata"]["selected_evaluation_indices"], 1):
        cache = directory / "images" / f"{index:07d}.json"
        if cache.is_file():
            all_rows.extend(json.loads(cache.read_text()))
            continue
        print(f"Transfers {data['info'].name}: image {number}/{len(data['metadata']['selected_evaluation_indices'])}", flush=True)
        source = read_image(dataset, index, args.image_size)
        segments = get_segments(source, args)
        before = predict(model, [source], args)[0]
        before_probs = softmax(before)
        rows, pending_rows, outputs = [], [], []
        for target_id, target in enumerate(names):
            if target_id == int(dataset.labels[index]):
                continue
            common = dict(image_index=index, source_path=dataset.paths[index], source_label=names[dataset.labels[index]],
                          target=target, target_id=target_id, input_target_logit=float(before[target_id]),
                          input_target_probability=float(before_probs[target_id]))
            rows.append(dict(common, method="identity", factorial=False, logit_gain=0., probability_gain=0.,
                             target_hit=int(before.argmax() == target_id), target_failure=1, operational_failure=0,
                             quality_warning=0, lpips=0. if args.quality == "full" else None,
                             dino_cosine=1. if args.quality == "full" else None, **image_quality(source, source, 0)))
            for spec in method_specs():
                palette = palettes[f"{spec['extraction']}_{spec['weighting']}"].get(target)
                row = dict(common, **spec)
                if palette is None:
                    rows.append(dict(row, operational_failure=1, target_failure=1, target_hit=0, error="missing_supportive_palette"))
                    continue
                output, gamut = transfer(source, segments, *palette, spec["assignment"], args.strength, args.tau, args.soft_topk)
                row.update(image_quality(source, output, gamut))
                pending_rows.append(row)
                outputs.append(output)
        if outputs:
            after = predict(model, outputs, args)
            qualities = quality.measure(source, outputs)
            for row, logits, measured in zip(pending_rows, after, qualities):
                target_id = row["target_id"]
                delta = float(logits[target_id] - before[target_id])
                row.update(measured)
                row.update(logit_gain=delta, probability_gain=float(softmax(logits)[target_id] - before_probs[target_id]),
                           target_hit=int(logits.argmax() == target_id), target_failure=int(delta <= 0), operational_failure=0,
                           quality_warning=int(row["gamut_fraction"] > .05 or
                                               (row["dino_cosine"] is not None and row["dino_cosine"] < .90)))
                rows.append(row)
        write_json(cache, rows)
        all_rows.extend(rows)
    write_csv(directory / "records.csv", all_rows)
    report = dict(
        n_source_images=len(data["metadata"]["selected_evaluation_indices"]), n_attempted_pairs_methods=len(all_rows),
        eval_role=data["metadata"]["eval_role"], quality=quality.metadata,
        overall=grouped_report(all_rows, ["method"], TRANSFER_FIELDS, args.bootstrap, args.seed),
        per_target=grouped_report(all_rows, ["method", "target"], TRANSFER_FIELDS, args.bootstrap, args.seed),
        factorial_effects={metric: factorial_contrasts(all_rows, metric, args.bootstrap, args.seed)
                           for metric in ("logit_gain", "probability_gain", "ssim_l", "lpips", "dino_cosine", "target_failure")},
        definitions=dict(target_failure="No positive target-logit gain, or missing palette. Not human emotion failure.",
                         operational_failure="Missing supportive prototype; no silent target exclusion.",
                         quality_warning="Predefined heuristic: >5% pre-clipping out-of-gamut pixels OR independent DINO cosine <0.90; not validated perceptual failure.",
                         uncertainty="95% source-image bootstrap after averaging targets per source image; paired factorial contrasts; not training-seed uncertainty.",
                         factorial="Three factors, 8 cells; effects = signed sum / 4, including interactions; complete pairs only for numeric outcomes."))
    write_json(directory / "summary.json", report)
    export_examples(data, palettes, all_rows, directory / "examples", args)
    return report


def export_examples(data, palettes, rows, directory, args):
    """Median gain, minimum gain, and worst available fidelity for EACH target."""
    directory.mkdir(parents=True, exist_ok=True)
    selections = []
    for target in data["info"].class_names:
        candidates = [row for row in rows if row["method"] == "regional_importance_soft"
                      and row["target"] == target and not row["operational_failure"]]
        if not candidates:
            selections.append(dict(target=target, error="No valid full-method output"))
            continue
        ordered = sorted(candidates, key=lambda row: (row["logit_gain"], row["image_index"]))
        difficult = max(candidates, key=lambda row: row["lpips"]) if args.quality == "full" else min(candidates, key=lambda row: row["ssim_rgb"])
        for kind, row in (("median_gain", ordered[len(ordered) // 2]), ("minimum_gain", ordered[0]), ("worst_fidelity", difficult)):
            source = read_image(data["evaluation"], row["image_index"], args.image_size)
            output, _ = transfer(source, get_segments(source, args), *palettes["regional_importance"][target],
                                 "soft", args.strength, args.tau, args.soft_topk)
            stem = f"{target}_{kind}_{row['image_index']}"
            Image.fromarray(source).save(directory / f"{stem}_input.png")
            Image.fromarray(output).save(directory / f"{stem}_output.png")
            sheet = Image.new("RGB", (args.image_size * 2, args.image_size + 42), "white")
            sheet.paste(Image.fromarray(source), (0, 42))
            sheet.paste(Image.fromarray(output), (args.image_size, 42))
            ImageDraw.Draw(sheet).text((5, 5), f"{target}: {kind}\nInput | output; logit gain {row['logit_gain']:.3f}", fill="black")
            sheet.save(directory / f"{stem}_pair.png")
            selections.append(dict(selection=kind, **row))
    write_json(directory / "selection.json", selections)


def counterfactual_stage(data, model, quality, directory, args):
    dataset = data["evaluation"]
    names = data["info"].class_names
    all_rows = []
    example_ids = {int(dataset.labels[index]): index for index in
                   reversed(data["metadata"]["selected_evaluation_indices"])}
    for number, index in enumerate(data["metadata"]["selected_evaluation_indices"], 1):
        cache = directory / "images" / f"{index:07d}.json"
        if cache.is_file():
            all_rows.extend(json.loads(cache.read_text()))
            continue
        print(f"Counterfactuals {data['info'].name}: image {number}/{len(data['metadata']['selected_evaluation_indices'])}", flush=True)
        source = read_image(dataset, index, args.image_size)
        lab = rgb2lab(source / 255.)
        segments = get_segments(source, args)
        regions = np.unique(segments)
        label_id = int(dataset.labels[index])
        neutral_images = [lab_to_image(intervention(lab, segments == region, "neutral"))[0] for region in regions]
        scores = predict(model, [source] + neutral_images, args)
        before = scores[0]
        neutral_drops = before[label_id] - scores[1:, label_id]
        selected_region = int(regions[np.argmax(neutral_drops)])
        selected = segments == selected_region
        rng = np.random.default_rng(args.seed + index)
        # Translating the SAME binary mask preserves area exactly. Choose the
        # lowest-overlap of 16 random shifts WITHOUT consulting critic scores.
        shifts = [(int(rng.integers(1, source.shape[0])), int(rng.integers(1, source.shape[1]))) for _ in range(16)]
        shifted_masks = [np.roll(selected, shift, axis=(0, 1)) for shift in shifts]
        overlap = [float((selected & candidate).sum() / (selected | candidate).sum()) for candidate in shifted_masks]
        control_id = int(np.argmin(overlap))
        masks = dict(attributed=selected, shifted_area_control=shifted_masks[control_id])
        write_npz(directory / "masks" / f"{index:07d}.npz", segments=segments,
                  attributed=masks["attributed"], shifted_area_control=masks["shifted_area_control"],
                  region_ids=regions, neutral_drops=neutral_drops)
        rows, pending, outputs = [], [], []
        for mask_name, mask in masks.items():
            for control in CONTROL_NAMES:
                row = dict(image_index=index, source_path=dataset.paths[index], source_label=names[label_id],
                           mask=mask_name, control=control, area_fraction=float(mask.mean()),
                           selected_region=selected_region, spatial_control_iou=overlap[control_id],
                           shift=list(shifts[control_id]), input_logit=float(before[label_id]))
                if mask_name == "shifted_area_control" and overlap[control_id] == 1:
                    rows.append(dict(row, operational_failure=1, error="No distinct spatial control mask"))
                    continue
                if control in {"boundary_chroma", "inpaint_chroma"} and mask.all():
                    rows.append(dict(row, operational_failure=1, error="No unmasked chroma context"))
                    continue
                modified = intervention(lab, mask, control)
                output, gamut = lab_to_image(modified)
                if control == "identity":
                    output, gamut = source.copy(), 0.
                row.update(image_quality(source, output, gamut))
                row["intended_max_abs_l_change"] = float(np.abs(modified[..., 0] - lab[..., 0]).max())
                pending.append(row)
                outputs.append(output)
        if outputs:
            after = predict(model, outputs, args)
            measured = quality.measure(source, outputs)
            for row, scores_after, metrics in zip(pending, after, measured):
                row.update(metrics)
                row.update(logit_drop=float(before[label_id] - scores_after[label_id]),
                           probability_drop=float(softmax(before)[label_id] - softmax(scores_after)[label_id]),
                           operational_failure=0)
            neutral_by_mask = {row["mask"]: row["logit_drop"] for row in pending if row["control"] == "neutral"}
            for row in pending:
                row["same_sign_as_neutral"] = int(np.sign(row["logit_drop"]) == np.sign(neutral_by_mask[row["mask"]]))
            rows.extend(pending)
            if index == example_ids[label_id]:
                save_counterfactual_examples(source, outputs, pending, directory / "examples", names[label_id], args.image_size)
        # Cache only after all records/figures for this image are safely saved.
        write_json(cache, rows)
        all_rows.extend(rows)
    write_csv(directory / "records.csv", all_rows)
    metrics = ["logit_drop", "probability_drop", "same_sign_as_neutral", "operational_failure"] + QUALITY_FIELDS
    # Pair attributed and area-matched control effects within the SAME image.
    matched = {}
    for row in all_rows:
        matched.setdefault((row["image_index"], row["control"]), {})[row["mask"]] = row
    paired = []
    for (index, control), values in matched.items():
        a, b = values.get("attributed"), values.get("shifted_area_control")
        if a and b and not a["operational_failure"] and not b["operational_failure"]:
            paired.append(dict(image_index=index, control=control, attributed_minus_control=a["logit_drop"] - b["logit_drop"]))
    report = dict(n_source_images=len(data["metadata"]["selected_evaluation_indices"]),
                  eval_role=data["metadata"]["eval_role"], quality=quality.metadata,
                  overall=grouped_report(all_rows, ["mask", "control"], metrics, args.bootstrap, args.seed),
                  per_emotion=grouped_report(all_rows, ["source_label", "mask", "control"], metrics, args.bootstrap, args.seed),
                  paired_spatial_controls=grouped_report(paired, ["control"], ["attributed_minus_control"], args.bootstrap, args.seed),
                  definitions=dict(
                      attribution="Largest true-label-logit drop under regional chroma neutralisation (even if all drops are negative).",
                      selection_bias="Neutralisation selects the attributed region: its own effect is selection-biased, not an independent validation score.",
                      spatial_control="Same binary mask translated with wraparound; lowest IoU of 16 seeded random shifts; exact equal area, not guaranteed semantic equivalence.",
                      chroma_controls="Boundary median a/b replacement and biharmonic a/b inpainting; heuristic contextual plausibility, no generative/human naturalness guarantee.",
                      hue_saturation="Hue +/-30 and +/-60 degrees in LAB a/b; chroma scales 0.5 and 1.5. L fixed before gamut mapping.",
                      interpretation="Model-specific intervention sensitivity only. Neither human perceptual causality nor proof of OOD-free interventions.",
                      sign_agreement="Descriptive only; hue/saturation changes are not required to agree with neutralisation."))
    write_json(directory / "summary.json", report)
    return report


def save_counterfactual_examples(source, outputs, rows, directory, emotion, size):
    directory.mkdir(parents=True, exist_ok=True)
    columns = 5
    count = len(outputs) + 1
    sheet = Image.new("RGB", (columns * size, ((count + columns - 1) // columns) * (size + 42)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (rgb, label) in enumerate([(source, "Input")] +
                                   [(image, f"{row['mask']}\n{row['control']}: {row['logit_drop']:.3f}")
                                    for image, row in zip(outputs, rows)]):
        x, y = (i % columns) * size, (i // columns) * (size + 42)
        sheet.paste(Image.fromarray(rgb), (x, y + 42))
        draw.text((x + 3, y + 3), label, fill="black")
    sheet.save(directory / f"{emotion}_first_seeded_image.png")
