"""Expanded factorial, cross-critic, and score-independent control experiments."""

import json
from itertools import product

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
from skimage.color import rgb2lab

from .colour import CONTROL_NAMES, image_quality, intervention, lab_to_image, transfer
from .core import grouped_report, softmax, write_csv, write_json, write_npz
from .runtime import predict, read_image
from .stages import get_segments, QUALITY_FIELDS
from .comprehensive_utils import crossed_summary, paired_factorial_rows


FULL_METHOD = "regional_importance_learned_soft"
FACTORS = dict(extraction="regional", weighting="importance", mass="learned", assignment="soft")
OUTCOMES = ["logit_gain", "probability_gain", "target_hit", "target_failure", "operational_failure"]
QUALITY = QUALITY_FIELDS + ["chroma_prior_nll", "chroma_prior_nll_change", "quality_warning"]


def comprehensive_methods():
    return [dict(method="_".join(values), factorial=True, **dict(zip(FACTORS, values)))
            for values in product(("global", "regional"), ("frequency", "importance"),
                                  ("uniform", "learned"), ("hard", "soft"))]


def recolour(source, segments, palette, method, args):
    centers, weights = palette
    if method["mass"] == "uniform":
        weights = np.ones_like(weights) / len(weights)
    return transfer(source, segments, centers, weights, method["assignment"], args.strength, args.tau, args.soft_topk)


def quality_records(source, outputs, gamuts, quality, prior):
    learned = quality.measure(source, outputs)
    original_nll = prior.nll(source)
    result = []
    for output, gamut, deep in zip(outputs, gamuts, learned):
        record = dict(**image_quality(source, output, gamut), **deep)
        nll = prior.nll(output)
        record.update(chroma_prior_nll=nll, chroma_prior_nll_change=nll - original_nll,
                      quality_warning=int(gamut > .05 or (deep["dino_cosine"] is not None and deep["dino_cosine"] < .9)))
        result.append(record)
    return result


def expanded_transfer(data, models, palettes, quality, prior, directory, args):
    names = data["info"].class_names
    dataset = data["evaluation"]
    all_rows = []
    selected = data["metadata"]["selected_evaluation_indices"]
    for number, index in enumerate(selected, 1):
        path = directory / "images" / f"{index:07d}.json"
        if path.exists():
            all_rows.extend(json.loads(path.read_text()))
            continue
        print(f"Expanded transfer {data['info'].name}, seed={args.seed}: {number}/{len(selected)}", flush=True)
        source = read_image(dataset, index, args.image_size)
        segments = get_segments(source, args)
        before = {name: predict(model, [source], args)[0] for name, model in models.items()}
        identity_quality=quality_records(source,[source],[0.],quality,prior)[0]
        rows, outputs, gamuts, pending = [], [], [], []
        for target_id, target in enumerate(names):
            if target_id == int(dataset.labels[index]):
                continue
            common = dict(seed=args.seed, image_index=index, source_label=names[dataset.labels[index]],
                          target_id=target_id, target=target, eval_role=data["metadata"]["eval_role"])
            identity = dict(common, method="identity", factorial=False, evaluators={})
            identity.update(identity_quality)
            for evaluator, logits in before.items():
                identity["evaluators"][evaluator] = dict(logit_gain=0., probability_gain=0.,
                    target_hit=int(logits.argmax() == target_id), target_failure=1, operational_failure=0)
            rows.append(identity)
            for spec in comprehensive_methods():
                row = dict(common, **spec, evaluators={})
                palette = palettes[f"{spec['extraction']}_{spec['weighting']}"].get(target)
                if palette is None:
                    row["error"] = "missing_supportive_palette"
                    row["evaluators"] = {name: dict(operational_failure=1, target_failure=1, target_hit=0) for name in models}
                    rows.append(row)
                    continue
                output, gamut = recolour(source, segments, palette, spec, args)
                outputs.append(output)
                gamuts.append(gamut)
                pending.append(row)
        if outputs:
            measures = quality_records(source, outputs, gamuts, quality, prior)
            for row, measure in zip(pending, measures):
                row.update(measure)
            for evaluator, model in models.items():
                after = predict(model, outputs, args)
                for row, logits in zip(pending, after):
                    target_id = row["target_id"]
                    gain = float(logits[target_id] - before[evaluator][target_id])
                    row["evaluators"][evaluator] = dict(logit_gain=gain,
                        probability_gain=float(softmax(logits)[target_id] - softmax(before[evaluator])[target_id]),
                        target_hit=int(logits.argmax() == target_id), target_failure=int(gain <= 0), operational_failure=0)
            rows.extend(pending)
        write_json(path, rows)
        all_rows.extend(rows)
    expanded = expand_evaluators(all_rows)
    write_csv(directory / "outcomes.csv", [{key: value for key, value in row.items() if key not in QUALITY} for row in expanded])
    report = summarize_transfer(all_rows, args)
    write_json(directory / "summary.json", report)
    save_transfer_examples(data, palettes, all_rows, directory / "examples", args)
    return report


def expand_evaluators(rows):
    return [dict({key: value for key, value in row.items() if key != "evaluators"}, evaluator=name, **metrics)
            for row in rows for name, metrics in row["evaluators"].items()]


def summarize_transfer(rows, args):
    expanded = expand_evaluators(rows)
    effects = {}
    for metric in ("logit_gain", "probability_gain", "target_failure"):
        contrast_rows = paired_factorial_rows(expanded, metric, FACTORS)
        effects[metric] = crossed_summary(contrast_rows, ["evaluator", "effect"], ["value"], args.bootstrap, args.eval_seed)
    return dict(n_unique_images=len(set(r["image_index"] for r in rows)), seeds=sorted(set(r["seed"] for r in rows)),
                n_generated_comparisons=len(rows),
                overall=crossed_summary(expanded, ["method", "evaluator"], OUTCOMES, args.bootstrap, args.eval_seed),
                per_target=crossed_summary(expanded, ["method", "evaluator", "target"], OUTCOMES, args.bootstrap, args.eval_seed),
                quality=crossed_summary(rows, ["method"], QUALITY, args.bootstrap, args.eval_seed),
                quality_per_target=crossed_summary(rows, ["method", "target"], QUALITY, args.bootstrap, args.eval_seed),
                factorial_effects=effects,
                definitions=dict(
                    design="2x2x2x2: global/regional extraction x frequency/importance palette construction x uniform/learned assignment masses x hard/soft assignment.",
                    mass_control="For a fixed extraction/construction combination, uniform and learned masses use EXACTLY the same palette centres. Uniform-hard is literal nearest-neighbour assignment.",
                    evaluator="Only the primary critic builds palettes. Other checkpoints independently score ALL outputs; this is cross-model robustness, not human emotion validation.",
                    uncertainty="Crossed bootstrap of palette seeds and the SAME source-image IDs; repeated targets averaged within image. Training-checkpoint uncertainty is excluded.",
                    naturalness="Training-only chroma histogram support is a distribution proxy, NOT a validated human naturalness score.",
                    failure="Target failure: no positive target-logit gain or missing palette. Quality warning: >5% gamut violations or DINO cosine <0.90 (heuristic)."))


def save_transfer_examples(data, palettes, rows, directory, args):
    directory.mkdir(parents=True, exist_ok=True)
    selected = []
    spec = next(m for m in comprehensive_methods() if m["method"] == FULL_METHOD)
    for target in data["info"].class_names:
        group = [r for r in rows if r["method"] == FULL_METHOD and r["target"] == target
                 and not r["evaluators"][args.critic_variant]["operational_failure"]]
        if not group:
            selected.append(dict(target=target, error="missing_supportive_palette"))
            continue
        ordered = sorted(group, key=lambda row: (row["evaluators"][args.critic_variant]["logit_gain"], row["image_index"]))
        worst_quality = max(group, key=lambda row: row["lpips"]) if args.quality == "full" else min(group, key=lambda row: row["ssim_rgb"])
        for category, row in (("median_gain", ordered[len(ordered)//2]), ("minimum_gain", ordered[0]), ("worst_fidelity", worst_quality)):
            rgb = read_image(data["evaluation"], row["image_index"], args.image_size)
            output, _ = recolour(rgb, get_segments(rgb, args), palettes["regional_importance"][target], spec, args)
            stem = f"{target}_{category}_{row['image_index']}"
            Image.fromarray(rgb).save(directory / f"{stem}_input.png")
            Image.fromarray(output).save(directory / f"{stem}_output.png")
            canvas = Image.new("RGB", (2*args.image_size, args.image_size+42), "white")
            canvas.paste(Image.fromarray(rgb), (0,42)); canvas.paste(Image.fromarray(output), (args.image_size,42))
            gain = row["evaluators"][args.critic_variant]["logit_gain"]
            ImageDraw.Draw(canvas).text((4,4), f"Target {target}: {category}\nInput | output; primary logit gain {gain:.3f}", fill="black")
            canvas.save(directory / f"{stem}_pair.png")
            selected.append(dict(selection=category, **row))
    write_json(directory / "selection.json", selected)


def luminance_matched_chroma(lab, mask):
    """Local, luminance-matched donor a/b interpolation; no learned inpainting."""
    if mask.all() or not mask.any():
        raise ValueError("Chroma donors require both masked and unmasked pixels")
    yy, xx = np.indices(mask.shape)
    # L distance scaled by 20, spatial distances by image size. Fixed a priori.
    features = np.stack([lab[...,0]/20, yy/mask.shape[0], xx/mask.shape[1]], axis=-1)
    tree = cKDTree(features[~mask])
    k = min(8, int((~mask).sum()))
    distance, ids = tree.query(features[mask], k=k)
    distance, ids = distance.reshape(-1,k), ids.reshape(-1,k)
    weights = 1 / np.maximum(distance, 1e-6)
    weights /= weights.sum(axis=1, keepdims=True)
    output = lab.copy()
    output[mask,1:3] = np.sum(lab[~mask,1:3][ids] * weights[...,None], axis=1)
    return output


def make_control_masks(segments, neutral_drops, seed):
    region_ids = np.unique(segments)
    rng = np.random.default_rng(seed)
    independent_id = int(rng.choice(region_ids))  # no critic scores consulted
    selected_id = int(region_ids[np.argmax(neutral_drops)])
    attributed = segments == selected_id
    shifts = [(int(rng.integers(1,segments.shape[0])), int(rng.integers(1,segments.shape[1]))) for _ in range(16)]
    shifted = [np.roll(attributed, shift, axis=(0,1)) for shift in shifts]
    ious = [float((attributed & other).sum() / (attributed | other).sum()) for other in shifted]
    chosen = int(np.argmin(ious))
    return dict(score_independent_region=segments == independent_id, attributed=attributed,
                shifted_area_control=shifted[chosen]), dict(independent_region=independent_id,
                attributed_region=selected_id, shift=shifts[chosen], spatial_control_iou=ious[chosen])


def paired_control_rows(expanded):
    lookup={(row["image_index"],row["evaluator"],row["mask"],row["control"]):row for row in expanded}
    spatial,neutral_comparisons=[],[]
    for row in expanded:
        if row.get("operational_failure") or row.get("logit_drop") is None:
            continue
        index,evaluator,mask,control=(row[key] for key in ("image_index","evaluator","mask","control"))
        if mask=="attributed":
            other=lookup.get((index,evaluator,"shifted_area_control",control),{})
            if other.get("logit_drop") is not None:
                spatial.append(dict(image_index=index,evaluator=evaluator,control=control,
                    attributed_minus_shifted_logit_drop=row["logit_drop"]-other["logit_drop"],
                    attributed_minus_shifted_probability_drop=row["probability_drop"]-other["probability_drop"]))
        neutral=lookup.get((index,evaluator,mask,"neutral"),{})
        if control not in {"identity","neutral"} and neutral.get("logit_drop") is not None:
            neutral_comparisons.append(dict(image_index=index,evaluator=evaluator,mask=mask,control=control,
                logit_drop_minus_neutral=row["logit_drop"]-neutral["logit_drop"],
                sign_agreement_with_neutral=int(np.sign(row["logit_drop"])==np.sign(neutral["logit_drop"]))))
    return spatial,neutral_comparisons


def expanded_counterfactuals(data, models, quality, prior, directory, args):
    dataset = data["evaluation"]
    names = data["info"].class_names
    all_rows = []
    controls = list(CONTROL_NAMES) + ["luminance_matched_chroma"]
    selected = data["metadata"]["selected_evaluation_indices"]
    example_ids = {int(dataset.labels[i]):i for i in reversed(selected)}
    for number, index in enumerate(selected,1):
        cache = directory / "images" / f"{index:07d}.json"
        if cache.exists():
            all_rows.extend(json.loads(cache.read_text())); continue
        print(f"Expanded controls {data['info'].name}: {number}/{len(selected)}", flush=True)
        rgb = read_image(dataset,index,args.image_size)
        lab = rgb2lab(rgb/255.)
        segments = get_segments(rgb,args)
        true_id = int(dataset.labels[index])
        before = {name:predict(model,[rgb],args)[0] for name,model in models.items()}
        neutral_images = [lab_to_image(intervention(lab,segments==r,"neutral"))[0] for r in np.unique(segments)]
        ranked = predict(models[args.critic_variant],neutral_images,args)[:,true_id]
        drops = before[args.critic_variant][true_id] - ranked
        masks, selection = make_control_masks(segments,drops,args.eval_seed+index)
        write_npz(directory / "masks" / f"{index:07d}.npz", **masks, segments=segments, neutral_drops=drops)
        rows, pending, outputs, gamuts = [], [], [], []
        for mask_name,mask in masks.items():
            for control in controls:
                row = dict(seed=args.eval_seed,image_index=index,source_label=names[true_id],mask=mask_name,
                           control=control,area_fraction=float(mask.mean()),evaluators={},**selection)
                unavailable = (mask_name=="shifted_area_control" and selection["spatial_control_iou"]==1)
                unavailable |= bool(mask.all() and control in {"boundary_chroma","inpaint_chroma","luminance_matched_chroma"})
                if unavailable:
                    row.update(error="No distinct spatial control or no unmasked donor context")
                    row["evaluators"]={name:dict(operational_failure=1) for name in models}
                    rows.append(row); continue
                modified = luminance_matched_chroma(lab,mask) if control=="luminance_matched_chroma" else intervention(lab,mask,control)
                output,gamut = lab_to_image(modified)
                if control=="identity": output,gamut=rgb.copy(),0.
                row["intended_max_abs_l_change"]=float(np.abs(modified[...,0]-lab[...,0]).max())
                pending.append(row); outputs.append(output); gamuts.append(gamut)
        if outputs:
            for row,measure in zip(pending,quality_records(rgb,outputs,gamuts,quality,prior)):
                row.update(measure)
            for evaluator,model in models.items():
                after=predict(model,outputs,args)
                for row,logits in zip(pending,after):
                    row["evaluators"][evaluator]=dict(logit_drop=float(before[evaluator][true_id]-logits[true_id]),
                        probability_drop=float(softmax(before[evaluator])[true_id]-softmax(logits)[true_id]),operational_failure=0)
            rows.extend(pending)
            if index==example_ids[true_id]:
                for mask_name in masks:
                    keep=[i for i,r in enumerate(pending) if r["mask"]==mask_name]
                    save_control_gallery(rgb,[outputs[i] for i in keep],[pending[i] for i in keep],
                        directory/"examples"/f"{names[true_id]}_{mask_name}.png",args)
        write_json(cache,rows); all_rows.extend(rows)
    expanded=expand_evaluators(all_rows)
    spatial,neutral_comparisons=paired_control_rows(expanded)
    report=dict(n_unique_images=len(selected),
        outcomes=grouped_report(expanded,["mask","control","evaluator"],["logit_drop","probability_drop","operational_failure"],args.bootstrap,args.eval_seed),
        per_emotion=grouped_report(expanded,["source_label","mask","control","evaluator"],["logit_drop","probability_drop","operational_failure"],args.bootstrap,args.eval_seed),
        quality=grouped_report(all_rows,["mask","control"],QUALITY,args.bootstrap,args.eval_seed),
        paired_spatial=grouped_report(spatial,["evaluator","control"],
            ["attributed_minus_shifted_logit_drop","attributed_minus_shifted_probability_drop"],args.bootstrap,args.eval_seed),
        paired_neutral_sensitivity=grouped_report(neutral_comparisons,["evaluator","mask","control"],
            ["logit_drop_minus_neutral","sign_agreement_with_neutral"],args.bootstrap,args.eval_seed),
        definitions=dict(primary_mask="One merged region drawn uniformly by a fixed seed WITHOUT consulting critic scores; independent of neutralisation ranking.",
                         attributed_mask="Secondary analysis: maximum primary-critic neutralisation drop, therefore selection-biased for that critic/control.",
                         spatial_comparison="Within-image attributed minus shifted same-area mask; the translated mask need not respect object boundaries. Descriptive only: selection bias remains.",
                         contextual_plausibility="Boundary median, biharmonic a/b inpainting and local luminance-matched donor chroma. These are contextual heuristics, not guaranteed human-natural outputs.",
                         models="All critics score identical outputs. Other critics did not select the attributed mask.",
                         interpretation="Model-specific intervention sensitivity; not human perceptual causality."))
    write_json(directory/"summary.json",report)
    write_csv(directory/"outcomes.csv",[{k:v for k,v in row.items() if k not in QUALITY} for row in expanded])
    return report


def save_control_gallery(source,outputs,rows,path,args):
    path.parent.mkdir(parents=True,exist_ok=True)
    size=args.image_size; columns=4; count=len(outputs)+1
    image=Image.new("RGB",(columns*size,((count+columns-1)//columns)*(size+42)),"white")
    entries=[(source,"Input")]+[(out,f"{row['control']}\ndrop {row['evaluators'][args.critic_variant]['logit_drop']:.3f}") for out,row in zip(outputs,rows)]
    for i,(rgb,label) in enumerate(entries):
        x,y=(i%columns)*size,(i//columns)*(size+42)
        image.paste(Image.fromarray(rgb),(x,y+42)); ImageDraw.Draw(image).text((x+3,y+3),label,fill="black")
    image.save(path)
