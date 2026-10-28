"""Fixed LAB interventions and matched hard/soft palette assignment.

All reported output metrics are computed after gamut clipping and uint8
quantisation, on exactly the image supplied to the critic.
"""

import numpy as np
from scipy.ndimage import binary_dilation
from skimage.color import rgb2lab
from skimage.metrics import structural_similarity
from skimage.restoration import inpaint_biharmonic


def lab_to_image(lab):
    """D65 LAB -> unclipped sRGB, recording gamut violations BEFORE clipping."""
    lab = np.asarray(lab, dtype=np.float64)
    fy = (lab[..., 0] + 16) / 116
    f = np.stack([fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200], axis=-1)
    xyz = np.where(f > 6 / 29, f ** 3, 3 * (6 / 29) ** 2 * (f - 4 / 29))
    xyz *= np.array([.95047, 1, 1.08883])
    matrix = np.array([[3.2404542, -1.5371385, -.4985314],
                       [-.9692660, 1.8760108, .0415560],
                       [.0556434, -.2040259, 1.0572252]])
    linear = xyz @ matrix.T
    rgb = np.where(linear <= .0031308, 12.92 * linear,
                   1.055 * np.maximum(linear, 0) ** (1 / 2.4) - .055)
    if not np.isfinite(rgb).all():
        raise ValueError("Non-finite colour conversion")
    gamut_fraction = float(np.any((rgb < -1e-4) | (rgb > 1.0001), axis=-1).mean())
    quantised = np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    return quantised, gamut_fraction


def transfer(rgb, segments, centers, weights, assignment, strength=.6, tau=12., topk=3):
    if assignment not in {"hard", "soft", "nearest"}:
        raise ValueError(f"Unknown assignment {assignment}")
    if not 0 <= strength <= 1 or tau <= 0 or topk < 1:
        raise ValueError("Invalid fixed transfer parameters")
    weights = np.asarray(weights, dtype=np.float64)
    if not np.isfinite(centers).all() or not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("Invalid palette")
    lab = rgb2lab(np.asarray(rgb, dtype=np.float64) / 255)
    out = lab.copy()
    for region in np.unique(segments):
        mask = segments == region
        mean_ab = lab[mask, 1:3].mean(axis=0)
        distances = np.linalg.norm(centers[:, 1:3] - mean_ab, axis=1)
        if assignment == "nearest":
            target_ab = centers[np.argmin(distances), 1:3]
        else:
            eligible = np.flatnonzero(weights > 0)
            ids = eligible[np.argsort(distances[eligible], kind="stable")[:topk]]
            scores = -distances[ids] / tau + np.log(weights[ids] / weights.sum())
            if assignment == "hard":
                target_ab = centers[ids[np.argmax(scores)], 1:3]
            else:
                probabilities = np.exp(scores - scores.max())
                probabilities /= probabilities.sum()
                target_ab = probabilities @ centers[ids, 1:3]
        out[mask, 1:3] = (1 - strength) * lab[mask, 1:3] + strength * target_ab
    return lab_to_image(out)


CONTROL_NAMES = ("identity", "neutral", "boundary_chroma", "inpaint_chroma",
                 "hue_minus30", "hue_plus30", "hue_minus60", "hue_plus60",
                 "saturation_0.5", "saturation_1.5")


def intervention(lab, mask, name):
    """Change only a/b within mask. Context controls are heuristic, not guaranteed natural."""
    lab = np.asarray(lab)
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        raise ValueError("Empty intervention mask")
    if name not in CONTROL_NAMES:
        raise ValueError(name)
    out = lab.copy()
    if name == "identity":
        return out
    if name == "neutral":
        out[mask, 1:3] = 0
    elif name in {"boundary_chroma", "inpaint_chroma"}:
        if mask.all():
            raise ValueError("Context replacement requires unmasked pixels")
        if name == "boundary_chroma":
            ring = binary_dilation(mask, iterations=3) & ~mask
            if not ring.any():
                raise ValueError("No context boundary")
            out[mask, 1:3] = np.median(lab[ring, 1:3], axis=0)
        else:
            # Signed LAB channels are rescaled to [0,1] for inpainting.
            ab = (lab[..., 1:3] + 128) / 255
            repaired = inpaint_biharmonic(ab, mask, channel_axis=-1)
            out[mask, 1:3] = repaired[mask] * 255 - 128
    elif name.startswith("hue_"):
        amount = float(name.removeprefix("hue_").replace("minus", "-").replace("plus", ""))
        angle = np.deg2rad(amount)
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        out[mask, 1:3] = lab[mask, 1:3] @ rotation.T
    else:
        out[mask, 1:3] *= float(name.split("_")[1])
    return out


def colourfulness(rgb):
    rgb = np.asarray(rgb, dtype=np.float64)
    rg = rgb[..., 0] - rgb[..., 1]
    yb = .5 * (rgb[..., 0] + rgb[..., 1]) - rgb[..., 2]
    return float(np.hypot(rg.std(), yb.std()) + .3 * np.hypot(rg.mean(), yb.mean()))


def image_quality(source, output, gamut_fraction):
    source_lab = rgb2lab(source / 255.)
    output_lab = rgb2lab(output / 255.)
    window = min(7, min(source.shape[:2]))
    window -= int(window % 2 == 0)
    return dict(
        ssim_rgb=float(structural_similarity(source, output, channel_axis=-1, data_range=255, win_size=window)),
        ssim_l=float(structural_similarity(source_lab[..., 0], output_lab[..., 0], data_range=100, win_size=window)),
        mean_delta_e76=float(np.linalg.norm(source_lab - output_lab, axis=-1).mean()),
        mean_abs_l_change=float(np.abs(source_lab[..., 0] - output_lab[..., 0]).mean()),
        gamut_fraction=float(gamut_fraction),
        boundary_channel_fraction=float(np.any((output == 0) | (output == 255), axis=-1).mean()),
        colourfulness_change=colourfulness(output) - colourfulness(source),
    )
