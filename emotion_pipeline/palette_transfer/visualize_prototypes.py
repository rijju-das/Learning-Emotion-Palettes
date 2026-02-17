import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
from skimage.color import lab2rgb

from .prototype_palette import load_prototypes


def _lab_palette_to_rgb(lab: np.ndarray) -> np.ndarray:
    rgb = lab2rgb(lab.reshape(1, -1, 3)).reshape(-1, 3)
    return np.clip(rgb, 0, 1)


def _render_palette_strip(
    label: str,
    centers_lab: np.ndarray,
    weights: np.ndarray,
    width: int,
    height: int,
) -> Image.Image:
    k = centers_lab.shape[0]
    rgb = _lab_palette_to_rgb(centers_lab)

    image = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(image)

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    except (OSError, IOError):
        font = ImageFont.load_default()

    label_pad = 120
    bar_x0 = label_pad
    bar_width = width - label_pad - 10
    bar_height = height - 20
    bar_y0 = 10

    draw.text((10, height // 2), label, fill=(0, 0, 0), font=font, anchor="lm")

    if bar_width <= 0:
        return image

    if weights is None or weights.size != k:
        weights = np.full(k, 1.0 / max(1, k), dtype=np.float32)

    weights = np.maximum(weights, 0)
    if float(weights.sum()) == 0:
        weights = np.full(k, 1.0 / max(1, k), dtype=np.float32)
    else:
        weights = weights / float(weights.sum())

    x = bar_x0
    for idx in range(k):
        w = int(round(weights[idx] * bar_width))
        if idx == k - 1:
            w = bar_x0 + bar_width - x
        color = tuple(int(c * 255) for c in rgb[idx])
        draw.rectangle([x, bar_y0, x + w, bar_y0 + bar_height], fill=color, outline=(0, 0, 0))
        x += w

    return image


def visualize_prototypes(prototype_path: Path, output_dir: Path, width: int, row_height: int):
    palettes = load_prototypes(prototype_path)
    if not palettes:
        raise ValueError("No palettes found in the prototype file.")

    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for label, palette in palettes.items():
        strip = _render_palette_strip(
            label=label,
            centers_lab=palette.centers_lab,
            weights=palette.weights,
            width=width,
            height=row_height,
        )
        rows.append(strip)

    total_height = row_height * len(rows)
    canvas = Image.new("RGB", (width, total_height), color=(255, 255, 255))

    y = 0
    for strip in rows:
        canvas.paste(strip, (0, y))
        y += row_height

    out_path = output_dir / "prototype_palettes.png"
    canvas.save(out_path)
    print(f"Saved: {out_path}")

    stats_rows, hue_histograms = _save_palette_stats(palettes, output_dir)
    _save_palette_plots(stats_rows, hue_histograms, output_dir)


def _save_palette_stats(palettes: dict, output_dir: Path):
    stats_rows = []
    hue_histograms = {}
    hue_bins = np.linspace(0, 360, 19)  # 18 bins of 20 degrees

    for label, palette in palettes.items():
        centers = np.asarray(palette.centers_lab, dtype=np.float32)
        weights = np.asarray(palette.weights, dtype=np.float32)
        if centers.size == 0:
            continue

        if weights.size != centers.shape[0]:
            weights = np.full(centers.shape[0], 1.0 / max(1, centers.shape[0]), dtype=np.float32)
        else:
            weights = np.maximum(weights, 0)
            wsum = float(weights.sum())
            if wsum == 0:
                weights = np.full(centers.shape[0], 1.0 / max(1, centers.shape[0]), dtype=np.float32)
            else:
                weights = weights / wsum

        L = centers[:, 0]
        a = centers[:, 1]
        b = centers[:, 2]
        chroma = np.sqrt(a ** 2 + b ** 2)
        hue = (np.degrees(np.arctan2(b, a)) + 360.0) % 360.0

        mean_L = float(np.sum(weights * L))
        mean_chroma = float(np.sum(weights * chroma))

        hist, _ = np.histogram(hue, bins=hue_bins, weights=weights, density=False)
        hue_histograms[label] = {
            "bins": hue_bins.tolist(),
            "hist": hist.tolist(),
        }

        stats_rows.append({
            "emotion": label,
            "mean_L": mean_L,
            "mean_chroma": mean_chroma,
        })

    stats_path = output_dir / "prototype_stats.csv"
    with open(stats_path, "w") as f:
        f.write("emotion,mean_L,mean_chroma\n")
        for row in stats_rows:
            f.write(f"{row['emotion']},{row['mean_L']:.4f},{row['mean_chroma']:.4f}\n")
    print(f"Saved: {stats_path}")

    hue_path = output_dir / "prototype_hue_hist.json"
    with open(hue_path, "w") as f:
        json.dump(hue_histograms, f, indent=2)
    print(f"Saved: {hue_path}")

    return stats_rows, hue_histograms


def _save_palette_plots(stats_rows: list[dict], hue_histograms: dict, output_dir: Path):
    if not stats_rows:
        return

    emotions = [row["emotion"] for row in stats_rows]
    mean_L = [row["mean_L"] for row in stats_rows]
    mean_chroma = [row["mean_chroma"] for row in stats_rows]

    fig, ax = plt.subplots(figsize=(12, 4))
    x = np.arange(len(emotions))
    bar_width = 0.4
    ax.bar(x - bar_width / 2, mean_L, width=bar_width, color="#4C78A8", label="Mean L*")
    ax.bar(x + bar_width / 2, mean_chroma, width=bar_width, color="#F58518", label="Mean Chroma (C*)")
    ax.set_title("Mean L* and Chroma (C*)")
    ax.set_ylabel("Value")
    ax.set_xticks(x)
    ax.set_xticklabels(emotions, rotation=45)
    ax.legend()

    fig.tight_layout()
    out_path = output_dir / "prototype_stats_plot.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")

    # Hue histogram heatmap
    labels = [label for label in emotions if label in hue_histograms]
    if not labels:
        return

    hue_bins = np.array(hue_histograms[labels[0]]["bins"], dtype=np.float32)
    bin_centers = (hue_bins[:-1] + hue_bins[1:]) / 2.0
    hist_matrix = []
    for label in labels:
        hist = np.array(hue_histograms[label]["hist"], dtype=np.float32)
        if hist.sum() > 0:
            hist = hist / hist.sum()
        hist_matrix.append(hist)
    hist_matrix = np.vstack(hist_matrix)

    fig, ax = plt.subplots(figsize=(10, 4))
    im = ax.imshow(hist_matrix, aspect="auto", cmap="viridis")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xticks(range(len(bin_centers)))
    ax.set_xticklabels([f"{int(c)}" for c in bin_centers], rotation=45)
    ax.set_xlabel("Hue angle (degrees)")
    ax.set_title("Hue Distribution (weighted)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    hue_out = output_dir / "prototype_hue_heatmap.png"
    fig.savefig(hue_out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {hue_out}")


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prototype", required=True, help="Path to prototypes.npz")
    ap.add_argument("--output_dir", required=True, help="Directory for visualization output")
    ap.add_argument("--width", type=int, default=1200)
    ap.add_argument("--row_height", type=int, default=80)
    return ap


def main():
    args = build_parser().parse_args()
    visualize_prototypes(
        prototype_path=Path(args.prototype),
        output_dir=Path(args.output_dir),
        width=args.width,
        row_height=args.row_height,
    )


if __name__ == "__main__":
    main()
