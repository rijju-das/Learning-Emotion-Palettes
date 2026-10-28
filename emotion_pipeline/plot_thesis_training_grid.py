"""Regenerate the thesis emotion-critic training plots from saved histories."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


DATASETS = (
    ("emoset_new", "EmoSet-CT"),
    ("emotion6", "Emotion6-CT"),
    ("dvisa", "D-ViSA"),
)
VARIANTS = ("base", "extended", "attention")
COLORS = {
    "base": "#1f77b4",
    "extended": "#ff7f0e",
    "attention": "#2ca02c",
}
DISPLAY_NAMES = {
    "base": "Base",
    "extended": "Extended",
    "attention": "Attention",
}


def load_histories(checkpoints_root: Path) -> dict[str, dict[str, dict]]:
    histories: dict[str, dict[str, dict]] = {}
    for dataset, _ in DATASETS:
        histories[dataset] = {}
        for variant in VARIANTS:
            candidates = sorted(
                (checkpoints_root / dataset / variant).glob("trainer_state*.pkl")
            )
            if len(candidates) != 1:
                raise FileNotFoundError(
                    f"Expected one trainer state for {dataset}/{variant}, "
                    f"found {len(candidates)}"
                )
            with candidates[0].open("rb") as stream:
                state = pickle.load(stream)
            required = ("train_losses", "val_losses", "train_accs", "val_accs")
            missing = [key for key in required if not state.get(key)]
            if missing:
                raise ValueError(
                    f"Missing training histories for {dataset}/{variant}: {missing}"
                )
            histories[dataset][variant] = state
    return histories


def style_axis(axis: plt.Axes, metric: str, title: str | None = None) -> None:
    if title:
        axis.set_title(title, fontsize=17, fontweight="semibold", pad=8)
    axis.set_xlabel("Epoch", fontsize=16)
    axis.set_ylabel("Accuracy (%)" if metric == "accuracy" else "Loss", fontsize=16)
    axis.tick_params(axis="both", labelsize=14, width=1.1, length=4.5)
    axis.grid(alpha=0.28, linewidth=0.8)
    for spine in axis.spines.values():
        spine.set_linewidth(1.0)
    if metric == "accuracy":
        axis.set_ylim(0, 100)


def plot_metric(
    axis: plt.Axes,
    states: dict[str, dict],
    metric: str,
    title: str | None = None,
) -> None:
    value_scale = 100.0 if metric == "accuracy" else 1.0
    train_key = "train_accs" if metric == "accuracy" else "train_losses"
    val_key = "val_accs" if metric == "accuracy" else "val_losses"

    for variant in VARIANTS:
        state = states[variant]
        train_values = np.asarray(state[train_key], dtype=float) * value_scale
        val_values = np.asarray(state[val_key], dtype=float) * value_scale
        axis.plot(
            np.arange(1, val_values.size + 1),
            val_values,
            color=COLORS[variant],
            linestyle="-",
            linewidth=3.0,
            label=f"{DISPLAY_NAMES[variant]} validation",
        )
        axis.plot(
            np.arange(1, train_values.size + 1),
            train_values,
            color=COLORS[variant],
            linestyle="--",
            linewidth=2.6,
            label=f"{DISPLAY_NAMES[variant]} training",
        )

    style_axis(axis, metric, title)


def legend_handles() -> list[Line2D]:
    variant_handles = [
        Line2D(
            [0],
            [0],
            color=COLORS[variant],
            linestyle="-",
            linewidth=3.0,
            label=DISPLAY_NAMES[variant],
        )
        for variant in VARIANTS
    ]
    split_handles = [
        Line2D(
            [0],
            [0],
            color="#333333",
            linestyle="-",
            linewidth=3.0,
            label="Validation",
        ),
        Line2D(
            [0],
            [0],
            color="#333333",
            linestyle="--",
            linewidth=2.6,
            label="Training",
        ),
    ]
    return variant_handles + split_handles


def save_standalone_plots(
    histories: dict[str, dict[str, dict]], output_dir: Path
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for dataset, display_name in DATASETS:
        for metric in ("accuracy", "loss"):
            fig, axis = plt.subplots(figsize=(6.4, 4.0))
            plot_metric(axis, histories[dataset], metric, display_name)
            fig.tight_layout(pad=0.6)
            dataset_suffix = {
                "emoset_new": "Emoset",
                "emotion6": "Emotion6",
                "dvisa": "Dvisa",
            }[dataset]
            output_path = (
                output_dir
                / f"variants_{metric}_comparison{dataset_suffix}.png"
            )
            fig.savefig(output_path, dpi=300, bbox_inches="tight")
            plt.close(fig)


def save_composite(
    histories: dict[str, dict[str, dict]], output_path: Path
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 2, figsize=(10.2, 10.7))

    for row, (dataset, display_name) in enumerate(DATASETS):
        plot_metric(axes[row, 0], histories[dataset], "accuracy")
        plot_metric(axes[row, 1], histories[dataset], "loss")

    handles = legend_handles()
    fig.legend(
        handles=handles,
        labels=[handle.get_label() for handle in handles],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=5,
        fontsize=14,
        frameon=False,
        handlelength=2.2,
        handletextpad=0.45,
        columnspacing=0.85,
    )
    fig.subplots_adjust(
        left=0.09,
        right=0.985,
        bottom=0.09,
        top=0.91,
        hspace=0.50,
        wspace=0.29,
    )
    for row, (_, display_name) in enumerate(DATASETS):
        row_bottom = axes[row, 0].get_position().y0
        fig.text(
            0.5,
            row_bottom - 0.062,
            f"({chr(ord('a') + row)}) {display_name}",
            ha="center",
            va="center",
            fontsize=15,
        )
    fig.savefig(output_path, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints-root", type=Path, default=Path("checkpoints"))
    parser.add_argument("--standalone-dir", type=Path, required=True)
    parser.add_argument("--composite", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    histories = load_histories(args.checkpoints_root)
    save_standalone_plots(histories, args.standalone_dir)
    save_composite(histories, args.composite)


if __name__ == "__main__":
    main()
