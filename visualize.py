from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


CONTROLLERS = ("cpg-rbfn", "ctrnn-cpg", "ctrnn")
MORPHOLOGIES = ("hexapod", "quadruped", "biped")
COLORS = {
    "cpg-rbfn": "#2673b8",
    "ctrnn-cpg": "#ed9b27",
    "ctrnn": "#4b9b68",
}


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def _training_checkpoint(
    training_dirs: list[Path], morphology: str, controller: str
) -> Path:
    matches = [
        directory / morphology / f"{controller}.json"
        for directory in training_dirs
        if (directory / morphology / f"{controller}.json").is_file()
    ]
    if not matches:
        raise FileNotFoundError(
            f"no checkpoint found for {morphology}/{controller} in "
            + ", ".join(str(directory) for directory in training_dirs)
        )
    if len(matches) > 1:
        raise ValueError(
            f"multiple checkpoints found for {morphology}/{controller}: {matches}"
        )
    return matches[0]


def _plot_training(ax: Any, training_dirs: list[Path], morphology: str) -> None:
    for controller in CONTROLLERS:
        checkpoint = _read_json(
            _training_checkpoint(training_dirs, morphology, controller)
        )
        history = checkpoint.get("training", {}).get("history", [])
        if not history:
            raise ValueError(f"{checkpoint} has no training history")
        ax.plot(
            [entry["iteration"] for entry in history],
            [entry["best_score"] for entry in history],
            marker="o",
            markersize=3,
            linewidth=1.8,
            color=COLORS[controller],
            label=controller,
        )
    ax.set_title(morphology.replace("_", " ").title())
    ax.set_xlabel("ES iteration")
    ax.set_ylabel("Best objective so far")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, fontsize=8)


def _plot_evaluation(ax: Any, evaluation: dict[str, Any]) -> None:
    rows = {
        (row["morphology"], row["controller"]): row
        for row in evaluation["results"]
    }
    expected = {
        (morphology, controller)
        for morphology in MORPHOLOGIES
        for controller in CONTROLLERS
    }
    missing = expected - rows.keys()
    if missing:
        raise ValueError(f"evaluation is missing controller/morphology pairs: {missing}")

    positions = np.arange(len(expected), dtype=float)
    labels: list[str] = []
    base_values: list[float] = []
    trained_values: list[float] = []
    base_fell: list[bool] = []
    fell: list[bool] = []
    colors: list[str] = []
    ordered_pairs = [
        (morphology, controller)
        for morphology in MORPHOLOGIES
        for controller in CONTROLLERS
    ]
    for morphology, controller in ordered_pairs:
        row = rows[(morphology, controller)]
        labels.append(f"{morphology.replace('_', ' ').title()}\n{controller}")
        base_values.append(float(row["baseline"]["distance_x_m"]))
        trained_values.append(float(row["trained"]["distance_x_m"]))
        base_fell.append(bool(row["baseline"]["fell"]))
        fell.append(bool(row["trained"]["fell"]))
        colors.append(COLORS[controller])

    width = 0.38
    base_bars = ax.bar(
        positions - width / 2,
        base_values,
        width,
        label="Base",
        color="#c6cbd1",
        edgecolor="#777e86",
        linewidth=0.6,
    )
    for bar, did_fall in zip(base_bars, base_fell):
        if did_fall:
            bar.set_edgecolor("#c62828")
            bar.set_linewidth(2.2)
            ax.annotate(
                "base fell",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                color="#b71c1c",
                fontsize=8,
                fontweight="bold",
            )
    trained_bars = ax.bar(
        positions + width / 2,
        trained_values,
        width,
        label="Trained",
        color=colors,
        edgecolor="#40464d",
        linewidth=0.6,
    )
    for bar, did_fall in zip(trained_bars, fell):
        if did_fall:
            bar.set_edgecolor("#c62828")
            bar.set_linewidth(2.2)
            ax.annotate(
                "fell",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                color="#b71c1c",
                fontsize=8,
                fontweight="bold",
            )
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_xticks(positions, labels, rotation=0, fontsize=8)
    ax.set_ylabel("6-second forward displacement (m)")
    ax.set_title("Paired baseline and trained evaluation")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot evolution-strategy training and paired locomotion evaluations."
    )
    parser.add_argument(
        "--training-dir",
        type=Path,
        action="append",
        required=True,
        help="Directory containing morphology/controller checkpoint JSONs; repeat as needed.",
    )
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("neuromechanics/results/training_visualization.png"),
    )
    args = parser.parse_args()

    evaluation = _read_json(args.evaluation)
    figure = plt.figure(figsize=(16, 10))
    grid = figure.add_gridspec(2, 3, height_ratios=(1.0, 1.25))
    for index, morphology in enumerate(MORPHOLOGIES):
        _plot_training(figure.add_subplot(grid[0, index]), args.training_dir, morphology)
    evaluation_axis = figure.add_subplot(grid[1, :])
    _plot_evaluation(evaluation_axis, evaluation)
    figure.suptitle(
        "Training search and held-in evaluation (single seed)",
        fontsize=15,
        fontweight="bold",
    )
    figure.subplots_adjust(
        left=0.055,
        right=0.99,
        top=0.91,
        bottom=0.19,
        hspace=0.42,
        wspace=0.28,
    )
    figure.text(
        0.5,
        0.035,
        "Training curves show best objective over 2 s search rollouts; "
        "bars show 6 s flat-ground displacement. Red outline/label = that run fell. "
        "Not accuracy or cross-morphology generalization.",
        ha="center",
        fontsize=9,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=180, bbox_inches="tight")
    plt.close(figure)
    print(f"Visualization saved: {args.output}")


if __name__ == "__main__":
    main()