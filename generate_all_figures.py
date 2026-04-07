#!/usr/bin/env python3
"""
Generate all dissertation figures from history.json files.

Usage:
    python generate_all_figures.py --data-dir experiments/results --output-dir images

The script expects the following history.json files in subdirectories
of --data-dir (edit the EXPERIMENTS dict below to match your folder names):

    experiments/results/<experiment_name>/history.json

It produces PDF figures in --output-dir, ready for \includegraphics in LaTeX.
"""

import json
import os
import sys
import argparse
from pathlib import Path
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl

EXPERIMENTS = {
    "classification":   "track_a_classification",
    "regression":       "track_a_regression",     
    "dual":             "track_a_dual",
    "sub_3x3":          "track_a_subitizing_3x3",
    "sub_4x4":          "track_a_subitizing_4x4",
    "sub_5x5":          "track_a_subitizing_5x5",  
    "sub_5x5_v2":       "track_a_subitizing_5x5_v2",
    "sub_6x6":          "track_a_subitizing_6x6",
    "sub_7x7":          "track_a_subitizing_7x7",
    "density_unet":     "track_a_density_unet",
    "resnet":           "track_b_resnet18",
    "perplexity":       "track_c_perplexity",
}

COLOURS = {
    "train":         "#2196F3",
    "interpolation": "#4CAF50",
    "extrapolation": "#F44336",
    "regression":    "#2196F3",
    "classification":"#F44336",
    "dual":          "#9C27B0",
    "resnet":        "#FF9800",
    "perplexity":    "#795548",
    "subitizing":    "#009688",
    "density_unet":  "#1B9E77",
    "sub_3x3":       "#66A61E",
    "sub_4x4":       "#009688",
    "sub_5x5":       "#E6AB02",
    "sub_6x6":       "#A6761D",
    "sub_7x7":       "#666666",
    "boundary":      "#9E9E9E",
    "fit":           "#757575",
}

mpl.rcParams.update({
    "figure.dpi":          150,
    "savefig.dpi":         300,
    "font.size":           10,
    "axes.titlesize":      11,
    "axes.labelsize":      10,
    "xtick.labelsize":     9,
    "ytick.labelsize":     9,
    "legend.fontsize":     9,
    "font.family":         "serif",
    "axes.spines.top":     False,
    "axes.spines.right":   False,
    "axes.grid":           True,
    "grid.alpha":          0.3,
    "grid.linestyle":      "--",
    "lines.linewidth":     1.8,
    "lines.markersize":    5,
    "savefig.bbox":        "tight",
    "savefig.pad_inches":  0.05,
})


def load_history(data_dir, experiment_key):
    """Load a history.json file for a given experiment."""
    folder = EXPERIMENTS[experiment_key]
    path = Path(data_dir) / folder / "history.json"
    if not path.exists():
        print(f"  WARNING: {path} not found, skipping {experiment_key}")
        return None
    with open(path) as f:
        return json.load(f)


def best_epoch(history, metric="interpolation"):
    """Find the epoch with the lowest interpolation MAE."""
    return min(history, key=lambda e: e.get(metric, {}).get("mae", float("inf")))


def get_per_count(epoch_data, split="extrapolation"):
    """Extract sorted (count, MAE) pairs from per-count data."""
    pc = epoch_data[split]["per_count"]
    counts = sorted(pc.keys(), key=lambda x: int(x))
    return [int(c) for c in counts], [pc[c]["mae"] for c in counts]


def save_fig(fig, output_dir, name):
    """Save as both PDF (for LaTeX) and PNG (for preview)."""
    fig.savefig(output_dir / f"{name}.pdf", format="pdf")
    fig.savefig(output_dir / f"{name}.png", dpi=150)
    plt.close(fig)
    print(f"  Saved: {name}.pdf + {name}.png")



# FIGURE 1: Dataset examples (requires dataset access)

def fig_dataset_examples(data_dir, output_dir):
    """
    This figure requires access to the actual dataset images.
    Run this separately if you have the dataset available:

        from dataset import CountingDataset
        ds = CountingDataset("data/dataset", split="train")
        # Pick images at counts 3, 8, 14, then from interpolation at 10,
        # then from extrapolation at 20, 30
        # Save a 2x3 grid of these images

    For now, this prints instructions.
    """
    print("\n=== Figure: dataset_examples ===")
    print("  This requires access to the dataset images.")
    print("  Instructions:")
    print("    1. Load the dataset: ds = CountingDataset('data/dataset', split='train')")
    print("    2. Find images at counts 3, 8, 14 (training)")
    print("    3. Load interpolation split, find count 10")
    print("    4. Load extrapolation split, find counts 20 and 30")
    print("    5. Arrange in a 2x3 grid with count labels below each image")
    print("    6. Save as images/dataset_examples.pdf")



# FIGURE 2: Split diagram

def fig_split_diagram(output_dir):
    """Number line diagram showing train/interp/extrap splits."""
    print("\n=== Figure: split_diagram ===")
    fig, ax = plt.subplots(figsize=(5.5, 1.8))

    # Draw bars for each split
    train_counts = list(range(1, 9)) + list(range(12, 15))
    interp_counts = list(range(9, 12))
    extrap_counts = list(range(15, 31))

    for c in train_counts:
        ax.barh(0, 0.8, left=c - 0.4, height=0.6, color=COLOURS["train"], alpha=0.7)
    for c in interp_counts:
        ax.barh(0, 0.8, left=c - 0.4, height=0.6, color=COLOURS["interpolation"], alpha=0.7)
    for c in extrap_counts:
        ax.barh(0, 0.8, left=c - 0.4, height=0.6, color=COLOURS["extrapolation"], alpha=0.7)

    ax.set_xlim(0.3, 31)
    ax.set_ylim(-0.8, 0.8)
    ax.set_xlabel("Count")
    ax.set_yticks([])
    ax.set_xticks([1, 5, 8, 9, 11, 12, 14, 15, 20, 25, 30])

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=COLOURS["train"], alpha=0.7, label="Training (1–8, 12–14)"),
        Patch(facecolor=COLOURS["interpolation"], alpha=0.7, label="Interpolation (9–11)"),
        Patch(facecolor=COLOURS["extrapolation"], alpha=0.7, label="Extrapolation (15–30)"),
    ]
    ax.legend(handles=legend_elements, loc="upper center", ncol=3, fontsize=8,
              bbox_to_anchor=(0.5, 1.35))

    # Ceiling marker
    ax.axvline(14.5, color=COLOURS["boundary"], linestyle="--", linewidth=1.0, alpha=0.7)
    ax.text(14.6, 0.55, "Ceiling", fontsize=8, color=COLOURS["boundary"])

    save_fig(fig, output_dir, "split_diagram")



# FIGURE 3: Loss function per-count MAE

def fig_loss_per_count(data_dir, output_dir):
    """Per-count MAE curves for the three loss conditions on BaselineCNN."""
    print("\n=== Figure: loss_per_count_mae ===")

    models = {
        "Huber regression": ("regression", COLOURS["regression"]),
        "Cross-entropy":    ("classification", COLOURS["classification"]),
        "Dual head":        ("dual", COLOURS["dual"]),
    }

    fig, ax = plt.subplots(figsize=(5.5, 3.5))

    for label, (key, colour) in models.items():
        hist = load_history(data_dir, key)
        if hist is None:
            continue
        best = best_epoch(hist)
        counts, maes = get_per_count(best, "extrapolation")
        ls = "--" if key == "classification" else "-"
        ax.plot(counts, maes, "o-", color=colour, label=label, linestyle=ls, markersize=4)

    ax.axvline(14.5, color=COLOURS["boundary"], linestyle="--", linewidth=1.0, alpha=0.5)
    ax.set_xlabel("Ground Truth Count")
    ax.set_ylabel("MAE")
    ax.set_title("Loss Function Comparison (BaselineCNN)")
    ax.legend(loc="upper left")
    ax.set_xlim(14.5, 30.5)

    save_fig(fig, output_dir, "loss_per_count_mae")



# FIGURE 4: Per-model per-count MAE (individual)

def fig_model_per_count(data_dir, output_dir, key, label, colour):
    """Per-count MAE for a single model across all three splits."""
    print(f"\n=== Figure: {key}_per_count ===")
    hist = load_history(data_dir, key)
    if hist is None:
        return

    best = best_epoch(hist)
    fig, ax = plt.subplots(figsize=(5.5, 3.5))

    for split, split_colour in [("train", COLOURS["train"]),
                                 ("interpolation", COLOURS["interpolation"]),
                                 ("extrapolation", COLOURS["extrapolation"])]:
        pc = best[split]["per_count"]
        counts = sorted(pc.keys(), key=lambda x: int(x))
        x = [int(c) for c in counts]
        y = [pc[c]["mae"] for c in counts]
        ax.plot(x, y, "o-", color=split_colour, label=split.capitalize(), markersize=4)

    ax.axvline(14.5, color=COLOURS["boundary"], linestyle="--", linewidth=1.0, alpha=0.5)
    ax.set_xlabel("Ground Truth Count")
    ax.set_ylabel("MAE")
    ax.set_title(f"Per-Count MAE: {label}")
    ax.legend(loc="upper left")

    # Add slope annotation for extrapolation
    counts, maes = get_per_count(best, "extrapolation")
    slope = np.polyfit(counts, maes, 1)[0]
    ax.text(0.95, 0.05, f"Extrap slope: +{slope:.3f}/count",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=9, color=COLOURS["fit"],
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

    save_fig(fig, output_dir, f"{key}_per_count")



# FIGURE 5: All models combined per-count MAE

def fig_all_models_per_count(data_dir, output_dir):
    """Combined per-count MAE for all regression models (extrapolation only)."""
    print("\n=== Figure: all_models_per_count ===")

    models = [
        ("DensityUNet",         "density_unet", COLOURS["density_unet"], 2.5),
        ("ResNet-18",           "resnet",        COLOURS["resnet"],       2.5),
        ("PerplexityCNN",       "perplexity",    COLOURS["perplexity"],   1.8),
        ("BaselineCNN (dual)",  "dual",          COLOURS["dual"],         1.8),
        ("Subitizing 4×4",      "sub_4x4",       COLOURS["sub_4x4"],     1.8),
        ("Subitizing 7×7",      "sub_7x7",       COLOURS["sub_7x7"],     1.2),
        ("Classification",      "classification", COLOURS["classification"], 2.0),
    ]

    fig, ax = plt.subplots(figsize=(5.5, 3.8))

    for label, key, colour, lw in models:
        hist = load_history(data_dir, key)
        if hist is None:
            continue
        best = best_epoch(hist)
        counts, maes = get_per_count(best, "extrapolation")
        ls = "--" if key == "classification" else "-"
        ax.plot(counts, maes, "o-", color=colour, label=label,
                linewidth=lw, linestyle=ls, markersize=3)

    ax.set_xlabel("Ground Truth Count")
    ax.set_ylabel("MAE")
    ax.set_title("Extrapolation MAE by Count (All Models)")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_xlim(14.5, 30.5)

    save_fig(fig, output_dir, "all_models_per_count")

    # Also make a zoomed version without classification
    fig2, ax2 = plt.subplots(figsize=(5.5, 3.5))
    for label, key, colour, lw in models:
        if key == "classification":
            continue
        hist = load_history(data_dir, key)
        if hist is None:
            continue
        best = best_epoch(hist)
        counts, maes = get_per_count(best, "extrapolation")
        ax2.plot(counts, maes, "o-", color=colour, label=label,
                 linewidth=lw, markersize=4)

    ax2.set_xlabel("Ground Truth Count")
    ax2.set_ylabel("MAE")
    ax2.set_title("Extrapolation MAE (Regression Models)")
    ax2.legend(loc="upper left", fontsize=8)
    ax2.set_xlim(14.5, 30.5)
    ax2.set_ylim(0, 1.6)

    save_fig(fig2, output_dir, "all_models_per_count_zoomed")



# FIGURE 6: Training curves

def fig_training_curves(data_dir, output_dir):
    """Interpolation and extrapolation MAE over epochs for key models."""
    print("\n=== Figure: training_curves ===")

    models = [
        ("DensityUNet",    "density_unet", COLOURS["density_unet"]),
        ("ResNet-18",      "resnet",        COLOURS["resnet"]),
        ("PerplexityCNN",  "perplexity",    COLOURS["perplexity"]),
        ("Subitizing 4×4", "sub_4x4",       COLOURS["sub_4x4"]),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(5.5, 3.0))

    for label, key, colour in models:
        hist = load_history(data_dir, key)
        if hist is None:
            continue
        epochs = [e["epoch"] for e in hist]
        interp_mae = [e["interpolation"]["mae"] for e in hist]
        extrap_mae = [e["extrapolation"]["mae"] for e in hist]

        axes[0].plot(epochs, interp_mae, color=colour, label=label, linewidth=1.5)
        axes[1].plot(epochs, extrap_mae, color=colour, label=label, linewidth=1.5)

    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MAE")
    axes[0].set_title("Interpolation MAE")
    axes[0].legend(fontsize=7)

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MAE")
    axes[1].set_title("Extrapolation MAE")
    axes[1].legend(fontsize=7)

    fig.tight_layout()
    save_fig(fig, output_dir, "training_curves")



# FIGURE 7: Grid size ablation bar chart

def fig_grid_ablation(data_dir, output_dir):
    """Bar chart of grid size vs extrapolation MAE."""
    print("\n=== Figure: grid_ablation ===")

    grids = [
        ("3×3", "sub_3x3"),
        ("4×4", "sub_4x4"),
        ("5×5", "sub_5x5"),
        ("6×6", "sub_6x6"),
        ("7×7", "sub_7x7"),
    ]

    labels = []
    maes = []
    for label, key in grids:
        hist = load_history(data_dir, key)
        if hist is None:
            maes.append(0)
        else:
            best = best_epoch(hist)
            maes.append(best["extrapolation"]["mae"])
        labels.append(label)

    fig, ax = plt.subplots(figsize=(5.5, 3.5))

    bar_colours = []
    for i, m in enumerate(maes):
        if m == min(m2 for m2 in maes if m2 > 0):
            bar_colours.append(COLOURS["sub_4x4"])  # best = teal
        elif labels[i] == "5×5":
            bar_colours.append(COLOURS["sub_5x5"])  # worst = amber
        else:
            bar_colours.append(COLOURS["sub_3x3"])  # others = green

    bars = ax.bar(labels, maes, color=bar_colours, edgecolor="white", linewidth=1.5, width=0.6)
    for bar, val in zip(bars, maes):
        if val > 0:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_ylabel("Extrapolation MAE")
    ax.set_xlabel("Grid Size")
    ax.set_title("Grid Size Ablation")
    ax.set_ylim(0, 1.3)

    save_fig(fig, output_dir, "grid_ablation")



# FIGURE 8: Hypothetical MAE pattern (for Design chapter)

def fig_mae_curve_example(output_dir):
    """Hypothetical per-count MAE showing three patterns."""
    print("\n=== Figure: mae_curve_example ===")

    fig, ax = plt.subplots(figsize=(5.5, 3.0))
    counts = np.arange(1, 31)
    ceiling = 14

    # Ideal (flat)
    ideal = np.where(counts <= ceiling, 0.2, 0.3)
    ax.plot(counts, ideal, "o-", color=COLOURS["density_unet"], label="Ideal (flat)",
            markersize=3, linewidth=1.5)

    # Graceful degradation
    graceful = np.where(counts <= ceiling, 0.2, 0.2 + (counts - ceiling) * 0.05)
    graceful = np.where(counts <= ceiling, 0.3, graceful)
    ax.plot(counts, graceful, "s-", color=COLOURS["regression"], label="Graceful degradation",
            markersize=3, linewidth=1.5)

    # Saturation (classification)
    saturate = np.where(counts <= ceiling, 0.2, counts - ceiling)
    ax.plot(counts, saturate, "^--", color=COLOURS["classification"], label="Saturation (ceiling)",
            markersize=3, linewidth=1.5)

    ax.axvline(ceiling + 0.5, color=COLOURS["boundary"], linestyle="--", linewidth=1.0, alpha=0.5)
    ax.text(ceiling + 0.7, ax.get_ylim()[1] * 0.5, "Training\nceiling",
            fontsize=8, color=COLOURS["boundary"])
    ax.set_xlabel("Ground Truth Count")
    ax.set_ylabel("MAE")
    ax.set_title("Three Hypothetical Extrapolation Patterns")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_xlim(0.5, 30.5)
    ax.set_ylim(0, 8)

    save_fig(fig, output_dir, "mae_curve_example")



# MAIN

def main():
    parser = argparse.ArgumentParser(description="Generate all dissertation figures")
    parser.add_argument("--data-dir", default="experiments/results",
                        help="Directory containing experiment result folders")
    parser.add_argument("--output-dir", default="images",
                        help="Output directory for figures")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Data directory: {args.data_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Generating figures...\n")

    # Figures that don't need data
    fig_split_diagram(output_dir)
    fig_mae_curve_example(output_dir)

    # Figures that need history.json files
    fig_loss_per_count(args.data_dir, output_dir)
    fig_all_models_per_count(args.data_dir, output_dir)
    fig_training_curves(args.data_dir, output_dir)
    fig_grid_ablation(args.data_dir, output_dir)

    # Per-model individual figures
    individual_models = [
        ("sub_4x4",    "SubitizingCNN 4×4",  COLOURS["sub_4x4"]),
        ("resnet",     "ResNet-18",           COLOURS["resnet"]),
        ("perplexity", "PerplexityCNN",       COLOURS["perplexity"]),
        ("density_unet", "DensityUNet",       COLOURS["density_unet"]),
    ]
    for key, label, colour in individual_models:
        fig_model_per_count(args.data_dir, output_dir, key, label, colour)

    # Dataset examples (instructions only)
    fig_dataset_examples(args.data_dir, output_dir)

    print("\n" + "=" * 60)
    print("FIGURES NOT GENERATED (require manual creation):")
    print("=" * 60)
    print("""
1. dataset_examples.pdf
   - 2x3 grid of example images from the dataset
   - Show counts 3, 8, 14 (training), 10 (interpolation), 20, 30 (extrapolation)
   - Use: load images from data/dataset/ and arrange with matplotlib

2. subitizing_architecture.pdf
   - Architecture block diagram of SubitizingCNN
   - Draw manually in draw.io, Figma, or PowerPoint and export as PDF
   - Show: input -> conv blocks -> adaptive pool -> grid -> cell heads -> sum

3. resnet18_architecture.pdf
   - Architecture block diagram of ResNet-18 counting model
   - Show: input -> ResNet backbone -> GAP -> FC head -> count

4. perplexity_architecture.pdf
   - Architecture block diagram of PerplexityCNN
   - Show: input -> strided conv blocks -> GAP -> FC head -> count

5. rejection_sampling.pdf
   - Two-panel figure: successful placement vs rejected (IoU > 0.20)
   - Draw with matplotlib using rectangles/circles

6. dead_relu.pdf
   - Two-panel: per-cell predictions before/after ELU fix
   - Requires running the model and extracting cell predictions
   - Use model.get_cell_predictions(x) on a sample image
""")


if __name__ == "__main__":
    main()