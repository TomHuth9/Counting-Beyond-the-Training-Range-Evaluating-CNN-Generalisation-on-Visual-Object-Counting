#!/usr/bin/env python3
"""
Generate distributional analysis figures for the dissertation.

Usage:
    python generate_distributional_figures.py --data-dir experiments/results --output-dir images

Produces:
    1. Per-model 4-panel distributional analysis (one per model)
    2. Cross-model std comparison
    3. Cross-model bias comparison
    4. Cross-model accuracy comparison
    5. Cross-model outlier rate comparison
    6. Percentile fan chart (all models)
"""

import json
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
    "sub_6x6":          "track_a_subitizing_6x6",
    "sub_7x7":          "track_a_subitizing_7x7",
    "resnet":           "track_b_resnet18",
    "perplexity":       "track_c_perplexity",
    "density_unet":     "track_a_density_unet",
}

COLOURS = {
    "regression":    "#2196F3",
    "classification":"#F44336",
    "dual":          "#9C27B0",
    "resnet":        "#FF9800",
    "perplexity":    "#795548",
    "density_unet":  "#1B9E77",
    "sub_3x3":       "#66A61E",
    "sub_4x4":       "#009688",
    "sub_5x5":       "#E6AB02",
    "sub_6x6":       "#A6761D",
    "sub_7x7":       "#666666",
}

DISPLAY_NAMES = {
    "density_unet":  "DensityUNet",
    "resnet":        "ResNet-18",
    "perplexity":    "PerplexityCNN",
    "dual":          "BaselineCNN (dual)",
    "regression":    "BaselineCNN (reg)",
    "sub_4x4":       "Subitizing 4×4",
    "sub_7x7":       "Subitizing 7×7",
    "classification":"Classification",
}

# Key models for cross-model comparison (skip minor subitizing variants)
KEY_MODELS = ["density_unet", "resnet", "perplexity", "dual", "sub_4x4", "regression"]

mpl.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "font.size": 10,
    "axes.titlesize": 11, "axes.labelsize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8,
    "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.3, "grid.linestyle": "--",
    "lines.linewidth": 1.8, "lines.markersize": 4,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
})


def load_history(data_dir, key):
    folder = EXPERIMENTS[key]
    path = Path(data_dir) / folder / "history.json"
    if not path.exists():
        print(f"  WARNING: {path} not found, skipping {key}")
        return None
    with open(path) as f:
        return json.load(f)


def best_epoch(history):
    return min(history, key=lambda e: e.get("interpolation", {}).get("mae", float("inf")))


def get_per_count_stat(epoch_data, split, stat_key):
    # Extract a per-count statistic as (counts, values) arrays.
    pc = epoch_data[split]["per_count"]
    counts_sorted = sorted(pc.keys(), key=lambda x: int(x))
    counts = [int(c) for c in counts_sorted]
    vals = [pc[c][stat_key] for c in counts_sorted]
    return np.array(counts), np.array(vals)


def save_fig(fig, output_dir, name):
    fig.savefig(output_dir / f"{name}.pdf", format="pdf")
    fig.savefig(output_dir / f"{name}.png", dpi=150)
    plt.close(fig)
    print(f"  Saved: {name}.pdf + {name}.png")



# FIGURE: Per-model 4-panel distributional analysis

def fig_model_distributional(data_dir, output_dir, key):
    # 4-panel figure: MAE±std, percentile fan, signed bias, accuracy+outlier.
    hist = load_history(data_dir, key)
    if hist is None:
        return
    best = best_epoch(hist)
    name = DISPLAY_NAMES.get(key, key)
    colour = COLOURS.get(key, "#333333")
    print(f"\n=== Figure: {key}_distributional ===")

    fig, axes = plt.subplots(2, 2, figsize=(5.5, 5.0))

    # Panel A: MAE ± 1 std band (all three splits)
    ax = axes[0, 0]
    for split, scol in [("train", "#2196F3"), ("interpolation", "#4CAF50"), ("extrapolation", "#F44336")]:
        counts, maes = get_per_count_stat(best, split, "mae")
        _, stds = get_per_count_stat(best, split, "std")
        ax.plot(counts, maes, "o-", color=scol, label=split.capitalize(), markersize=3)
        ax.fill_between(counts, maes - stds, maes + stds, alpha=0.15, color=scol)
    ax.axvline(14.5, color="#9E9E9E", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_xlabel("Count")
    ax.set_ylabel("MAE")
    ax.set_title("A) MAE ± 1 Std Dev")
    ax.legend(fontsize=7)

    # Panel B: Percentile fan (extrapolation only)
    ax = axes[0, 1]
    counts, p25 = get_per_count_stat(best, "extrapolation", "p25")
    _, p50 = get_per_count_stat(best, "extrapolation", "p50")
    _, p75 = get_per_count_stat(best, "extrapolation", "p75")
    _, p95 = get_per_count_stat(best, "extrapolation", "p95")
    ax.fill_between(counts, 0, p95, alpha=0.1, color=colour, label="0–95th")
    ax.fill_between(counts, p25, p75, alpha=0.3, color=colour, label="25–75th")
    ax.plot(counts, p50, "-", color=colour, linewidth=2, label="Median")
    ax.set_xlabel("Count")
    ax.set_ylabel("Absolute Error")
    ax.set_title("B) Percentile Fan (Extrap)")
    ax.legend(fontsize=7)

    # Panel C: Signed bias per count (all splits)
    ax = axes[1, 0]
    for split, scol in [("train", "#2196F3"), ("interpolation", "#4CAF50"), ("extrapolation", "#F44336")]:
        counts, bias = get_per_count_stat(best, split, "bias")
        ax.plot(counts, bias, "o-", color=scol, label=split.capitalize(), markersize=3)
    ax.axhline(0, color="black", linewidth=0.5, linestyle="-")
    ax.axvline(14.5, color="#9E9E9E", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_xlabel("Count")
    ax.set_ylabel("Signed Bias (pred − truth)")
    ax.set_title("C) Signed Bias")
    ax.legend(fontsize=7)

    # Panel D: Accuracy % and outlier rate % (extrapolation)
    ax = axes[1, 1]
    counts, acc = get_per_count_stat(best, "extrapolation", "accuracy_pct")
    _, outlier = get_per_count_stat(best, "extrapolation", "outlier_rate_pct")
    ax.plot(counts, acc, "o-", color=colour, label="Exact Accuracy %", markersize=3)
    ax2 = ax.twinx()
    ax2.plot(counts, outlier, "s--", color="#F44336", label="Outlier Rate %", markersize=3, linewidth=1.2)
    ax.set_xlabel("Count")
    ax.set_ylabel("Accuracy %")
    ax2.set_ylabel("Outlier Rate %", color="#F44336")
    ax2.tick_params(axis="y", labelcolor="#F44336")
    ax.set_title("D) Accuracy & Outliers (Extrap)")
    # Combined legend
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7, loc="center right")

    fig.suptitle(f"Distributional Analysis: {name}", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, output_dir, f"{key}_distributional")



# FIGURE: Cross-model standard deviation comparison

def fig_cross_model_std(data_dir, output_dir):
    #Per-count std for all key models on extrapolation.
    print("\n=== Figure: cross_model_std ===")
    fig, ax = plt.subplots(figsize=(5.5, 3.5))

    for key in KEY_MODELS:
        hist = load_history(data_dir, key)
        if hist is None:
            continue
        best = best_epoch(hist)
        counts, stds = get_per_count_stat(best, "extrapolation", "std")
        ax.plot(counts, stds, "o-", color=COLOURS[key],
                label=DISPLAY_NAMES.get(key, key), markersize=3)

    ax.set_xlabel("Ground Truth Count")
    ax.set_ylabel("Prediction Std Dev")
    ax.set_title("Error Standard Deviation by Count (Extrapolation)")
    ax.legend(fontsize=7)
    ax.set_xlim(14.5, 30.5)
    save_fig(fig, output_dir, "cross_model_std")



# FIGURE: Cross-model signed bias comparison

def fig_cross_model_bias(data_dir, output_dir):
    # Per-count signed bias for all key models on extrapolation.
    print("\n=== Figure: cross_model_bias ===")
    fig, ax = plt.subplots(figsize=(5.5, 3.5))

    for key in KEY_MODELS:
        hist = load_history(data_dir, key)
        if hist is None:
            continue
        best = best_epoch(hist)
        counts, bias = get_per_count_stat(best, "extrapolation", "bias")
        ax.plot(counts, bias, "o-", color=COLOURS[key],
                label=DISPLAY_NAMES.get(key, key), markersize=3)

    ax.axhline(0, color="black", linewidth=0.5, linestyle="-")
    ax.set_xlabel("Ground Truth Count")
    ax.set_ylabel("Signed Bias (pred − truth)")
    ax.set_title("Systematic Bias by Count (Extrapolation)")
    ax.legend(fontsize=7)
    ax.set_xlim(14.5, 30.5)
    save_fig(fig, output_dir, "cross_model_bias")



# FIGURE: Cross-model accuracy comparison

def fig_cross_model_accuracy(data_dir, output_dir):
    # Per-count exact accuracy for all key models on extrapolation.
    print("\n=== Figure: cross_model_accuracy ===")
    fig, ax = plt.subplots(figsize=(5.5, 3.5))

    for key in KEY_MODELS:
        hist = load_history(data_dir, key)
        if hist is None:
            continue
        best = best_epoch(hist)
        counts, acc = get_per_count_stat(best, "extrapolation", "accuracy_pct")
        ax.plot(counts, acc, "o-", color=COLOURS[key],
                label=DISPLAY_NAMES.get(key, key), markersize=3)

    ax.set_xlabel("Ground Truth Count")
    ax.set_ylabel("Exact Accuracy (%)")
    ax.set_title("Exact Accuracy by Count (Extrapolation)")
    ax.legend(fontsize=7)
    ax.set_xlim(14.5, 30.5)
    ax.set_ylim(0, 100)
    save_fig(fig, output_dir, "cross_model_accuracy")



# FIGURE: Cross-model outlier rate comparison

def fig_cross_model_outlier(data_dir, output_dir):
    # Per-count outlier rate (|error| > 3) for all key models.
    print("\n=== Figure: cross_model_outlier ===")
    fig, ax = plt.subplots(figsize=(5.5, 3.5))

    for key in KEY_MODELS:
        hist = load_history(data_dir, key)
        if hist is None:
            continue
        best = best_epoch(hist)
        counts, outlier = get_per_count_stat(best, "extrapolation", "outlier_rate_pct")
        ax.plot(counts, outlier, "o-", color=COLOURS[key],
                label=DISPLAY_NAMES.get(key, key), markersize=3)

    ax.set_xlabel("Ground Truth Count")
    ax.set_ylabel("Outlier Rate (|error| > 3 counts) %")
    ax.set_title("Outlier Rate by Count (Extrapolation)")
    ax.legend(fontsize=7)
    ax.set_xlim(14.5, 30.5)
    save_fig(fig, output_dir, "cross_model_outlier")



# FIGURE: Percentile fan comparison (top 3 models)

def fig_percentile_fan_comparison(data_dir, output_dir):
    # Side-by-side percentile fans for top 3 models.
    print("\n=== Figure: percentile_fan_comparison ===")

    top3 = ["density_unet", "resnet", "perplexity"]
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.8))

    for i, key in enumerate(top3):
        ax = axes[i]
        hist = load_history(data_dir, key)
        if hist is None:
            continue
        best = best_epoch(hist)
        colour = COLOURS[key]

        counts, p25 = get_per_count_stat(best, "extrapolation", "p25")
        _, p50 = get_per_count_stat(best, "extrapolation", "p50")
        _, p75 = get_per_count_stat(best, "extrapolation", "p75")
        _, p95 = get_per_count_stat(best, "extrapolation", "p95")
        _, p99 = get_per_count_stat(best, "extrapolation", "p99")

        ax.fill_between(counts, 0, p99, alpha=0.08, color=colour)
        ax.fill_between(counts, 0, p95, alpha=0.12, color=colour)
        ax.fill_between(counts, p25, p75, alpha=0.3, color=colour)
        ax.plot(counts, p50, "-", color=colour, linewidth=1.5)

        ax.set_xlabel("Count")
        if i == 0:
            ax.set_ylabel("Absolute Error")
        ax.set_title(DISPLAY_NAMES.get(key, key), fontsize=10)
        ax.set_xlim(14.5, 30.5)
        # Shared y-axis scale
        ax.set_ylim(0, 2.5)

    fig.suptitle("Percentile Fans: Error Distribution by Count", fontsize=11, y=1.04)
    fig.tight_layout()
    save_fig(fig, output_dir, "percentile_fan_comparison")



# FIGURE: Variance growth comparison

def fig_cross_model_variance(data_dir, output_dir):
    # Per-count variance for all key models on extrapolation.
    print("\n=== Figure: cross_model_variance ===")
    fig, ax = plt.subplots(figsize=(5.5, 3.5))

    for key in KEY_MODELS:
        hist = load_history(data_dir, key)
        if hist is None:
            continue
        best = best_epoch(hist)
        counts, var = get_per_count_stat(best, "extrapolation", "variance")
        ax.plot(counts, var, "o-", color=COLOURS[key],
                label=DISPLAY_NAMES.get(key, key), markersize=3)

    ax.set_xlabel("Ground Truth Count")
    ax.set_ylabel("Prediction Error Variance")
    ax.set_title("Error Variance by Count (Extrapolation)")
    ax.legend(fontsize=7)
    ax.set_xlim(14.5, 30.5)
    save_fig(fig, output_dir, "cross_model_variance")



# MAIN

def main():
    parser = argparse.ArgumentParser(description="Generate distributional figures")
    parser.add_argument("--data-dir", default="experiments/results")
    parser.add_argument("--output-dir", default="images")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Generating distributional figures...\n")

    # Per-model 4-panel analysis (for key models)
    for key in ["density_unet", "resnet", "perplexity", "sub_4x4", "dual", "regression"]:
        fig_model_distributional(args.data_dir, output_dir, key)

    # Cross-model comparisons
    fig_cross_model_std(args.data_dir, output_dir)
    fig_cross_model_bias(args.data_dir, output_dir)
    fig_cross_model_accuracy(args.data_dir, output_dir)
    fig_cross_model_outlier(args.data_dir, output_dir)
    fig_cross_model_variance(args.data_dir, output_dir)
    fig_percentile_fan_comparison(args.data_dir, output_dir)

    print("\n" + "=" * 60)
    print("DISTRIBUTIONAL FIGURES COMPLETE")
    print("=" * 60)
    print(f"""
Figures generated in {output_dir}/:

PER-MODEL (4-panel each):
  density_unet_distributional.pdf  - MAE±std, percentile fan, bias, accuracy/outlier
  resnet_distributional.pdf
  perplexity_distributional.pdf
  sub_4x4_distributional.pdf
  dual_distributional.pdf
  regression_distributional.pdf

CROSS-MODEL COMPARISONS:
  cross_model_std.pdf       - Error std dev across counts (all models)
  cross_model_bias.pdf      - Signed bias across counts (all models)
  cross_model_accuracy.pdf  - Exact accuracy across counts (all models)
  cross_model_outlier.pdf   - Outlier rate across counts (all models)
  cross_model_variance.pdf  - Error variance across counts (all models)
  percentile_fan_comparison.pdf - Side-by-side percentile fans (top 3 models)
""")


if __name__ == "__main__":
    main()