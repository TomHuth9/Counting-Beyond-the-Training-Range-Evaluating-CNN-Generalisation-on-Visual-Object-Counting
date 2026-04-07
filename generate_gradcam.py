#!/usr/bin/env python3
"""
Generate Grad-CAM / attention visualisations for all 4 models.

For each input image, produces a side-by-side comparison showing what
each model "sees" when making its count prediction:
  - DensityUNet:    predicted density map overlaid as heatmap
  - ResNet-18:      Grad-CAM from last conv layer (backbone.7)
  - PerplexityCNN:  Grad-CAM from block4
  - SubitizingCNN:  per-cell count grid + attention weights overlaid

Usage:
    python generate_gradcam.py \
        --dataset-root data/dataset \
        --output-dir images/gradcam \
        --counts 5 14 20 30

Produces one multi-panel figure per count showing all 4 models' views.
"""

import os
import sys
import argparse
from pathlib import Path
import importlib

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm


MODELS = {
    "DensityUNet": {
        "module": "models.density_unet",
        "class": "DensityUNet",
        "checkpoint": "experiments/results/track_a_density_unet/best_model.pt",
        "kwargs": {},
    },
    "ResNet-18": {
        "module": "models.baseline_cnn",
        "class": "ResNetCounter",
        "checkpoint": "experiments/results/track_b_resnet18/best_model.pt",
        "kwargs": {},
    },
    "PerplexityCNN": {
        "module": "models.perplexity_cnn",
        "class": "ObjectCounterCNN",
        "checkpoint": "experiments/results/track_c_perplexity/best_model.pt",
        "kwargs": {},
    },
    "Subitizing 4x4": {
        "module": "models.subitizing_cnn",
        "class": "SubitizingCNN",
        "checkpoint": "experiments/results/track_a_subitizing_4x4/best_model.pt",
        "kwargs": {"grid_size": 4},
    },
}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])


def load_model(info, device):
    mod = importlib.import_module(info["module"])
    cls = getattr(mod, info["class"])
    model = cls(**info["kwargs"])
    ckpt = torch.load(info["checkpoint"], map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    model.to(device)
    return model


def load_image(path, size=512):
    # Return (tensor [1,3,H,W], raw_rgb [H,W,3] in 0-1).
    img = Image.open(path).convert("RGB").resize((size, size))
    raw = np.array(img) / 255.0
    normed = (raw - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.FloatTensor(normed.transpose(2, 0, 1)).unsqueeze(0)
    return tensor, raw


def overlay_heatmap(image_rgb, heatmap, alpha=0.5, cmap="jet"):
    """
    Overlay a 2D heatmap on an RGB image.
    image_rgb: [H, W, 3] in 0-1
    heatmap:   [H, W] in 0-1 (normalised)
    Returns:   [H, W, 3] in 0-1
    """
    colormap = cm.get_cmap(cmap)
    heatmap_rgb = colormap(heatmap)[:, :, :3]  # drop alpha channel
    blended = (1 - alpha) * image_rgb + alpha * heatmap_rgb
    return np.clip(blended, 0, 1)



# Grad-CAM implementation

class GradCAM:
    # Simple Grad-CAM: hooks the target layer, runs forward + backward, then computes weighted activation map.
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None

        # Register hooks
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor):
        # Returns (heatmap [H, W] in 0-1, predicted_count float).
        self.model.zero_grad()
        output = self.model(input_tensor)

        # For regression: output is [B, 1], backprop from the count
        if output.dim() == 2 and output.shape[1] == 1:
            score = output[0, 0]
        else:
            score = output[0]  # scalar
        score.backward()

        # Weights: global average pool the gradients
        weights = self.gradients.mean(dim=[2, 3], keepdim=True)  # [1, C, 1, 1]
        # Weighted combination of activation maps
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # [1, 1, H, W]
        cam = F.relu(cam)  # only positive contributions
        cam = cam.squeeze().cpu().numpy()

        # Normalise to 0-1
        if cam.max() > 0:
            cam = cam / cam.max()

        # Resize to input size
        cam_resized = np.array(
            Image.fromarray((cam * 255).astype(np.uint8)).resize(
                (input_tensor.shape[3], input_tensor.shape[2]),
                Image.BILINEAR
            )
        ) / 255.0

        return cam_resized, output.item()



# Model-specific visualisation functions


def vis_density_unet(model, tensor, raw_img, device):
    # DensityUNet: overlay predicted density map.
    with torch.no_grad():
        density = model(tensor.to(device))  # [1, 1, 512, 512]
    dmap = density[0, 0].cpu().numpy()
    dmap = np.clip(dmap, 0, None)
    count = dmap.sum()

    # Normalise for display
    if dmap.max() > 0:
        dmap_norm = dmap / dmap.max()
    else:
        dmap_norm = dmap

    blended = overlay_heatmap(raw_img, dmap_norm, alpha=0.6)
    return blended, count, "Density Map"


def vis_resnet(model, tensor, raw_img, device):
    # ResNet-18: Grad-CAM on the last residual block.
    # backbone is nn.Sequential(*list(resnet.children())[:-1])
    # Layer 7 is the last residual block (layer4)
    target = model.backbone[7]
    gcam = GradCAM(model, target)
    tensor_grad = tensor.to(device).requires_grad_(True)
    cam, count = gcam.generate(tensor_grad)
    blended = overlay_heatmap(raw_img, cam, alpha=0.5)
    return blended, count, "Grad-CAM (layer4)"


def vis_perplexity(model, tensor, raw_img, device):
    # PerplexityCNN: Grad-CAM on block4 (last conv block).  
    target = model.block4
    gcam = GradCAM(model, target)
    tensor_grad = tensor.to(device).requires_grad_(True)
    cam, count = gcam.generate(tensor_grad)
    blended = overlay_heatmap(raw_img, cam, alpha=0.5)
    return blended, count, "Grad-CAM (block4)"


def vis_subitizing(model, tensor, raw_img, device):
    # SubitizingCNN: show per-cell count grid overlaid on image.
    with torch.no_grad():
        counts, weights = model.get_cell_predictions(tensor.to(device))
    # counts: [1, 1, G, G], weights: [1, 1, G, G]
    cell_counts = counts[0, 0].cpu().numpy()
    cell_weights = weights[0, 0].cpu().numpy()
    total = (counts * weights).sum().item()

    G = cell_counts.shape[0]
    H, W = raw_img.shape[:2]
    cell_h, cell_w = H // G, W // G

    # Create overlay showing cell counts as numbers on the image
    fig_temp, ax_temp = plt.subplots(figsize=(5, 5))
    ax_temp.imshow(raw_img)

    for i in range(G):
        for j in range(G):
            cx = j * cell_w + cell_w // 2
            cy = i * cell_h + cell_h // 2
            c_val = cell_counts[i, j]
            w_val = cell_weights[i, j]
            # Colour by count value
            colour = "white" if c_val < 1 else "#00ff88" if c_val < 2 else "#ffcc00"
            ax_temp.text(cx, cy, f"{c_val:.1f}", ha="center", va="center",
                        fontsize=8, fontweight="bold", color=colour,
                        bbox=dict(boxstyle="round,pad=0.15",
                                  facecolor="black", alpha=0.6 * w_val))

    # Draw grid lines
    for i in range(1, G):
        ax_temp.axhline(i * cell_h, color="white", linewidth=0.5, alpha=0.4)
        ax_temp.axvline(i * cell_w, color="white", linewidth=0.5, alpha=0.4)

    ax_temp.axis("off")
    fig_temp.tight_layout(pad=0)

    # Render to numpy array
    fig_temp.canvas.draw()
    buf = np.frombuffer(fig_temp.canvas.buffer_rgba(), dtype=np.uint8)
    w_fig, h_fig = fig_temp.canvas.get_width_height()
    blended = buf.reshape(h_fig, w_fig, 4)[:, :, :3] / 255.0
    plt.close(fig_temp)

    return blended, total, f"Cell Grid ({G}×{G})"



# Main

def find_image_at_count(dataset_root, split, count):
    # Find one image path at a given count.
    csv = Path(dataset_root) / split / "metadata.csv"
    if not csv.exists():
        return None
    df = pd.read_csv(csv, low_memory=False)
    matches = df[df["count"] == count]
    if len(matches) == 0:
        return None
    row = matches.iloc[0]
    path = Path(dataset_root) / split / "images" / f"{row['image_id']}.png"
    return str(path) if path.exists() else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", default="data/dataset")
    parser.add_argument("--output-dir", default="images/gradcam")
    parser.add_argument("--counts", nargs="+", type=int,
                        default=[3, 10, 20, 30],
                        help="Counts to visualise")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    # Load models
    print("Loading models...")
    loaded = {}
    for name, info in MODELS.items():
        try:
            loaded[name] = load_model(info, device)
            print(f"  Loaded {name}")
        except Exception as e:
            print(f"  FAILED {name}: {e}")

    # Map counts to splits
    def get_split(c):
        if c in list(range(1, 9)) + list(range(12, 15)):
            return "train"
        elif c in [9, 10, 11]:
            return "interpolation"
        else:
            return "extrapolation"

    # Visualisation dispatch per model
    vis_funcs = {
        "DensityUNet": vis_density_unet,
        "ResNet-18": vis_resnet,
        "PerplexityCNN": vis_perplexity,
        "Subitizing 4x4": vis_subitizing,
    }

    for count in args.counts:
        split = get_split(count)
        img_path = find_image_at_count(args.dataset_root, split, count)
        if img_path is None:
            print(f"  No image for count={count} in {split}, skipping")
            continue

        print(f"\nProcessing count={count} ({split})...")
        tensor, raw = load_image(img_path)

        n_models = len(loaded)
        fig, axes = plt.subplots(1, n_models + 1, figsize=(3.5 * (n_models + 1), 3.5))

        # First panel: original image
        axes[0].imshow(raw)
        axes[0].set_title(f"Original (GT={count})", fontsize=10, fontweight="bold")
        axes[0].axis("off")

        # One panel per model
        for idx, (name, model) in enumerate(loaded.items()):
            ax = axes[idx + 1]
            vis_fn = vis_funcs.get(name)
            if vis_fn is None:
                ax.text(0.5, 0.5, "No vis", ha="center", va="center")
                ax.set_title(name)
                ax.axis("off")
                continue

            try:
                blended, pred, method = vis_fn(model, tensor, raw, device)
                ax.imshow(blended)
                error = abs(pred - count)
                col = "#00cc44" if error < 0.5 else "#cc8800" if error < 1.5 else "#cc0000"
                ax.set_title(f"{name}\nPred: {pred:.1f} ({method})",
                            fontsize=9, color=col)
            except Exception as e:
                ax.text(0.5, 0.5, f"Error:\n{str(e)[:40]}", ha="center",
                       va="center", fontsize=7, transform=ax.transAxes)
                ax.set_title(name, fontsize=9)
            ax.axis("off")

        fig.suptitle(f"Model Attention at Count {count} ({split})",
                    fontsize=12, fontweight="bold", y=1.02)
        fig.tight_layout()

        fname = f"gradcam_count_{count}.png"
        fig.savefig(output_dir / fname, dpi=150, bbox_inches="tight")
        # Also save PDF for dissertation
        fig.savefig(output_dir / fname.replace(".png", ".pdf"),
                   format="pdf", bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved {fname}")

    print(f"\nDone! Figures in {output_dir}/")

if __name__ == "__main__":
    main()