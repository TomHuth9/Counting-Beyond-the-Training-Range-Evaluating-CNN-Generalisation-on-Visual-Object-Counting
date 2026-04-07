#!/usr/bin/env python3
"""
Generate example images and failure case images for the presentation.

This script loads trained model checkpoints, runs inference on dataset
images, and produces annotated images showing:
  1. Example predictions at various counts (success cases)
  2. Failure cases where models miscount significantly

Usage:
    python generate_example_images.py \
        --dataset-root data/dataset \
        --results-dir experiments/results \
        --output-dir images/examples
"""

import os
import sys
import argparse
import json
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# EDIT THIS: point to your actual model checkpoints

MODELS = {
    "DensityUNet": {
        "module": "models.density_unet",
        "class": "DensityUNet",
        "checkpoint": "experiments/results/track_a_density_unet/best_model.pt",
        "kwargs": {},
        "is_density": True,  # count = sum of density map
    },
    "ResNet-18": {
        "module": "models.baseline_cnn",
        "class": "ResNetCounter",
        "checkpoint": "experiments/results/track_b_resnet18/best_model.pt",
        "kwargs": {},
        "is_density": False,
    },
    "PerplexityCNN": {
        "module": "models.perplexity_cnn",
        "class": "ObjectCounterCNN",
        "checkpoint": "experiments/results/track_c_perplexity/best_model.pt",
        "kwargs": {},
        "is_density": False,
    },
    "Subitizing 4x4": {
        "module": "models.subitizing_cnn",
        "class": "SubitizingCNN",
        "checkpoint": "experiments/results/track_a_subitizing_4x4/best_model.pt",
        "kwargs": {"grid_size": 4},
        "is_density": False,
    },
}

# ImageNet normalisation (must match training)
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])


def load_model(model_info, device):
    # Load a model from checkpoint.
    import importlib
    mod = importlib.import_module(model_info["module"])
    cls = getattr(mod, model_info["class"])
    model = cls(**model_info["kwargs"])
    
    checkpoint = torch.load(model_info["checkpoint"], map_location=device, weights_only=False)
    # Checkpoints saved by train.py use "model_state" as the key
    if "model_state" in checkpoint:
        model.load_state_dict(checkpoint["model_state"])
    elif "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()
    model.to(device)
    return model


def load_image(image_path, size=512):
    # Load and preprocess an image for inference.
    img = Image.open(image_path).convert("RGB")
    img_np = np.array(img.resize((size, size))) / 255.0
    img_norm = (img_np - MEAN) / STD
    tensor = torch.FloatTensor(img_norm.transpose(2, 0, 1)).unsqueeze(0)
    return tensor, img


def predict(model, tensor, is_density=False):
    # Run inference and return predicted count.
    with torch.no_grad():
        output = model(tensor)
        if is_density:
            # For density models, count = sum of density map
            count = output.sum().item()
        else:
            count = output.item()
    return count


def annotate_image(img, gt_count, predictions, fontsize=18):
    """
    Annotate a PIL image with ground truth and model predictions.
    Returns:
        annotated PIL Image
    """
    # Create a larger canvas with annotation space at bottom
    w, h = img.size
    bar_height = 20 + len(predictions) * 22
    canvas = Image.new("RGB", (w, h + bar_height), (255, 255, 255))
    canvas.paste(img, (0, 0))
    
    draw = ImageDraw.Draw(canvas)
    
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", fontsize)
        font_small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", fontsize - 4)
    except:
        font = ImageFont.load_default()
        font_small = font
    
    # Ground truth label at top-left
    gt_text = f"GT: {gt_count}"
    draw.rectangle([5, 5, 5 + len(gt_text) * 11, 5 + fontsize + 6], fill=(0, 0, 0, 180))
    draw.text((8, 7), gt_text, fill=(255, 255, 255), font=font)
    
    # Model predictions at bottom
    y = h + 4
    for name, pred in predictions.items():
        error = abs(pred - gt_count)
        if error < 0.5:
            colour = (34, 139, 34)  # green - correct
        elif error < 1.5:
            colour = (200, 150, 0)  # amber - close
        else:
            colour = (200, 30, 30)  # red - wrong
        
        text = f"{name}: {pred:.1f}  (err: {error:.1f})"
        draw.text((8, y), text, fill=colour, font=font_small)
        y += 20
    
    return canvas


def find_images_by_count(dataset_root, split, target_count, n=5):
    # Find image paths for a specific count in a split.
    # pandas imported at top
    split_dir = Path(dataset_root) / split
    csv_path = split_dir / "metadata.csv"
    
    if not csv_path.exists():
        print(f"  WARNING: {csv_path} not found")
        return []
    
    df = pd.read_csv(csv_path)
    matches = df[df["count"] == target_count]
    
    images = []
    for _, row in matches.head(n).iterrows():
        img_path = split_dir / "images" / f"{row['image_id']}.png"
        if img_path.exists():
            images.append((str(img_path), int(row["count"])))
    
    return images


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", default="data/dataset")
    parser.add_argument("--results-dir", default="experiments/results")
    parser.add_argument("--output-dir", default="images/examples")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    
    # Load all models
    print("Loading models...")
    models = {}
    for name, info in MODELS.items():
        try:
            models[name] = load_model(info, device)
            print(f"  Loaded {name}")
        except Exception as e:
            print(f"  FAILED to load {name}: {e}")
    
    if not models:
        print("No models loaded! Edit MODELS dict with correct paths.")
        sys.exit(1)
    
    
    # DIAGNOSTICS: check dataset structure
    
    print("\n=== Dataset structure ===")
    ds_root = Path(args.dataset_root)
    for split in ["train", "interpolation", "extrapolation"]:
        split_dir = ds_root / split
        csv = split_dir / "metadata.csv"
        imgs = split_dir / "images"
        if csv.exists():
            df_check = pd.read_csv(csv)
            print(f"  {split}/metadata.csv: {len(df_check)} rows, counts {sorted(df_check['count'].unique().tolist())}")
        else:
            print(f"  {split}/metadata.csv: NOT FOUND")
        if imgs.exists():
            n_imgs = len([f for f in os.listdir(imgs) if f.endswith('.png')])
            print(f"  {split}/images/: {n_imgs} png files")
        else:
            print(f"  {split}/images/: NOT FOUND")
    
    # Also check if there's a single metadata.csv at the root
    root_csv = ds_root / "metadata.csv"
    if root_csv.exists():
        df_root = pd.read_csv(root_csv)
        print(f"\n  ROOT metadata.csv found: {len(df_root)} rows")
        if "split" in df_root.columns:
            print(f"  Splits in root CSV: {df_root['split'].unique().tolist()}")
            print("  NOTE: Your dataset may use a single CSV with a 'split' column.")
            print("  The script expects per-split folders. See below for fix.")
    
    
    # PART 1: Example predictions at representative counts
    
    print("\n=== Generating example prediction images ===")
    
    example_counts = {
        "train": [3, 8, 14],          
        "interpolation": [9, 10, 11], 
        "extrapolation": [18, 25, 30]
    }
    
    all_examples = []
    for split, counts in example_counts.items():
        for count in counts:
            results = find_images_by_count(args.dataset_root, split, count, n=1)
            if not results:
                print(f"  No image found for {split}/count={count}")
                continue
            
            img_path, gt_count = results[0]
            tensor, pil_img = load_image(img_path)
            tensor = tensor.to(device)
            
            predictions = {}
            for model_name, model in models.items():
                is_density = MODELS[model_name]["is_density"]
                pred = predict(model, tensor, is_density)
                predictions[model_name] = pred
            
            annotated = annotate_image(pil_img, count, predictions)
            fname = f"example_{split}_{count}.png"
            annotated.save(output_dir / fname)
            all_examples.append((split, count, predictions))
            print(f"  Saved {fname}")
    
    
    # PART 2: Failure cases
    
    print("\n=== Finding failure cases ===")
    print("Scanning extrapolation images for worst predictions...")
    
    # Scan a batch of extrapolation images to find failures
    extrap_dir = Path(args.dataset_root) / "extrapolation"
    failures = []  # (image_path, gt_count, model_name, pred, error)
    
    csv_path = extrap_dir / "metadata.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        # Focus on high counts (25-30) where failures are most likely
        high_count_df = df[df["count"] >= 25]
        if len(high_count_df) > 0:
            labels = high_count_df.to_dict("records")
        else:
            labels = df.to_dict("records")
    else:
        print("  No metadata.csv found in extrapolation split")
        print("  To find failure cases, need ground truth labels.")
        labels = []
    
    # Sample 50 images
    sample_size = min(50, len(labels))
    random.seed(42)
    sample = random.sample(labels, sample_size) if len(labels) > sample_size else labels
    
    print(f"  Scanning {len(sample)} images across {len(models)} models...")
    for idx, entry in enumerate(sample):
        if (idx + 1) % 10 == 0:
            print(f"    {idx+1}/{len(sample)}...")
        gt = int(entry["count"])
        img_path = extrap_dir / "images" / f"{entry['image_id']}.png"
        if not img_path.exists():
            continue
        
        tensor, pil_img = load_image(str(img_path))
        tensor = tensor.to(device)
        
        for model_name, model in models.items():
            is_density = MODELS[model_name]["is_density"]
            pred = predict(model, tensor, is_density)
            error = abs(pred - gt)
            failures.append((str(img_path), gt, model_name, pred, error, pil_img))
    
    # Sort by error and take worst 6 (ensuring variety of models)
    failures.sort(key=lambda x: -x[4])
    
    seen_models = set()
    worst_failures = []
    for f in failures:
        model_name = f[2]
        if model_name not in seen_models or len(worst_failures) < 6:
            worst_failures.append(f)
            seen_models.add(model_name)
        if len(worst_failures) >= 6:
            break
    
    for i, (img_path, gt, model_name, pred, error, pil_img) in enumerate(worst_failures):
        # Get all model predictions for this image
        tensor, _ = load_image(img_path)
        tensor = tensor.to(device)
        
        predictions = {}
        for mn, m in models.items():
            is_density = MODELS[mn]["is_density"]
            predictions[mn] = predict(m, tensor, is_density)
        
        annotated = annotate_image(pil_img, gt, predictions)
        fname = f"failure_{i+1}_gt{gt}_{model_name.replace(' ', '_')}.png"
        annotated.save(output_dir / fname)
        print(f"  Saved {fname}: GT={gt}, worst={model_name} pred={pred:.1f} (err={error:.1f})")
    
    
    # PART 3: Summary
    
    print(f"""
=== DONE ===

Images saved in {output_dir}/

EXAMPLE PREDICTIONS (for "what the models see" slide):
  example_train_3.png, example_train_8.png, example_train_14.png
  example_interpolation_9.png, ..._10.png, ..._11.png
  example_extrapolation_18.png, ..._25.png, ..._30.png
""")


if __name__ == "__main__":
    main()