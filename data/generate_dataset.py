"""
Neural Counting Dataset Generator
==================================
Generates a controlled synthetic dataset for studying visual counting.

Splits:
  - Train:         counts 1-8, 12-14  (11 counts — gap at 9-11, ceiling at 14)
  - Interpolation: counts 9-11        (inside training ceiling, never seen)
  - Extrapolation: counts 15-30       (beyond training ceiling, never seen)

Each image contains N objects drawn from:
  - 3 shapes  : circle, square, triangle
  - 6 colours : red, green, blue, yellow, cyan, magenta
  - 3 sizes   : small (12px radius), medium (18px), large (25px)

Object sizes reduced from original (18/28/40px) to fit up to 30 objects
in a 512x512 image without excessive overlap.

Overlap policy: reject any placement where bounding-box IoU with any
existing object exceeds MAX_OVERLAP_RATIO (0.20).

Output layout:
  dataset/
    train/images/          train_00001.png ...
    train/metadata.csv
    interpolation/images/
    interpolation/metadata.csv
    extrapolation/images/
    extrapolation/metadata.csv
    dataset_info.json      human-readable record of all design decisions
"""

import os
import json
import random
import math
import itertools
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

# Reproducibility - new seed for new dataset
SEED = 123
random.seed(SEED)
np.random.seed(SEED)

# Dataset configuration
IMG_SIZE           = 512
IMAGES_PER_COUNT   = 700
MAX_PLACE_ATTEMPTS = 500
MAX_OVERLAP_RATIO  = 0.20

# Reduced object sizes to accommodate up to 30 objects in 512x512
SIZES = {
    "small":  12,
    "medium": 18,
    "large":  25,
}

COLOURS = {
    "red":     (220,  50,  50),
    "green":   ( 50, 180,  50),
    "blue":    ( 50,  50, 220),
    "yellow":  (230, 210,  30),
    "cyan":    ( 30, 200, 210),
    "magenta": (210,  30, 210),
}

SHAPES = ["circle", "square", "triangle"]
BG_COLOUR = (240, 240, 240)

# Split count ranges
TRAIN_COUNTS  = list(range(1, 9)) + list(range(12, 15)) 
INTERP_COUNTS = list(range(9, 12))                       
EXTRAP_COUNTS = list(range(15, 31))                        

# Interpolation split: held-out attribute combos (12 of 54 total)
# These combos appear ONLY in interpolation - never in train or extrapolation.
HELD_OUT_COMBOS = frozenset({
    ("circle",   "red",     "large"),
    ("circle",   "cyan",    "small"),
    ("square",   "green",   "medium"),
    ("square",   "magenta", "large"),
    ("triangle", "blue",    "small"),
    ("triangle", "yellow",  "medium"),
    ("circle",   "blue",    "medium"),
    ("square",   "yellow",  "small"),
    ("triangle", "red",     "large"),
    ("circle",   "magenta", "medium"),
    ("square",   "cyan",    "large"),
    ("triangle", "green",   "small"),
})

ALL_COMBOS   = frozenset(itertools.product(SHAPES, COLOURS.keys(), SIZES.keys()))
TRAIN_COMBOS = ALL_COMBOS - HELD_OUT_COMBOS


# Data structures
@dataclass
class ObjectRecord:
    shape:   str
    colour:  str
    size:    str
    radius:  int
    cx:      int
    cy:      int
    bbox_x1: int
    bbox_y1: int
    bbox_x2: int
    bbox_y2: int


@dataclass
class ImageRecord:
    image_id:           str
    split:              str
    count:              int
    objects:            List[ObjectRecord] = field(default_factory=list)
    min_pairwise_dist:  float = 0.0
    mean_pairwise_dist: float = 0.0
    max_overlap_ratio:  float = 0.0


# Geometry helpers

def bbox_iou(a: ObjectRecord, b: ObjectRecord) -> float:
    ix1 = max(a.bbox_x1, b.bbox_x1)
    iy1 = max(a.bbox_y1, b.bbox_y1)
    ix2 = min(a.bbox_x2, b.bbox_x2)
    iy2 = min(a.bbox_y2, b.bbox_y2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = (a.bbox_x2 - a.bbox_x1) * (a.bbox_y2 - a.bbox_y1)
    area_b = (b.bbox_x2 - b.bbox_x1) * (b.bbox_y2 - b.bbox_y1)
    union  = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def centre_distance(a: ObjectRecord, b: ObjectRecord) -> float:
    return math.hypot(a.cx - b.cx, a.cy - b.cy)


def clamp_centre(radius: int, margin: int = 4) -> Tuple[int, int]:
    lo = radius + margin
    hi = IMG_SIZE - radius - margin
    if lo >= hi:
        return IMG_SIZE // 2, IMG_SIZE // 2
    return random.randint(lo, hi), random.randint(lo, hi)


# Drawing

def draw_triangle(draw: ImageDraw.Draw,
                  cx: int, cy: int, radius: int,
                  fill: Tuple) -> None:
    h = int(radius * math.sqrt(3))
    pts = [
        (cx,          cy - radius),
        (cx - radius, cy + h // 2),
        (cx + radius, cy + h // 2),
    ]
    draw.polygon(pts, fill=fill)


def draw_object(draw: ImageDraw.Draw, obj: ObjectRecord) -> None:
    fill = COLOURS[obj.colour]
    r, cx, cy = obj.radius, obj.cx, obj.cy
    if obj.shape == "circle":
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill)
    elif obj.shape == "square":
        draw.rectangle([cx - r, cy - r, cx + r, cy + r], fill=fill)
    elif obj.shape == "triangle":
        draw_triangle(draw, cx, cy, r, fill)


def render_image(objects: List[ObjectRecord]) -> Image.Image:
    img  = Image.new("RGB", (IMG_SIZE, IMG_SIZE), BG_COLOUR)
    draw = ImageDraw.Draw(img)
    for obj in objects:
        draw_object(draw, obj)
    return img


# Object placement

def try_place_object(existing: List[ObjectRecord],
                     allowed_combos: frozenset) -> Optional[ObjectRecord]:
    combo_list = list(allowed_combos)
    for _ in range(MAX_PLACE_ATTEMPTS):
        shape, colour, size_name = random.choice(combo_list)
        radius = SIZES[size_name]
        cx, cy = clamp_centre(radius)
        x1, y1 = cx - radius, cy - radius
        x2, y2 = cx + radius, cy + radius
        candidate = ObjectRecord(
            shape=shape, colour=colour, size=size_name, radius=radius,
            cx=cx, cy=cy,
            bbox_x1=x1, bbox_y1=y1, bbox_x2=x2, bbox_y2=y2,
        )
        if all(bbox_iou(candidate, e) <= MAX_OVERLAP_RATIO for e in existing):
            return candidate
    return None


def generate_image(count: int,
                   allowed_combos: frozenset,
                   image_id: str,
                   split: str) -> Optional[ImageRecord]:
    objects: List[ObjectRecord] = []
    for _ in range(count):
        obj = try_place_object(objects, allowed_combos)
        if obj is None:
            return None
        objects.append(obj)

    pairs = [
        (objects[i], objects[j])
        for i in range(len(objects))
        for j in range(i + 1, len(objects))
    ]
    dists    = [centre_distance(a, b) for a, b in pairs]
    overlaps = [bbox_iou(a, b)        for a, b in pairs]

    return ImageRecord(
        image_id=image_id,
        split=split,
        count=count,
        objects=objects,
        min_pairwise_dist=  round(min(dists),     2) if dists else 0.0,
        mean_pairwise_dist= round(sum(dists) / len(dists), 2) if dists else 0.0,
        max_overlap_ratio=  round(max(overlaps),  4) if overlaps else 0.0,
    )


# Split generation

def generate_split(split_name: str,
                   count_list: list,
                   allowed_combos: frozenset,
                   out_dir: str) -> pd.DataFrame:
    img_dir = os.path.join(out_dir, split_name, "images")
    os.makedirs(img_dir, exist_ok=True)

    rows = []
    global_idx = 1

    for count in count_list:
        generated = 0
        attempts  = 0

        while generated < IMAGES_PER_COUNT:
            attempts += 1
            if attempts > IMAGES_PER_COUNT * 20:
                print(f"  WARNING: hit attempt ceiling at count={count}, "
                      f"only {generated} images generated.")
                break

            image_id = f"{split_name}_{global_idx:05d}"
            record   = generate_image(count, allowed_combos, image_id, split_name)
            if record is None:
                continue

            img_path = os.path.join(img_dir, f"{image_id}.png")
            render_image(record.objects).save(img_path)

            row = {
                "image_id":           record.image_id,
                "split":              record.split,
                "count":              record.count,
                "min_pairwise_dist":  record.min_pairwise_dist,
                "mean_pairwise_dist": record.mean_pairwise_dist,
                "max_overlap_ratio":  record.max_overlap_ratio,
            }
            for i, obj in enumerate(record.objects):
                row[f"obj_{i}_shape"]  = obj.shape
                row[f"obj_{i}_colour"] = obj.colour
                row[f"obj_{i}_size"]   = obj.size
                row[f"obj_{i}_cx"]     = obj.cx
                row[f"obj_{i}_cy"]     = obj.cy
                row[f"obj_{i}_radius"] = obj.radius

            rows.append(row)
            global_idx += 1
            generated  += 1

        print(f"  [{split_name}] count={count}: "
              f"{generated}/{IMAGES_PER_COUNT} images  "
              f"({attempts} placement attempts)")

    df = pd.DataFrame(rows)
    csv_path = os.path.join(out_dir, split_name, "metadata.csv")
    df.to_csv(csv_path, index=False)
    print(f"  Saved: {csv_path}  ({len(df)} rows)")
    return df


# Verification

def verify(train_df: pd.DataFrame,
           interp_df: pd.DataFrame,
           extrap_df: pd.DataFrame) -> None:

    train_counts_seen  = set(train_df["count"].unique())
    interp_counts_seen = set(interp_df["count"].unique())
    extrap_counts_seen = set(extrap_df["count"].unique())

    assert not (train_counts_seen & interp_counts_seen), \
        f"Count overlap between train and interp: {train_counts_seen & interp_counts_seen}"
    assert not (train_counts_seen & extrap_counts_seen), \
        f"Count overlap between train and extrap: {train_counts_seen & extrap_counts_seen}"
    assert not (interp_counts_seen & extrap_counts_seen), \
        f"Count overlap between interp and extrap: {interp_counts_seen & extrap_counts_seen}"
    print(f"  Count-range check PASSED")

    train_max = max(train_counts_seen)
    assert all(c <= train_max for c in interp_counts_seen), \
        "Interpolation counts exceed training ceiling"
    print(f"  Interpolation within ceiling check PASSED  (ceiling={train_max})")

    assert all(c > train_max for c in extrap_counts_seen), \
        "Extrapolation counts not all beyond training ceiling"
    print(f"  Extrapolation beyond ceiling check PASSED")

    assert train_counts_seen  == set(TRAIN_COUNTS),  f"Train counts wrong:  {train_counts_seen}"
    assert interp_counts_seen == set(INTERP_COUNTS), f"Interp counts wrong: {interp_counts_seen}"
    assert extrap_counts_seen == set(EXTRAP_COUNTS), f"Extrap counts wrong: {extrap_counts_seen}"
    print(f"  Count set check PASSED")


def print_summary(train_df, interp_df, extrap_df) -> None:
    total = len(train_df) + len(interp_df) + len(extrap_df)
    print(f"\n{'='*50}")
    print(f"  DATASET SUMMARY  ({total} images total)")
    print(f"{'='*50}")
    for name, df in [("Train", train_df),
                     ("Interpolation", interp_df),
                     ("Extrapolation", extrap_df)]:
        dist = df["count"].value_counts().sort_index()
        print(f"\n  {name} ({len(df)} images)")
        for count, n in dist.items():
            print(f"    count={count}: {n} images")


# Main

def main():
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")
    os.makedirs(out_dir, exist_ok=True)

    dataset_info = {
        "seed":               SEED,
        "img_size":           IMG_SIZE,
        "images_per_count":   IMAGES_PER_COUNT,
        "max_overlap_ratio":  MAX_OVERLAP_RATIO,
        "max_place_attempts": MAX_PLACE_ATTEMPTS,
        "shapes":             SHAPES,
        "colours":            list(COLOURS.keys()),
        "sizes":              SIZES,
        "total_combos":       len(ALL_COMBOS),
        "train_combos":       len(TRAIN_COMBOS),
        "held_out_combos":    sorted([list(c) for c in HELD_OUT_COMBOS]),
        "splits": {
            "train":         f"counts {TRAIN_COUNTS}, TRAIN_COMBOS only",
            "interpolation": f"counts {INTERP_COUNTS}, HELD_OUT_COMBOS only",
            "extrapolation": f"counts {EXTRAP_COUNTS}, TRAIN_COMBOS only",
        },
    }
    info_path = os.path.join(out_dir, "dataset_info.json")
    with open(info_path, "w") as f:
        json.dump(dataset_info, f, indent=2)
    print(f"Design decisions saved to {info_path}\n")

    print(f"Generating TRAIN split  (counts {TRAIN_COUNTS})...")
    train_df = generate_split("train", TRAIN_COUNTS, TRAIN_COMBOS, out_dir)

    print(f"\nGenerating INTERPOLATION split  (counts {INTERP_COUNTS})...")
    interp_df = generate_split("interpolation", INTERP_COUNTS, HELD_OUT_COMBOS, out_dir)

    print(f"\nGenerating EXTRAPOLATION split  (counts {EXTRAP_COUNTS})...")
    extrap_df = generate_split("extrapolation", EXTRAP_COUNTS, TRAIN_COMBOS, out_dir)

    print("\nRunning verification checks...")
    verify(train_df, interp_df, extrap_df)

    print_summary(train_df, interp_df, extrap_df)
    print("\nDone.")


if __name__ == "__main__":
    main()