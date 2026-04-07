"""
PyTorch Dataset for the neural counting dataset.

Each item returned is a dict:
    {
        "image"      : FloatTensor [3, 512, 512]  normalised to ImageNet stats
        "count_float": FloatTensor scalar          for regression loss
        "count_int"  : LongTensor  scalar          for classification loss (0-indexed)
        "image_id"   : str                         for error analysis
        "split"      : str                         train / interpolation / extrapolation
    }

count_int is 0-indexed for nn.CrossEntropyLoss: count 1 -> class 0, count 30 -> class 29.

Dataset split structure (new dataset):
    Train:         counts 1-8, 12-14  (11 counts, gap at 9-11)
    Interpolation: counts 9-11        (inside training ceiling, never seen)
    Extrapolation: counts 15-30       (beyond training ceiling, never seen)
"""

import os
from typing import Dict, Optional, Callable

import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def get_train_transforms() -> transforms.Compose:
    # Augmentations for training.
    return transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(
            brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_eval_transforms() -> transforms.Compose:
    # No augmentation for eval splits.
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class CountingDataset(Dataset):
    # Loads images and metadata for one split of the neural counting dataset.

    def __init__(self,
                 split_dir:  str,
                 transform:  Optional[Callable] = None,
                 max_count:  Optional[int] = None):
        self.split_dir  = split_dir
        self.images_dir = os.path.join(split_dir, "images")
        self.transform  = transform or get_eval_transforms()

        csv_path = os.path.join(split_dir, "metadata.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(
                f"metadata.csv not found at {csv_path}\n"
                f"Have you run data/generate_dataset.py yet?"
            )
        self.metadata = pd.read_csv(csv_path)

        if max_count is not None:
            self.metadata = self.metadata[
                self.metadata["count"] <= max_count
            ].reset_index(drop=True)

        self.split_name = os.path.basename(split_dir)

    def __len__(self) -> int:
        return len(self.metadata)

    def __getitem__(self, idx: int) -> Dict:
        row   = self.metadata.iloc[idx]
        image = Image.open(
            os.path.join(self.images_dir, f"{row['image_id']}.png")
        ).convert("RGB")
        image = self.transform(image)

        return {
            "image":       image,
            "count_float": torch.tensor(float(row["count"]), dtype=torch.float32),
            "count_int":   torch.tensor(int(row["count"]) - 1, dtype=torch.long),
            # 0-indexed: count 1 -> 0, count 30 -> 29
            "image_id":    row["image_id"],
            "split":       self.split_name,
        }

    def get_count_distribution(self) -> pd.Series:
        return self.metadata["count"].value_counts().sort_index()

    def __repr__(self) -> str:
        return (
            f"CountingDataset(split='{self.split_name}', "
            f"n={len(self)}, "
            f"counts={sorted(self.metadata['count'].unique().tolist())})"
        )


def get_dataloaders(
    dataset_root: str  = "data/dataset",
    batch_size:   int  = 32,
    num_workers:  int  = 4,
    pin_memory:   bool = True,
) -> Dict[str, DataLoader]:
    # Build DataLoaders for all three splits. Returns dict with keys: "train", "interpolation", "extrapolation".
    splits = {
        "train":         (get_train_transforms(), True),
        "interpolation": (get_eval_transforms(),  False),
        "extrapolation": (get_eval_transforms(),  False),
    }

    loaders = {}
    for split_name, (transform, shuffle) in splits.items():
        split_dir = os.path.join(dataset_root, split_name)
        if not os.path.isdir(split_dir):
            print(f"  Warning: split directory not found: {split_dir} — skipping.")
            continue
        dataset = CountingDataset(split_dir=split_dir, transform=transform)
        loaders[split_name] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
        )
        print(f"  {split_name:>15}: {dataset}")

    return loaders


if __name__ == "__main__":
    import sys
    dataset_root = sys.argv[1] if len(sys.argv) > 1 else "data/dataset"
    print(f"Testing CountingDataset with root: {dataset_root}\n")

    for split in ["train", "interpolation", "extrapolation"]:
        split_dir = os.path.join(dataset_root, split)
        if not os.path.isdir(split_dir):
            print(f"  Skipping {split} — directory not found.")
            continue
        ds   = CountingDataset(split_dir=split_dir,
                               transform=get_eval_transforms())
        print(f"  {ds}")
        item = ds[0]
        assert item["image"].shape == torch.Size([3, 512, 512]), \
            f"Unexpected image shape: {item['image'].shape}"
        assert item["count_float"].dtype == torch.float32
        assert item["count_int"].dtype   == torch.long
        # count_int should be 0-indexed
        assert item["count_int"].item() == int(item["count_float"].item()) - 1
        print(f"    image_id={item['image_id']}, "
              f"count={item['count_float'].item():.0f}, "
              f"class_idx={item['count_int'].item()}")
        print()

    print("Building DataLoaders...")
    loaders = get_dataloaders(dataset_root=dataset_root, batch_size=32,
                              num_workers=0, pin_memory=False)
    for split_name, loader in loaders.items():
        batch = next(iter(loader))
        print(f"  {split_name:>15}: images={tuple(batch['image'].shape)}, "
              f"counts={batch['count_float'][:4].tolist()}")
    print("\nAll checks passed.")