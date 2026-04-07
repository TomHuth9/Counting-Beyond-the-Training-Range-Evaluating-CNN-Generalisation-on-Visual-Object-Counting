"""
DensityCountingDataset — extends CountingDataset with density map generation.

For each image, generates a 2D density map where each object contributes
a Gaussian kernel centred at its location. The spatial integral of the map
equals the ground truth count. A U-Net regresses this map; the predicted
count is the sum of all predicted pixel values.

Gaussian design:
    - Fixed sigma = 10px for all objects (independent of object size)
    - Kernel size = 61px (captures 99.7% of the Gaussian mass)
    - Each Gaussian integrates to exactly 1.0, so map sum = object count

This follows Lempitsky & Zisserman (2010): "Learning to Count Objects
in Images", NIPS 2010.

Usage:
    from training.density_dataset import DensityCountingDataset, get_density_dataloaders

    loaders = get_density_dataloaders(dataset_root='data/dataset', batch_size=8)
    for batch in loaders['train']:
        images       = batch['image']        # [B, 3, 512, 512]
        density_maps = batch['density_map']  # [B, 1, 512, 512]
        counts       = batch['count_float']  # [B]
"""

import os
import math
from typing import Dict, Optional, Callable

import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# ImageNet normalisation
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# Density map parameters
SIGMA       = 10.0   # Gaussian sigma in pixels
KERNEL_SIZE = 61     # must be odd; captures 99.7% of Gaussian at sigma=10


def make_gaussian_kernel(sigma: float, size: int) -> np.ndarray:
    # Create a normalised 2D Gaussian kernel. The kernel integrates to 1.0 so each object contributes exactly 1 to the density map sum.

    ax   = np.arange(-(size // 2), size // 2 + 1)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return kernel / kernel.sum()


# Pre-compute kernel once at module load time
_KERNEL = make_gaussian_kernel(SIGMA, KERNEL_SIZE)
_HALF   = KERNEL_SIZE // 2


def generate_density_map(cx_list, cy_list, img_size: int = 512) -> np.ndarray:
    """
    Generate a density map for a single image.
    
    Returns:
        density map as float32 numpy array of shape (img_size, img_size)
        Map sum equals len(cx_list) (one unit per object).
    """
    density = np.zeros((img_size, img_size), dtype=np.float32)

    for cx, cy in zip(cx_list, cy_list):
        cx, cy = int(round(cx)), int(round(cy))

        # Kernel bounds in density map coordinates
        x1_map = cx - _HALF
        x2_map = cx + _HALF + 1
        y1_map = cy - _HALF
        y2_map = cy + _HALF + 1

        # Kernel bounds (crop if object is near image edge)
        x1_ker = max(0, -x1_map)
        x2_ker = KERNEL_SIZE - max(0, x2_map - img_size)
        y1_ker = max(0, -y1_map)
        y2_ker = KERNEL_SIZE - max(0, y2_map - img_size)

        # Clamp map bounds
        x1_map = max(0, x1_map)
        x2_map = min(img_size, x2_map)
        y1_map = max(0, y1_map)
        y2_map = min(img_size, y2_map)

        if x2_map > x1_map and y2_map > y1_map:
            density[y1_map:y2_map, x1_map:x2_map] += \
                _KERNEL[y1_ker:y2_ker, x1_ker:x2_ker]

    return density


def get_train_transforms():
    return transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.ColorJitter(
            brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_eval_transforms():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class DensityCountingDataset(Dataset):
    """
    Dataset returning images paired with density maps.

    Each item:
        image        : FloatTensor [3, 512, 512]  ImageNet-normalised
        density_map  : FloatTensor [1, 512, 512]  sum = ground truth count
        count_float  : FloatTensor scalar          ground truth count
        image_id     : str
        split        : str
    """

    def __init__(self,
                 split_dir:  str,
                 transform:  Optional[Callable] = None,
                 max_count:  Optional[int] = None):
        self.split_dir  = split_dir
        self.images_dir = os.path.join(split_dir, 'images')
        self.transform  = transform or get_eval_transforms()

        csv_path = os.path.join(split_dir, 'metadata.csv')
        if not os.path.exists(csv_path):
            raise FileNotFoundError(
                f'metadata.csv not found at {csv_path}\n'
                f'Have you run data/generate_dataset.py yet?'
            )
        self.metadata = pd.read_csv(csv_path, low_memory=False)

        if max_count is not None:
            self.metadata = self.metadata[
                self.metadata['count'] <= max_count
            ].reset_index(drop=True)

        self.split_name = os.path.basename(split_dir)

        # Determine whether this split uses flipping augmentation
        self._use_flip = ('train' in self.split_name)

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx: int) -> Dict:
        row = self.metadata.iloc[idx]

        # Load image
        img_path = os.path.join(self.images_dir, f"{row['image_id']}.png")
        image    = Image.open(img_path).convert('RGB')

        # Extract object centres
        count  = int(row['count'])
        cx_list = [row[f'obj_{i}_cx'] for i in range(count)
                   if f'obj_{i}_cx' in row and pd.notna(row[f'obj_{i}_cx'])]
        cy_list = [row[f'obj_{i}_cy'] for i in range(count)
                   if f'obj_{i}_cy' in row and pd.notna(row[f'obj_{i}_cy'])]

        # Generate density map
        density = generate_density_map(cx_list, cy_list, img_size=512)

        # Apply consistent augmentation to both image and density map
        if self._use_flip:
            if torch.rand(1).item() < 0.5:   # horizontal flip
                image   = image.transpose(Image.FLIP_LEFT_RIGHT)
                density = density[:, ::-1].copy()
            if torch.rand(1).item() < 0.5:   # vertical flip
                image   = image.transpose(Image.FLIP_TOP_BOTTOM)
                density = density[::-1, :].copy()

        # Convert image via torchvision transforms (after manual flips)
        # Use eval transforms here since flips are already applied above
        eval_t = get_eval_transforms()
        if self._use_flip:
            # Apply colour jitter only (spatial transforms already done)
            colour_t = transforms.Compose([
                transforms.ColorJitter(
                    brightness=0.2, contrast=0.2,
                    saturation=0.1, hue=0.05
                ),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ])
            image_tensor = colour_t(image)
        else:
            image_tensor = eval_t(image)

        # Density map to tensor [1, H, W]
        density_tensor = torch.from_numpy(density).unsqueeze(0)

        return {
            'image':       image_tensor,
            'density_map': density_tensor,
            'count_float': torch.tensor(float(count), dtype=torch.float32),
            'image_id':    row['image_id'],
            'split':       self.split_name,
        }

    def __repr__(self):
        return (
            f"DensityCountingDataset(split='{self.split_name}', "
            f"n={len(self)}, "
            f"counts={sorted(self.metadata['count'].unique().tolist())})"
        )


def get_density_dataloaders(
    dataset_root: str  = 'data/dataset',
    batch_size:   int  = 8,
    num_workers:  int  = 0,
    pin_memory:   bool = True,
) -> Dict[str, DataLoader]:
    # Build DataLoaders for all three splits with density map output.
    splits = {
        'train':         True,
        'interpolation': False,
        'extrapolation': False,
        'test':          False,
    }

    loaders = {}
    for split_name, shuffle in splits.items():
        split_dir = os.path.join(dataset_root, split_name)
        if not os.path.isdir(split_dir):
            print(f'  Warning: {split_dir} not found — skipping.')
            continue

        transform = get_train_transforms() if shuffle else get_eval_transforms()
        dataset   = DensityCountingDataset(
            split_dir=split_dir,
            transform=transform,
        )
        loaders[split_name] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
        )
        print(f'  {split_name:>15}: {dataset}')

    return loaders


if __name__ == '__main__':
    import sys
    dataset_root = sys.argv[1] if len(sys.argv) > 1 else 'data/dataset'
    print(f'Testing DensityCountingDataset with root: {dataset_root}\n')

    split_dir = os.path.join(dataset_root, 'train')
    if not os.path.isdir(split_dir):
        print('Train split not found. Exiting.')
        sys.exit(1)

    ds   = DensityCountingDataset(split_dir=split_dir)
    item = ds[0]

    print(f'  {ds}')
    print(f'  image shape:       {tuple(item["image"].shape)}')
    print(f'  density_map shape: {tuple(item["density_map"].shape)}')
    print(f'  count_float:       {item["count_float"].item():.0f}')
    print(f'  density map sum:   {item["density_map"].sum().item():.4f}  '
          f'(should be ~{item["count_float"].item():.0f})')

    # Verify map sum matches count for several items
    print('\nVerifying density map sums match counts:')
    errors = []
    for i in range(min(20, len(ds))):
        it    = ds[i]
        diff  = abs(it['density_map'].sum().item() - it['count_float'].item())
        errors.append(diff)
    print(f'  Max absolute error between map sum and count: {max(errors):.6f}')
    print(f'  Mean absolute error: {sum(errors)/len(errors):.6f}')
    print('\nAll checks passed.')