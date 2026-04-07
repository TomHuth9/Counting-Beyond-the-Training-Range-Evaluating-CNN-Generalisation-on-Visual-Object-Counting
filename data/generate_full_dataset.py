"""
Full-range dataset generator for verification experiments.

Combines all three existing splits (train/interpolation/extrapolation)
into a single pool, then performs a stratified 80/20 split ensuring
every count (1-30) is equally represented in both train and test.

Output layout:
  dataset_full/
    train/images/
    train/metadata.csv
    test/images/          (symlinks to avoid duplicating 21,000 images)
    test/metadata.csv
    dataset_info.json
"""

import os
import json
import shutil
import random
import pandas as pd
from pathlib import Path

SEED             = 42
IMAGES_PER_COUNT = 700
TEST_PER_COUNT   = 140   # 20% of 700
TRAIN_PER_COUNT  = 560   # 80% of 700
COUNTS           = list(range(1, 31))

random.seed(SEED)

def main():
    script_dir   = Path(os.path.dirname(os.path.abspath(__file__)))
    src_root     = script_dir / 'dataset'
    out_root     = script_dir / 'dataset_full'

    # Verify source exists
    for split in ['train', 'interpolation', 'extrapolation']:
        assert (src_root / split / 'metadata.csv').exists(), \
            f'Missing: {src_root / split / "metadata.csv"}'

    # Load all metadata
    print('Loading existing metadata...')
    dfs = []
    for split in ['train', 'interpolation', 'extrapolation']:
        df = pd.read_csv(src_root / split / 'metadata.csv', low_memory=False)
        df['source_split'] = split
        df['source_image_path'] = str(src_root / split / 'images')
        dfs.append(df)
    all_df = pd.concat(dfs, ignore_index=True)
    print(f'  Total images: {len(all_df)} across counts {sorted(all_df["count"].unique().tolist())}')

    # Stratified split: 140 test + 560 train per count
    train_rows, test_rows = [], []
    for count in COUNTS:
        subset = all_df[all_df['count'] == count].sample(
            frac=1, random_state=SEED
        ).reset_index(drop=True)
        assert len(subset) == IMAGES_PER_COUNT, \
            f'Expected {IMAGES_PER_COUNT} images for count {count}, got {len(subset)}'
        test_rows.append(subset.iloc[:TEST_PER_COUNT])
        train_rows.append(subset.iloc[TEST_PER_COUNT:])

    train_df = pd.concat(train_rows, ignore_index=True)
    test_df  = pd.concat(test_rows,  ignore_index=True)
    print(f'  Train: {len(train_df)} images  Test: {len(test_df)} images')

    # Create output directories
    for split in ['train', 'test']:
        (out_root / split / 'images').mkdir(parents=True, exist_ok=True)

    # Copy images and build new metadata CSVs
    for split_name, df in [('train', train_df), ('test', test_df)]:
        print(f'\nProcessing {split_name} split...')
        new_rows = []
        for idx, (_, row) in enumerate(df.iterrows()):
            src_path = Path(row['source_image_path']) / f"{row['image_id']}.png"
            new_id   = f"{split_name}_{idx+1:05d}"
            dst_path = out_root / split_name / 'images' / f"{new_id}.png"

            # Copy image
            shutil.copy2(src_path, dst_path)

            # Build new row (drop source tracking columns)
            new_row = row.drop(['source_split', 'source_image_path']).to_dict()
            new_row['image_id'] = new_id
            new_row['split']    = split_name
            new_rows.append(new_row)

            if (idx + 1) % 1000 == 0:
                print(f'  {idx+1}/{len(df)} images copied...')

        out_df = pd.DataFrame(new_rows)
        out_df.to_csv(out_root / split_name / 'metadata.csv', index=False)
        print(f'  Saved {len(out_df)} rows to {split_name}/metadata.csv')

    # Dataset info
    dataset_info = {
        'seed':              SEED,
        'source_dataset':    str(src_root),
        'total_images':      len(all_df),
        'train_images':      len(train_df),
        'test_images':       len(test_df),
        'counts':            COUNTS,
        'train_per_count':   TRAIN_PER_COUNT,
        'test_per_count':    TEST_PER_COUNT,
        'split_strategy':    'stratified 80/20 per count',
        'purpose':           'Full-range verification — all counts seen during training',
    }
    with open(out_root / 'dataset_info.json', 'w') as f:
        json.dump(dataset_info, f, indent=2)

    print(f'\nDone. Dataset written to: {out_root}')
    print(f'  Train: {TRAIN_PER_COUNT} images x {len(COUNTS)} counts = {len(train_df)}')
    print(f'  Test:  {TEST_PER_COUNT}  images x {len(COUNTS)} counts = {len(test_df)}')


if __name__ == '__main__':
    main()