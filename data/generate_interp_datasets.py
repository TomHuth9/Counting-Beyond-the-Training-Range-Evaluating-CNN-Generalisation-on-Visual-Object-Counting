"""
Interpolation variation experiment dataset generator.

Creates three dataset variants from the existing dataset images, testing different training count distributions.

Experiment A - Alternating:
    Train:         1,3,5,7,9,11,13,15,17,19,21  (odd counts)
    Interpolation: 2,4,6,8,10,12,14,16,18,20     (even counts)
    Extrapolation: 22-30

Experiment B - Block (3-in 3-out):
    Train:         1-3, 7-9, 13-15, 19-21
    Interpolation: 4-6, 10-12, 16-18
    Extrapolation: 22-30

Experiment C - Random scattered (seed=42, 12 of 21):
    Train:         [1,2,3,4,8,9,11,12,13,17,18,21]
    Interpolation: [5,6,7,10,14,15,16,19,20]
    Extrapolation: 22-30

All variants reuse existing images from data/dataset/ - no new images are generated.
"""

import os
import json
import shutil
import random
import pandas as pd
from pathlib import Path

SEED = 42
random.seed(SEED)

# Experiment definitions
EXPERIMENTS = {
    'interp_alternating': {
        'train':         list(range(1, 22, 2)),        
        'interpolation': list(range(2, 22, 2)),       
        'extrapolation': list(range(22, 31)),
    },
    'interp_block': {
        'train':         [1,2,3, 7,8,9, 13,14,15, 19,20,21],
        'interpolation': [4,5,6, 10,11,12, 16,17,18],
        'extrapolation': list(range(22, 31)),
    },
    'interp_random': {
        'train':         sorted(random.sample(range(1, 22), 12)),
        'interpolation': None,  # computed below
        'extrapolation': list(range(22, 31)),
    },
}
# Fill random interpolation
train_r = EXPERIMENTS['interp_random']['train']
EXPERIMENTS['interp_random']['interpolation'] = sorted(
    set(range(1, 22)) - set(train_r)
)

def main():
    script_dir = Path(os.path.dirname(os.path.abspath(__file__)))
    src_root   = script_dir / 'dataset'

    # Load all source metadata
    print('Loading source metadata...')
    src_dfs = {}
    for split in ['train', 'interpolation', 'extrapolation']:
        csv = src_root / split / 'metadata.csv'
        assert csv.exists(), f'Missing: {csv}'
        df = pd.read_csv(csv, low_memory=False)
        df['_src_split'] = split
        src_dfs[split]   = df
    all_df = pd.concat(src_dfs.values(), ignore_index=True)
    print(f'  Total source images: {len(all_df)}')

    for exp_name, splits in EXPERIMENTS.items():
        out_root = script_dir / exp_name
        print(f'\nGenerating {exp_name}...')
        print(f'  Train ({len(splits["train"])}):         {splits["train"]}')
        print(f'  Interpolation ({len(splits["interpolation"])}):  {splits["interpolation"]}')
        print(f'  Extrapolation ({len(splits["extrapolation"])}):  {splits["extrapolation"]}')

        for split_name, count_list in splits.items():
            img_dir = out_root / split_name / 'images'
            img_dir.mkdir(parents=True, exist_ok=True)

            rows     = []
            new_idx  = 1
            for count in count_list:
                subset = all_df[all_df['count'] == count]
                assert len(subset) == 700, \
                    f'Expected 700 images for count {count}, got {len(subset)}'

                for _, row in subset.iterrows():
                    src_path = (src_root / row['_src_split'] / 'images'
                                / f"{row['image_id']}.png")
                    new_id   = f"{split_name}_{new_idx:05d}"
                    dst_path = img_dir / f"{new_id}.png"
                    shutil.copy2(src_path, dst_path)

                    new_row = row.drop('_src_split').to_dict()
                    new_row['image_id'] = new_id
                    new_row['split']    = split_name
                    rows.append(new_row)
                    new_idx += 1

                print(f'    [{split_name}] count={count}: 700 images copied')

            df_out = pd.DataFrame(rows)
            df_out.to_csv(out_root / split_name / 'metadata.csv', index=False)
            print(f'    Saved {len(df_out)} rows')

        # Dataset info
        info = {
            'experiment':    exp_name,
            'seed':          SEED,
            'train_counts':         splits['train'],
            'interpolation_counts': splits['interpolation'],
            'extrapolation_counts': splits['extrapolation'],
        }
        with open(out_root / 'dataset_info.json', 'w') as f:
            json.dump(info, f, indent=2)

    print('\nAll experiments generated.')
    for exp_name in EXPERIMENTS:
        script_dir = Path(os.path.dirname(os.path.abspath(__file__)))
        out = script_dir / exp_name
        total = sum(
            len(list((out / s / 'images').glob('*.png')))
            for s in ['train', 'interpolation', 'extrapolation']
        )
        print(f'  {exp_name}: {total} images')

if __name__ == '__main__':
    main()
