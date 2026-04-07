"""
Training script for density map counting model.

Uses DensityUNet to regress per-pixel density maps from 512x512 images.
The predicted count is the sum of all pixel values in the output map.

Loss function: combined density map MSE + count MSE
    - Density maps are scaled by DENSITY_SCALE to make pixel values
      numerically meaningful for MSE (raw values are ~0.001, too small)
    - Count loss directly supervises the scalar sum, preventing collapse
    - Lambda controls the weight of the count loss term

Typical usage:
    python training/train_density.py --config experiments/configs/track_a_density_unet.yaml
"""

import os
import sys
import json
import time
import argparse
from typing import Dict

import yaml
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training.density_dataset import get_density_dataloaders
from training.evaluate import Evaluator

# Scale factor for density maps — makes pixel-level MSE numerically stable. Raw Gaussian peaks are ~0.0016, so MSE ~ 1e-8 which causes loss=0.0000. Scaling by 100 brings values to ~0.16 and MSE to a meaningful range.
DENSITY_SCALE = 100.0


class DensityLoss(nn.Module):
    # Combined density map MSE + count MSE loss.
    def __init__(self, lambda_count: float = 1.0):
        super().__init__()
        self.mse          = nn.MSELoss()
        self.lambda_count = lambda_count

    def forward(self,
                pred_map:    torch.Tensor,   # [B, 1, H, W]
                target_map:  torch.Tensor,   # [B, 1, H, W]
                true_counts: torch.Tensor,   # [B]
                ) -> torch.Tensor:
        # Pixel-level density map loss (scaled)
        map_loss = self.mse(pred_map   * DENSITY_SCALE,
                            target_map * DENSITY_SCALE)

        # Count loss
        pred_counts = pred_map.sum(dim=[1, 2, 3])   # [B]
        count_loss  = self.mse(pred_counts, true_counts)

        return map_loss + self.lambda_count * count_loss


def get_device() -> torch.device:
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f'  Using GPU: {torch.cuda.get_device_name(0)}')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
        print('  Using Apple MPS')
    else:
        device = torch.device('cpu')
        print('  Using CPU (training will be slow)')
    return device


def save_checkpoint(model, optimizer, epoch, metrics, config, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        'epoch':           epoch,
        'model_state':     model.state_dict(),
        'optimizer_state': optimizer.state_dict(),
        'metrics':         metrics,
        'config':          config,
    }, path)


def train_one_epoch(model, loader, optimizer, criterion,
                    device, epoch) -> Dict:
    model.train()
    evaluator  = Evaluator()
    total_loss = 0.0
    n_batches  = 0

    pbar = tqdm(loader, desc=f'Epoch {epoch:03d} [train]', leave=False)
    for batch in pbar:
        images      = batch['image'].to(device)
        target_maps = batch['density_map'].to(device)   
        true_counts = batch['count_float'].to(device)    

        optimizer.zero_grad()
        pred_maps = model(images)                       
        loss      = criterion(pred_maps, target_maps, true_counts)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        # Predicted count = sum of density map pixels, clamped to valid range
        pred_counts = pred_maps.sum(dim=[1, 2, 3]).detach()
        pred_counts = pred_counts.clamp(min=1.0, max=30.0)

        total_loss += loss.item()
        n_batches  += 1
        evaluator.update(pred_counts, batch)
        pbar.set_postfix(loss=f'{loss.item():.4f}')

    metrics         = evaluator.compute()
    metrics['loss'] = total_loss / max(n_batches, 1)
    metrics.pop('all_preds',     None)
    metrics.pop('all_targets',   None)
    metrics.pop('all_image_ids', None)
    metrics.pop('all_errors',    None)
    return metrics


def evaluate_density_loader(model, loader, device, split_name='') -> Dict:
    model.eval()
    evaluator = Evaluator()

    with torch.no_grad():
        for batch in loader:
            images      = batch['image'].to(device)
            pred_maps   = model(images)
            pred_counts = pred_maps.sum(dim=[1, 2, 3])
            pred_counts = pred_counts.clamp(min=1.0, max=30.0)
            evaluator.update(pred_counts, batch)

    results = evaluator.compute()
    evaluator.print_results(results, split_name=split_name)
    return results


def train(config: Dict) -> Dict:
    print(f"\n{'='*60}")
    print(f"  Experiment: {config.get('experiment_name', 'unnamed')}")
    print(f"{'='*60}\n")

    device = get_device()

    print('Loading datasets...')
    loaders = get_density_dataloaders(
        dataset_root=config.get('dataset_root', 'data/dataset'),
        batch_size=config.get('batch_size', 8),
        num_workers=config.get('num_workers', 0),
        pin_memory=(device.type == 'cuda'),
    )
    train_loader = loaders['train']

    # Model
    import importlib
    module     = importlib.import_module(config.get('model_module', 'models.density_unet'))
    ModelClass = getattr(module, config.get('model_class', 'DensityUNet'))
    model      = ModelClass(**config.get('model_kwargs', {})).to(device)
    print(f'\nModel: {model}')

    optimizer = Adam(model.parameters(),
                     lr=config.get('lr', 1e-4),
                     weight_decay=config.get('weight_decay', 1e-4))
    n_epochs  = config.get('epochs', 60)
    scheduler = CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=1e-6)

    # Combined loss: density map MSE + count MSE
    lambda_count = config.get('lambda_count', 1.0)
    criterion    = DensityLoss(lambda_count=lambda_count)
    print(f'Loss: DensityLoss(lambda_count={lambda_count}, density_scale={DENSITY_SCALE})')

    results_dir = config.get('results_dir', 'experiments/results')
    exp_name    = config.get('experiment_name', 'unnamed')
    exp_dir     = os.path.join(results_dir, exp_name)
    os.makedirs(exp_dir, exist_ok=True)

    with open(os.path.join(exp_dir, 'config.yaml'), 'w') as f:
        yaml.dump(config, f)

    history      = []
    best_val_mae = float('inf')
    best_epoch   = -1

    print(f'\nStarting training for {n_epochs} epochs...\n')
    start_time = time.time()

    for epoch in range(1, n_epochs + 1):
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, criterion, device, epoch
        )

        epoch_results = {'epoch': epoch, 'train': train_metrics}
        for split_name, loader in loaders.items():
            if split_name == 'train':
                continue
            split_results = evaluate_density_loader(
                model, loader, device, split_name=split_name
            )
            epoch_results[split_name] = split_results

        val_mae = epoch_results.get(
            'interpolation', epoch_results.get('test', epoch_results['train'])
        )['mae']

        scheduler.step()

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_epoch   = epoch
            save_checkpoint(
                model, optimizer, epoch, epoch_results, config,
                path=os.path.join(exp_dir, 'best_model.pt'),
            )

        save_checkpoint(
            model, optimizer, epoch, epoch_results, config,
            path=os.path.join(exp_dir, 'latest_model.pt'),
        )

        history.append(epoch_results)

        interp_mae = epoch_results.get('interpolation', epoch_results.get('test', {})).get('mae', float('nan'))
        extrap_mae = epoch_results.get('extrapolation', {}).get('mae', float('nan'))
        elapsed    = time.time() - start_time
        print(
            f'Epoch {epoch:03d}/{n_epochs}  '
            f'loss={train_metrics["loss"]:.4f}  '
            f'train_mae={train_metrics["mae"]:.4f}  '
            f'interp_mae={interp_mae:.4f}  '
            f'extrap_mae={extrap_mae:.4f}  '
            f'[{elapsed:.0f}s]'
        )

    def make_serialisable(obj):
        if isinstance(obj, dict):
            return {str(k): make_serialisable(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [make_serialisable(i) for i in obj]
        if isinstance(obj, float) and (
            obj != obj or obj in (float('inf'), float('-inf'))
        ):
            return str(obj)
        return obj

    def strip_raw_lists(entry):
        cleaned = {}
        for key, val in entry.items():
            if isinstance(val, dict):
                val = {k: v for k, v in val.items()
                       if k not in ('all_preds', 'all_targets',
                                    'all_image_ids', 'all_errors')}
            cleaned[key] = val
        return cleaned

    history_clean = [strip_raw_lists(e) for e in history]
    with open(os.path.join(exp_dir, 'history.json'), 'w') as f:
        json.dump(make_serialisable(history_clean), f, indent=2)

    best_entry = next(e for e in history if e['epoch'] == best_epoch)
    with open(os.path.join(exp_dir, 'best_epoch_predictions.json'), 'w') as f:
        json.dump(make_serialisable(best_entry), f, indent=2)

    print(f'\nTraining complete.')
    print(f'  Best epoch      : {best_epoch}')
    print(f'  Best interp MAE : {best_val_mae:.4f}')
    print(f'  Results saved to: {exp_dir}')
    return history


def parse_args():
    parser = argparse.ArgumentParser(description='Train density map counting model')
    parser.add_argument('--config',   type=str, required=True)
    parser.add_argument('--override', nargs='*', default=[])
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    with open(args.config) as f:
        config = yaml.safe_load(f)
    for override in args.override:
        key, val = override.split('=', 1)
        for cast in (int, float, str):
            try:
                config[key] = cast(val)
                break
            except ValueError:
                continue
        print(f'  Override: {key} = {config[key]}')
    train(config)