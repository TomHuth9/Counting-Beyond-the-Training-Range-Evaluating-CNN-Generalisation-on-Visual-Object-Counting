"""
Training script for full-range verification experiments.

Trains on all counts 1-30 and evaluates on a held-out test set
covering all counts equally. Used to verify each model can count
to 30 when given the full training distribution.

Typical usage:
    python training/full_train.py --config experiments/configs/full_regression.yaml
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
from training.dataset  import CountingDataset, get_eval_transforms, get_train_transforms
from training.evaluate import Evaluator, evaluate_loader
from torch.utils.data import DataLoader


def get_device():
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f'  Using GPU: {torch.cuda.get_device_name(0)}')
    else:
        device = torch.device('cpu')
        print('  Using CPU')
    return device


def get_full_dataloaders(dataset_root, batch_size, num_workers, pin_memory):
    # Load train and test splits from dataset_full.
    loaders = {}
    for split_name, shuffle in [('train', True), ('test', False)]:
        split_dir = os.path.join(dataset_root, split_name)
        transform = get_train_transforms() if shuffle else get_eval_transforms()
        dataset   = CountingDataset(split_dir=split_dir, transform=transform)
        loaders[split_name] = DataLoader(
            dataset, batch_size=batch_size, shuffle=shuffle,
            num_workers=num_workers, pin_memory=pin_memory, drop_last=False,
        )
        print(f'  {split_name:>8}: {dataset}')
    return loaders


def save_checkpoint(model, optimizer, epoch, metrics, config, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        'epoch': epoch, 'model_state': model.state_dict(),
        'optimizer_state': optimizer.state_dict(),
        'metrics': metrics, 'config': config,
    }, path)


def train_one_epoch(model, loader, optimizer, criterion, device, epoch,
                    loss_mode, clamp_max=30.0):
    model.train()
    evaluator  = Evaluator()
    total_loss = 0.0
    n_batches  = 0

    pbar = tqdm(loader, desc=f'Epoch {epoch:03d} [train]', leave=False)
    for batch in pbar:
        images     = batch['image'].to(device)
        reg_target = batch['count_float'].to(device)
        cls_target = batch['count_int'].to(device)

        optimizer.zero_grad()
        output = model(images)

        if loss_mode == 'regression':
            loss  = criterion(output, reg_target)
            preds = output.squeeze(1).detach().clamp(1.0, clamp_max)
        elif loss_mode == 'classification':
            loss  = criterion(output, cls_target)
            preds = (output.argmax(dim=1) + 1).float().detach()
        elif loss_mode == 'dual':
            reg_out, cls_logits = output
            loss  = criterion(reg_out, cls_logits, reg_target, cls_target)
            preds = reg_out.squeeze(1).detach().clamp(1.0, clamp_max)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        n_batches  += 1
        evaluator.update(preds, batch)
        pbar.set_postfix(loss=f'{loss.item():.4f}')

    metrics         = evaluator.compute()
    metrics['loss'] = total_loss / max(n_batches, 1)
    metrics.pop('all_preds', None); metrics.pop('all_targets', None)
    metrics.pop('all_image_ids', None); metrics.pop('all_errors', None)
    return metrics


def train(config):
    print(f"\n{'='*60}")
    print(f"  Experiment: {config.get('experiment_name', 'unnamed')}")
    print(f"{'='*60}\n")

    device = get_device()

    print('Loading datasets...')
    loaders = get_full_dataloaders(
        dataset_root=config.get('dataset_root', 'data/dataset_full'),
        batch_size=config.get('batch_size', 32),
        num_workers=config.get('num_workers', 0),
        pin_memory=(device.type == 'cuda'),
    )

    import importlib
    module     = importlib.import_module(config.get('model_module', 'models.baseline_cnn'))
    ModelClass = getattr(module, config.get('model_class', 'BaselineCNN'))
    model      = ModelClass(**config.get('model_kwargs', {})).to(device)
    print(f'\nModel: {config.get("model_class")}')
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'  Parameters: {n_params:,}')

    optimizer  = Adam(model.parameters(), lr=config.get('lr', 1e-3),
                      weight_decay=config.get('weight_decay', 1e-4))
    n_epochs   = config.get('epochs', 60)
    scheduler  = CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=1e-6)
    loss_mode  = config.get('loss_mode', 'regression')

    # Import loss functions from train.py
    from training.train import RegressionLoss, ClassificationLoss, DualHeadLoss
    if loss_mode == 'regression':
        criterion = RegressionLoss().to(device)
    elif loss_mode == 'classification':
        criterion = ClassificationLoss().to(device)
    elif loss_mode == 'dual':
        criterion = DualHeadLoss().to(device)

    results_dir = config.get('results_dir', 'experiments/results')
    exp_dir     = os.path.join(results_dir, config.get('experiment_name', 'unnamed'))
    os.makedirs(exp_dir, exist_ok=True)
    with open(os.path.join(exp_dir, 'config.yaml'), 'w') as f:
        yaml.dump(config, f)

    history      = []
    best_val_mae = float('inf')
    best_epoch   = -1
    start_time   = time.time()

    print(f'\nStarting training for {n_epochs} epochs...\n')

    for epoch in range(1, n_epochs + 1):
        train_metrics = train_one_epoch(
            model, loaders['train'], optimizer, criterion,
            device, epoch, loss_mode
        )
        test_results = evaluate_loader(
            model, loaders['test'], device,
            split_name='test',
            use_regression_head=(loss_mode != 'classification'),
        )
        scheduler.step()

        val_mae = test_results['mae']
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_epoch   = epoch
            save_checkpoint(model, optimizer, epoch,
                            {'train': train_metrics, 'test': test_results},
                            config, os.path.join(exp_dir, 'best_model.pt'))
        save_checkpoint(model, optimizer, epoch,
                        {'train': train_metrics, 'test': test_results},
                        config, os.path.join(exp_dir, 'latest_model.pt'))

        epoch_entry = {'epoch': epoch, 'train': train_metrics, 'test': test_results}
        history.append(epoch_entry)

        elapsed = time.time() - start_time
        print(f'Epoch {epoch:03d}/{n_epochs}  '
              f'loss={train_metrics["loss"]:.4f}  '
              f'train_mae={train_metrics["mae"]:.4f}  '
              f'test_mae={val_mae:.4f}  '
              f'test_acc={test_results["accuracy_pct"]:.1f}%  '
              f'[{elapsed:.0f}s]')

    def make_serialisable(obj):
        if isinstance(obj, dict):
            return {str(k): make_serialisable(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [make_serialisable(i) for i in obj]
        if isinstance(obj, float) and (obj != obj or obj in (float('inf'), float('-inf'))):
            return str(obj)
        return obj

    def strip_raw(entry):
        cleaned = {}
        for key, val in entry.items():
            if isinstance(val, dict):
                val = {k: v for k, v in val.items()
                       if k not in ('all_preds', 'all_targets', 'all_image_ids', 'all_errors')}
            cleaned[key] = val
        return cleaned

    with open(os.path.join(exp_dir, 'history.json'), 'w') as f:
        json.dump(make_serialisable([strip_raw(e) for e in history]), f, indent=2)

    print(f'\nDone. Best epoch: {best_epoch}, best test MAE: {best_val_mae:.4f}')
    return history


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--override', nargs='*', default=[])
    args = parser.parse_args()
    with open(args.config) as f:
        config = yaml.safe_load(f)
    for ov in args.override:
        k, v = ov.split('=', 1)
        for cast in (int, float, str):
            try: config[k] = cast(v); break
            except ValueError: continue
    train(config)