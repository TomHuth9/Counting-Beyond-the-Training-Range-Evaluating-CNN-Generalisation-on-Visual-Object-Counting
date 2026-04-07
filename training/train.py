"""
Training loop for the neural counting project.

Supports:
    - Regression head (Huber loss)
    - Classification head (CrossEntropy loss)
    - Dual head (regression + classification, weighted sum)

Typical usage:
    python training/train.py --config experiments/configs/baseline_cnn.yaml
"""

import os
import sys
import json
import time
import argparse
from typing import Dict, Optional

import yaml
import torch
import torch.nn as nn
from torch.optim import Adam, SGD
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training.dataset  import get_dataloaders
from training.evaluate import Evaluator, evaluate_loader, constant_baseline


# Loss functions

class RegressionLoss(nn.Module):
    """Huber loss — L2 for small errors, L1 for large errors."""
    def __init__(self, delta: float = 1.0):
        super().__init__()
        self.loss = nn.HuberLoss(delta=delta)

    def forward(self, predictions: torch.Tensor,
                targets: torch.Tensor) -> torch.Tensor:
        return self.loss(predictions.squeeze(1), targets)


class ClassificationLoss(nn.Module):
    """Cross-entropy loss. count_int targets are 0-indexed (count 1 -> class 0)."""
    def __init__(self):
        super().__init__()
        self.loss = nn.CrossEntropyLoss()

    def forward(self, logits: torch.Tensor,
                targets: torch.Tensor) -> torch.Tensor:
        return self.loss(logits, targets)


class DualHeadLoss(nn.Module):
    """Weighted sum of regression and classification losses."""
    def __init__(self,
                 regression_weight:     float = 1.0,
                 classification_weight: float = 0.5):
        super().__init__()
        self.reg_loss   = RegressionLoss()
        self.cls_loss   = ClassificationLoss()
        self.reg_weight = regression_weight
        self.cls_weight = classification_weight

    def forward(self, reg_pred, cls_logits,
                reg_target, cls_target) -> torch.Tensor:
        return (self.reg_weight * self.reg_loss(reg_pred, reg_target) +
                self.cls_weight * self.cls_loss(cls_logits, cls_target))


# Training utilities

def get_device() -> torch.device:
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"  Using GPU: {torch.cuda.get_device_name(0)}")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("  Using Apple MPS")
    else:
        device = torch.device("cpu")
        print("  Using CPU  (training will be slow)")
    return device


def get_optimizer(model: nn.Module, config: Dict):
    name = config.get("optimizer", "adam").lower()
    lr   = config.get("lr", 1e-3)
    wd   = config.get("weight_decay", 1e-4)
    if name == "adam":
        return Adam(model.parameters(), lr=lr, weight_decay=wd)
    elif name == "sgd":
        return SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    else:
        raise ValueError(f"Unknown optimizer: {name}")


def get_scheduler(optimizer, config: Dict, n_epochs: int):
    name = config.get("scheduler", "cosine").lower()
    if name == "cosine":
        return CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=1e-6)
    elif name == "step":
        return StepLR(optimizer,
                      step_size=config.get("scheduler_step_size", n_epochs // 3),
                      gamma=0.5)
    elif name == "none":
        return None
    else:
        raise ValueError(f"Unknown scheduler: {name}")


def save_checkpoint(model, optimizer, epoch, metrics, config, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "epoch":           epoch,
        "model_state":     model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "metrics":         metrics,
        "config":          config,
    }, path)


def load_checkpoint(path: str, model: nn.Module, optimizer=None):
    checkpoint = torch.load(path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state"])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
    print(f"  Loaded checkpoint from epoch {checkpoint['epoch']}: {path}")
    return checkpoint


# One epoch of training

def train_one_epoch(model, loader, optimizer, loss_mode,
                    device, epoch) -> Dict:
    model.train()
    evaluator = Evaluator()

    if loss_mode == "regression":
        criterion = RegressionLoss().to(device)
    elif loss_mode == "classification":
        criterion = ClassificationLoss().to(device)
    elif loss_mode == "dual":
        criterion = DualHeadLoss().to(device)
    else:
        raise ValueError(f"Unknown loss_mode: {loss_mode}")

    total_loss = 0.0
    n_batches  = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch:03d} [train]", leave=False)
    for batch in pbar:
        images     = batch["image"].to(device)
        reg_target = batch["count_float"].to(device)
        cls_target = batch["count_int"].to(device)

        optimizer.zero_grad()
        output = model(images)

        if loss_mode == "regression":
            loss  = criterion(output, reg_target)
            preds = output.squeeze(1).detach().clamp(1.0, 30.0)

        elif loss_mode == "classification":
            loss  = criterion(output, cls_target)
            preds = (output.argmax(dim=1) + 1).float().detach()

        elif loss_mode == "dual":
            reg_out, cls_logits = output
            loss  = criterion(reg_out, cls_logits, reg_target, cls_target)
            preds = reg_out.squeeze(1).detach().clamp(1.0, 30.0)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        n_batches  += 1
        evaluator.update(preds, batch)
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    metrics         = evaluator.compute()
    metrics["loss"] = total_loss / max(n_batches, 1)

    # Drop raw prediction lists from training metrics to keep history.json
    # a manageable size — per-count stats are sufficient for analysis.
    # Full per-image predictions are retained in eval splits only.
    metrics.pop("all_preds",     None)
    metrics.pop("all_targets",   None)
    metrics.pop("all_image_ids", None)
    metrics.pop("all_errors",    None)

    return metrics


# Main training function

def train(config: Dict) -> Dict:
    print(f"\n{'='*60}")
    print(f"  Experiment: {config.get('experiment_name', 'unnamed')}")
    print(f"{'='*60}\n")

    device = get_device()

    print("Loading datasets...")
    loaders = get_dataloaders(
        dataset_root=config.get("dataset_root", "data/dataset"),
        batch_size=config.get("batch_size", 32),
        num_workers=config.get("num_workers", 0),
        pin_memory=(device.type == "cuda"),
    )
    train_loader = loaders["train"]

    # Model
    import importlib
    module     = importlib.import_module(config.get("model_module", "models.baseline_cnn"))
    ModelClass = getattr(module, config.get("model_class", "BaselineCNN"))
    model      = ModelClass(**config.get("model_kwargs", {})).to(device)
    print(f"\nModel: {config.get('model_class')}")
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable parameters: {n_params:,}\n")

    optimizer = get_optimizer(model, config)
    n_epochs  = config.get("epochs", 60)
    scheduler = get_scheduler(optimizer, config, n_epochs)
    loss_mode = config.get("loss_mode", "regression")
    print(f"Loss mode: {loss_mode}")

    results_dir = config.get("results_dir", "experiments/results")
    exp_name    = config.get("experiment_name", "unnamed")
    exp_dir     = os.path.join(results_dir, exp_name)
    os.makedirs(exp_dir, exist_ok=True)

    with open(os.path.join(exp_dir, "config.yaml"), "w") as f:
        yaml.dump(config, f)

    # Constant baseline
    flat_counts = [c for batch in train_loader
                   for c in batch["count_float"].tolist()]
    train_mean  = sum(flat_counts) / len(flat_counts)
    print(f"\nTraining set mean count: {train_mean:.2f}")
    print("Constant baseline (for reference):")
    for split_name, loader in loaders.items():
        constant_baseline(loader, train_mean, split_name=split_name)

    # Resume from checkpoint if requested
    start_epoch  = 1
    history      = []
    best_val_mae = float("inf")
    best_epoch   = -1

    if config.get("_resume", False):
        ckpt_path = os.path.join(exp_dir, "latest_model.pt")
        if os.path.exists(ckpt_path):
            checkpoint = load_checkpoint(ckpt_path, model, optimizer)
            start_epoch  = checkpoint["epoch"] + 1
            best_val_mae = checkpoint["metrics"].get(
                "interpolation", {}
            ).get("mae", float("inf"))
            best_epoch   = checkpoint["epoch"]
            # Reload history from disk
            history_path_existing = os.path.join(exp_dir, "history.json")
            if os.path.exists(history_path_existing):
                with open(history_path_existing) as f:
                    history = json.load(f)
            # Fast-forward scheduler to correct state
            if scheduler is not None:
                for _ in range(checkpoint["epoch"]):
                    scheduler.step()
            print(f"\nResuming from epoch {start_epoch} "
                  f"(best interp MAE so far: {best_val_mae:.4f})\n")
        else:
            print(f"\nNo checkpoint found at {ckpt_path} — starting from scratch.\n")

    print(f"\nStarting training for {n_epochs} epochs...\n")
    start_time = time.time()

    for epoch in range(start_epoch, n_epochs + 1):
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, loss_mode, device, epoch
        )

        epoch_results = {"epoch": epoch, "train": train_metrics}
        for split_name, loader in loaders.items():
            if split_name == "train":
                continue
            split_results = evaluate_loader(
                model, loader, device,
                split_name=split_name,
                use_regression_head=(loss_mode != "classification"),
            )
            # Store full per-image predictions for eval splits
            # so post-hoc distributional analysis is possible
            epoch_results[split_name] = split_results

        val_mae = epoch_results.get(
            "interpolation", epoch_results["train"]
        )["mae"]

        if scheduler is not None:
            scheduler.step()

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_epoch   = epoch
            save_checkpoint(
                model, optimizer, epoch, epoch_results, config,
                path=os.path.join(exp_dir, "best_model.pt"),
            )

        save_checkpoint(
            model, optimizer, epoch, epoch_results, config,
            path=os.path.join(exp_dir, "latest_model.pt"),
        )

        history.append(epoch_results)

        interp_mae = epoch_results.get("interpolation", {}).get("mae", float("nan"))
        extrap_mae = epoch_results.get("extrapolation", {}).get("mae", float("nan"))
        elapsed    = time.time() - start_time
        print(
            f"Epoch {epoch:03d}/{n_epochs}  "
            f"loss={train_metrics['loss']:.4f}  "
            f"train_mae={train_metrics['mae']:.4f}  "
            f"interp_mae={interp_mae:.4f}  "
            f"extrap_mae={extrap_mae:.4f}  "
            f"[{elapsed:.0f}s]"
        )

    # Save history — strip per-image lists from eval splits to keep file size
    # manageable. Per-count distributional stats are preserved.
    def make_serialisable(obj):
        if isinstance(obj, dict):
            return {str(k): make_serialisable(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [make_serialisable(i) for i in obj]
        if isinstance(obj, float) and (
            obj != obj or obj in (float("inf"), float("-inf"))
        ):
            return str(obj)
        return obj

    def strip_raw_lists(epoch_entry):
        """Remove all_preds/all_targets/all_errors from eval splits in history."""
        cleaned = {}
        for key, val in epoch_entry.items():
            if isinstance(val, dict):
                val = {k: v for k, v in val.items()
                       if k not in ("all_preds", "all_targets",
                                    "all_image_ids", "all_errors")}
            cleaned[key] = val
        return cleaned

    history_clean = [strip_raw_lists(e) for e in history]
    history_path  = os.path.join(exp_dir, "history.json")
    with open(history_path, "w") as f:
        json.dump(make_serialisable(history_clean), f, indent=2)

    # Save best-epoch full predictions separately for post-hoc analysis
    best_entry = next(e for e in history if e["epoch"] == best_epoch)
    preds_path = os.path.join(exp_dir, "best_epoch_predictions.json")
    with open(preds_path, "w") as f:
        json.dump(make_serialisable(best_entry), f, indent=2)

    print(f"\nTraining complete.")
    print(f"  Best epoch           : {best_epoch}")
    print(f"  Best interp MAE      : {best_val_mae:.4f}")
    print(f"  Results saved to     : {exp_dir}")
    print(f"  Full predictions at  : {preds_path}")

    return history


# CLI entry point

def parse_args():
    parser = argparse.ArgumentParser(description="Train a counting model")
    parser.add_argument("--config",   type=str, required=True)
    parser.add_argument("--resume",   action="store_true",
                        help="Resume training from latest_model.pt checkpoint")
    parser.add_argument("--override", nargs="*", default=[])
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    with open(args.config) as f:
        config = yaml.safe_load(f)
    for override in args.override:
        key, val = override.split("=", 1)
        for cast in (int, float, str):
            try:
                config[key] = cast(val)
                break
            except ValueError:
                continue
        print(f"  Override: {key} = {config[key]}")
    config["_resume"] = args.resume
    train(config)