"""
Evaluation metrics for the neural counting project.

Core metrics:
    - MAE            : mean absolute error
    - RMSE           : root mean squared error
    - relRMSE        : relative RMSE scaling by (count + 1)
    - Accuracy       : exact accuracy (rounded pred == ground truth)
    - Per-count stats: mean error, std, variance, percentiles, outlier rate

Typical usage:

    from training.evaluate import Evaluator

    evaluator = Evaluator()
    for batch in loader:
        predictions = model(batch["image"])
        evaluator.update(predictions, batch)

    results = evaluator.compute()
    evaluator.print_results(results)
    evaluator.reset()
"""

import math
from collections import defaultdict
from typing import Dict, List, Optional

import torch
import numpy as np
from scipy import stats as scipy_stats


class Evaluator:
    # Accumulates predictions and ground truth across batches, then computes all metrics in one call.

    def __init__(self):
        self.reset()

    def reset(self):
        """Clear all accumulated state. Call between splits."""
        self._preds:     List[float] = []
        self._targets:   List[int]   = []
        self._image_ids: List[str]   = []

    def update(self, predictions: torch.Tensor, batch: Dict):
        # Accumulate one batch of predictions.
        preds   = predictions.detach().cpu().float()
        targets = batch["count_float"].detach().cpu().float()
        self._preds.extend(preds.tolist())
        self._targets.extend(targets.tolist())
        self._image_ids.extend(batch["image_id"])

    def compute(self) -> Dict:
        """
        Compute all metrics from accumulated predictions.

        Returns a dict with keys:
            mae               float   - mean absolute error
            rmse              float   - root mean squared error
            rel_rmse          float   - Chattopadhyay et al. relRMSE
            accuracy          float   - exact accuracy fraction [0,1]
            accuracy_pct      float   - exact accuracy percentage
            error_std         float   - std of signed errors across all samples
            error_mean        float   - mean signed error (bias)
            error_skewness    float   - skewness of error distribution
            error_kurtosis    float   - excess kurtosis of error distribution
            outlier_rate_pct  float   - % predictions with |error| > 3
            n                 int     - total samples
            per_count         dict    - count -> full distributional stats
            all_preds         list    - raw predictions (for plotting)
            all_targets       list    - ground truth counts (for plotting)
            all_image_ids     list    - image ids (for error analysis)
            all_errors        list    - signed errors (for plotting)
        """
        if not self._preds:
            raise RuntimeError("No predictions accumulated. Call update() first.")

        preds   = np.array(self._preds,   dtype=np.float32)
        targets = np.array(self._targets, dtype=np.float32)
        n       = len(preds)

        errors     = preds - targets          # signed errors
        abs_errors = np.abs(errors)

        #  Global metrics
        mae      = float(np.mean(abs_errors))
        rmse     = float(np.sqrt(np.mean(errors ** 2)))
        rel_rmse = float(np.sqrt(np.mean(
            (errors ** 2) / (targets + 1) ** 2
        )))

        # Exact accuracy: rounded prediction must equal ground truth exactly
        rounded_preds   = np.round(preds).astype(int)
        rounded_targets = targets.astype(int)
        accuracy        = float(np.mean(rounded_preds == rounded_targets))

        # Error distribution characterisation
        error_mean     = float(np.mean(errors))
        error_std      = float(np.std(errors))
        error_skewness = float(scipy_stats.skew(errors))
        error_kurtosis = float(scipy_stats.kurtosis(errors))  # excess kurtosis

        # Outlier rate: |error| > 3 counts (meaningful for range 1-30)
        outlier_mask     = abs_errors > 3.0
        outlier_rate_pct = float(np.mean(outlier_mask) * 100)

        #  Per-count distributional breakdown
        per_count = {}
        unique_counts = sorted(set(rounded_targets.tolist()))
        for count in unique_counts:
            mask         = rounded_targets == count
            count_errors = errors[mask]         # signed
            count_abs    = abs_errors[mask]
            count_preds  = preds[mask]
            count_n      = int(np.sum(mask))

            # Percentiles of absolute error
            p25, p50, p75 = np.percentile(count_abs, [25, 50, 75])
            p95, p99      = np.percentile(count_abs, [95, 99])

            per_count[count] = {
                # Central tendency
                "mae":       float(np.mean(count_abs)),
                "rmse":      float(np.sqrt(np.mean(count_errors ** 2))),
                "mean_pred": float(np.mean(count_preds)),
                "bias":      float(np.mean(count_errors)),   # signed mean error

                # Spread
                "std":       float(np.std(count_errors)),
                "variance":  float(np.var(count_errors)),

                # Percentiles of absolute error
                "p25":       float(p25),
                "p50":       float(p50),   # median absolute error
                "p75":       float(p75),
                "p95":       float(p95),
                "p99":       float(p99),

                # Accuracy
                "accuracy":     float(np.mean(
                    np.round(count_preds).astype(int) == count
                )),
                "accuracy_pct": float(np.mean(
                    np.round(count_preds).astype(int) == count
                ) * 100),

                # Outlier rate for this count: |error| > 3
                "outlier_rate_pct": float(
                    np.mean(count_abs > 3.0) * 100
                ),

                # Distribution shape
                "skewness": float(scipy_stats.skew(count_errors))
                            if count_n > 2 else 0.0,
                "kurtosis": float(scipy_stats.kurtosis(count_errors))
                            if count_n > 3 else 0.0,

                "n": count_n,
            }

        return {
            # Global metrics
            "mae":              mae,
            "rmse":             rmse,
            "rel_rmse":         rel_rmse,
            "accuracy":         accuracy,
            "accuracy_pct":     accuracy * 100,
            "error_mean":       error_mean,
            "error_std":        error_std,
            "error_skewness":   error_skewness,
            "error_kurtosis":   error_kurtosis,
            "outlier_rate_pct": outlier_rate_pct,
            "n":                n,

            # Per-count breakdown
            "per_count":        per_count,

            # Raw data for plotting
            "all_preds":        self._preds.copy(),
            "all_targets":      self._targets.copy(),
            "all_image_ids":    self._image_ids.copy(),
            "all_errors":       errors.tolist(),
        }

    def print_results(self, results: Optional[Dict] = None,
                      split_name: str = ""):
        """Pretty-print a results dict. Computes if not provided."""
        if results is None:
            results = self.compute()

        header = f"  Results — {split_name}" if split_name else "  Results"
        print(f"\n{'='*60}")
        print(header)
        print(f"{'='*60}")
        print(f"  Samples          : {results['n']}")
        print(f"  MAE              : {results['mae']:.4f}")
        print(f"  RMSE             : {results['rmse']:.4f}")
        print(f"  relRMSE          : {results['rel_rmse']:.4f}")
        print(f"  Accuracy         : {results['accuracy_pct']:.1f}%")
        print(f"  Error mean (bias): {results['error_mean']:+.4f}")
        print(f"  Error std        : {results['error_std']:.4f}")
        print(f"  Error skewness   : {results['error_skewness']:+.4f}")
        print(f"  Error kurtosis   : {results['error_kurtosis']:+.4f}")
        print(f"  Outlier rate     : {results['outlier_rate_pct']:.1f}%  (|err|>3)")
        print(f"\n  Per-count breakdown:")
        print(f"  {'Count':>6}  {'MAE':>7}  {'Std':>7}  {'Bias':>7}  "
              f"{'p50':>6}  {'p95':>6}  {'p99':>6}  {'Acc%':>6}  "
              f"{'Out%':>5}  {'N':>5}")
        print(f"  {'-'*76}")
        for count, s in sorted(results["per_count"].items()):
            print(f"  {count:>6}  {s['mae']:>7.4f}  {s['std']:>7.4f}  "
                  f"{s['bias']:>+7.4f}  {s['p50']:>6.4f}  "
                  f"{s['p95']:>6.4f}  {s['p99']:>6.4f}  "
                  f"{s['accuracy_pct']:>6.1f}  "
                  f"{s['outlier_rate_pct']:>5.1f}  {s['n']:>5}")
        print()


# Convenience: evaluate a model on a DataLoader in one call

def evaluate_loader(
    model:               torch.nn.Module,
    loader:              torch.utils.data.DataLoader,
    device:              torch.device,
    split_name:          str  = "",
    use_regression_head: bool = True,
) -> Dict:
    """
    Run a full evaluation pass over a DataLoader.

    Returns:
        results dict from Evaluator.compute()
    """
    model.eval()
    evaluator = Evaluator()

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            output = model(images)

            if isinstance(output, tuple):
                reg_output, cls_logits = output
                if use_regression_head:
                    preds = reg_output.squeeze(1).clamp(min=1.0, max=30.0)
                else:
                    class_idx = cls_logits.argmax(dim=1)
                    preds     = (class_idx + 1).float()
            elif use_regression_head:
                preds = output.squeeze(1).clamp(min=1.0, max=30.0)
            else:
                class_idx = output.argmax(dim=1)
                preds     = (class_idx + 1).float()

            evaluator.update(preds, batch)

    results = evaluator.compute()
    evaluator.print_results(results, split_name=split_name)
    return results


# Baseline: constant predictor

def constant_baseline(
    loader:         torch.utils.data.DataLoader,
    constant_value: float,
    split_name:     str = "",
) -> Dict:
    """Evaluate a constant predictor. Useful as a sanity-check floor."""
    evaluator = Evaluator()
    for batch in loader:
        n     = batch["count_float"].shape[0]
        preds = torch.full((n,), constant_value)
        evaluator.update(preds, batch)

    results = evaluator.compute()
    label   = f"{split_name} [constant={constant_value:.2f}]"
    evaluator.print_results(results, split_name=label)
    return results


# Self-test

if __name__ == "__main__":
    print("Testing Evaluator with synthetic predictions...\n")

    evaluator = Evaluator()
    torch.manual_seed(42)
    for batch_idx in range(3):
        n       = 16
        targets = torch.randint(1, 31, (n,)).float()   # counts 1-30
        noise   = torch.randn(n) * 2.0
        preds   = (targets + noise).clamp(1, 30)
        fake_batch = {
            "count_float": targets,
            "image_id":    [f"img_{batch_idx*n + i:04d}" for i in range(n)],
        }
        evaluator.update(preds, fake_batch)

    results = evaluator.compute()
    evaluator.print_results(results, split_name="synthetic test")

    assert "mae"              in results
    assert "accuracy"         in results
    assert "error_std"        in results
    assert "outlier_rate_pct" in results
    assert "all_errors"       in results
    assert results["n"] == 48

    # Check per-count has new fields
    sample_count = next(iter(results["per_count"].values()))
    assert "std"          in sample_count
    assert "p95"          in sample_count
    assert "accuracy_pct" in sample_count
    assert "bias"         in sample_count

    print("All assertions passed.")