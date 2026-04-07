# Counting Beyond the Training Range

**BSc Dissertation - University of Glasgow, 2026**
**Author:** Tom Huth
**Supervisor:** Dr J. Paul Siebert

---

## What is this?

This is the code repository for my Level 4 Honours dissertation:
_"Counting Beyond the Training Range: Evaluating CNN Generalisation on Visual Object Counting"_.

The project investigates whether convolutional neural networks (CNNs) can extrapolate visual object counts beyond the range they were trained on - and which architectural and training choices determine whether they can.

---

## Motivation

Standard counting benchmarks evaluate models on the same count distribution they were trained on. A model that achieves low test error might have learned a general counting function, or it might have learned a bounded lookup table that will fail silently when counts exceed the training ceiling. Existing benchmarks never ask which of these is true.

This project asks that question directly. It constructs a synthetic dataset with a controlled extrapolation split, then compares several architectures and loss functions to determine what actually drives generalisation beyond the training range.

---

## What was found

- **The counting formulation matters more than the architecture or pretraining.** A density map U-Net trained from scratch (extrap MAE 0.270, slope +0.013/count) outperforms a pretrained ResNet-18 (extrap MAE 0.342) on extrapolation, despite having fewer parameters and no ImageNet features.
- **Cross-entropy classification cannot extrapolate by construction.** Output neurons for unseen counts receive no gradient signal during training, so the model predicts the training ceiling for every extrapolation image (slope exactly +1.0). This is a structural failure, not a convergence one - full-range verification confirms all architectures are representationally capable of the task.
- **Regression models degrade gracefully.** Degradation slopes range from +0.013 (DensityUNet) to +0.101 (BaselineCNN regression).
- **The model hierarchy is robust.** Three alternative interpolation gap structures (alternating, block, random) preserve the DensityUNet > ResNet-18 > PerplexityCNN ordering.
- **Grid size has a non-monotonic effect.** The 4×4 SubitizingCNN grid outperforms both coarser and finer alternatives; the 5×5 grid is anomalously poor due to feature map misalignment.

---

## Reproducing the results

### Requirements

- Python 3.10+
- PyTorch 2.0+ with CUDA support
- `torchvision`, `Pillow`, `pandas`, `numpy`, `scipy`, `tqdm`, `pyyaml`, `matplotlib`

```bash
pip install torch torchvision pillow pandas numpy scipy tqdm pyyaml matplotlib
```

### Step 1 - Generate the dataset

```bash
python data/generate_dataset.py
```

This creates `data/dataset/` with `train/`, `interpolation/`, and `extrapolation/` subdirectories. Uses a fixed seed (`SEED = 123`) so output is fully deterministic. Total: 21,000 images at 512×512.

### Step 2 - Train the models

All non-density models:

```bash
python training/train.py --config experiments/configs/<config_file.yaml>
```

DensityUNet:

```bash
python training/train_density.py \
    --config experiments/configs/track_a_density_unet.yaml
```

Training resumes from the last checkpoint with `--resume`. Individual hyperparameters can be overridden:

```bash
python training/train.py --config experiments/configs/track_a_regression.yaml \
    --override epochs=30 lr=0.0005
```

| Model                        | Script                      | Config                        |
| ---------------------------- | --------------------------- | ----------------------------- |
| BaselineCNN (regression)     | `training/train.py`         | `track_a_regression.yaml`     |
| BaselineCNN (classification) | `training/train.py`         | `track_a_classification.yaml` |
| BaselineCNN (dual-head)      | `training/train.py`         | `track_a_dual.yaml`           |
| SubitizingCNN 3×3            | `training/train.py`         | `track_a_subitizing_3x3.yaml` |
| SubitizingCNN 4×4            | `training/train.py`         | `track_a_subitizing_4x4.yaml` |
| SubitizingCNN 5×5            | `training/train.py`         | `track_a_subitizing_5x5.yaml` |
| SubitizingCNN 6×6            | `training/train.py`         | `track_a_subitizing_6x6.yaml` |
| SubitizingCNN 7×7            | `training/train.py`         | `track_a_subitizing_7x7.yaml` |
| DensityUNet                  | `training/train_density.py` | `track_a_density_unet.yaml`   |
| ResNet-18                    | `training/train.py`         | `track_b_resnet18.yaml`       |
| PerplexityCNN                | `training/train.py`         | `track_c_perplexity.yaml`     |

Each run saves to `experiments/results/<experiment_name>/`, containing `history.json`, `best_model.pt`, `latest_model.pt`, and `config.yaml`.

### Step 3 - Generate figures

```bash
python generate_all_figures.py
```

For the Grad-CAM panel, edit `MODEL_PATHS` in `generate_gradcam.py` to point at the correct `best_model.pt` files, then:

```bash
python generate_all_figures.py --gradcam
```

---
