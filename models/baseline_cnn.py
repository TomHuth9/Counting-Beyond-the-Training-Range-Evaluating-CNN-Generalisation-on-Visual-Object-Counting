"""
Baseline models for the neural counting project.

    BaselineCNN   - simple CNN trained from scratch (Track A, hand-crafted)
    ResNetCounter - pretrained ResNet backbone with counting head (Track B)

Both support three loss modes:
    "regression"     - single float output, Huber loss
    "classification" - 30-class logits, CrossEntropy loss (counts 1-30)
    "dual"           - returns (reg_output, cls_logits) tuple, DualHeadLoss

Config-driven usage (via train.py):
    model_module: models.baseline_cnn
    model_class:  BaselineCNN       # or ResNetCounter
    model_kwargs:
        num_classes: 30
        loss_mode:   regression
"""

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet18_Weights, ResNet50_Weights


# Counting heads - shared by BaselineCNN and ResNetCounter

class RegressionHead(nn.Module):
    def __init__(self, in_features: int, dropout: float = 0.5):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)  


class ClassificationHead(nn.Module):
    # Maps feature vector to logits over num_classes count categories. 0-indexed: count 1 -> class 0, count 30 -> class 29.
    def __init__(self, in_features: int,
                 num_classes: int = 30,
                 dropout: float = 0.5):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)   # [B, num_classes]


class DualHead(nn.Module):
    # Regression + classification heads sharing a common FC layer.
    def __init__(self, in_features: int,
                 num_classes: int = 30,
                 dropout: float = 0.5):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.reg_branch = nn.Linear(512, 1)
        self.cls_branch = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor):
        shared = self.shared(x)
        return self.reg_branch(shared), self.cls_branch(shared)


def build_head(loss_mode: str, in_features: int,
               num_classes: int, dropout: float) -> nn.Module:
    if loss_mode == "regression":
        return RegressionHead(in_features, dropout)
    elif loss_mode == "classification":
        return ClassificationHead(in_features, num_classes, dropout)
    elif loss_mode == "dual":
        return DualHead(in_features, num_classes, dropout)
    else:
        raise ValueError(f"Unknown loss_mode: '{loss_mode}'")


# Track A: BaselineCNN

class ConvBlock(nn.Module):
    """Conv -> BatchNorm -> ReLU -> MaxPool"""
    def __init__(self, in_ch: int, out_ch: int,
                 kernel: int = 3, pool: bool = True):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel,
                      padding=kernel // 2, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class BaselineCNN(nn.Module):
    """
    Simple CNN trained from scratch. Track A hand-crafted baseline.

    Architecture (512x512 input):
        Input  [B, 3,   512, 512]
        Block1 [B, 32,  256, 256]   Conv + BN + ReLU + MaxPool
        Block2 [B, 64,  128, 128]   Conv + BN + ReLU + MaxPool
        Block3 [B, 128,  64,  64]   Conv + BN + ReLU + MaxPool
        Block4 [B, 256,  32,  32]   Conv + BN + ReLU + MaxPool
        GAP    [B, 256]             Global Average Pooling
        Head   -> regression / classification / dual output
    """

    def __init__(self,
                 num_classes: int = 30,
                 loss_mode:   str = "regression",
                 dropout:     float = 0.5):
        super().__init__()
        self.loss_mode = loss_mode

        self.features = nn.Sequential(
            ConvBlock(3,   32,  pool=True),
            ConvBlock(32,  64,  pool=True),
            ConvBlock(64,  128, pool=True),
            ConvBlock(128, 256, pool=True),
        )
        self.gap  = nn.AdaptiveAvgPool2d(1)
        self.head = build_head(loss_mode, 256, num_classes, dropout)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias,   0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor):
        x = self.features(x)
        x = self.gap(x).flatten(1)
        return self.head(x)

    def __repr__(self) -> str:
        n = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return f"BaselineCNN(loss_mode='{self.loss_mode}', params={n:,})"


# Track B: ResNetCounter

class ResNetCounter(nn.Module):
    """
    Pretrained ResNet backbone with custom counting head.
    Track B comparison - benefits from ImageNet pretraining.
    """

    def __init__(self,
                 backbone:        str   = "resnet18",
                 num_classes:     int   = 30,
                 loss_mode:       str   = "regression",
                 dropout:         float = 0.5,
                 freeze_backbone: bool  = False):
        super().__init__()
        self.loss_mode = loss_mode

        if backbone == "resnet18":
            base        = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
            in_features = 512
        elif backbone == "resnet50":
            base        = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
            in_features = 2048
        else:
            raise ValueError(f"Unknown backbone: '{backbone}'")

        self.backbone = nn.Sequential(*list(base.children())[:-1])

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
            print("  Backbone frozen — training head only.")

        self.head = build_head(loss_mode, in_features, num_classes, dropout)

    def forward(self, x: torch.Tensor):
        x = self.backbone(x).flatten(1)
        return self.head(x)

    def __repr__(self) -> str:
        n = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return f"ResNetCounter(loss_mode='{self.loss_mode}', params={n:,})"


# Self-test

if __name__ == "__main__":
    print("Testing models with 512x512 input...\n")
    B = 2
    x = torch.randn(B, 3, 512, 512)

    for ModelClass, kwargs, label in [
        (BaselineCNN,   {"loss_mode": "regression"},      "BaselineCNN / regression"),
        (BaselineCNN,   {"loss_mode": "classification",
                         "num_classes": 30},              "BaselineCNN / classification"),
        (ResNetCounter, {"backbone": "resnet18",
                         "loss_mode": "regression"},      "ResNet-18 / regression"),
    ]:
        model = ModelClass(**kwargs)
        model.eval()
        with torch.no_grad():
            out = model(x)
        if isinstance(out, tuple):
            print(f"  {label}: reg={tuple(out[0].shape)}, cls={tuple(out[1].shape)}")
        else:
            print(f"  {label}: output={tuple(out.shape)}")

    print("\nAll checks passed.")