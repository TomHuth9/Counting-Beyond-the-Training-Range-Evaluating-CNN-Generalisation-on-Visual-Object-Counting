"""
PerplexityCNN — AI-generated architecture (Track C).

Designed by Perplexity AI in response to a prompt describing the counting
task and the extrapolation requirement. Architecture uses a fully convolutional
backbone with global average pooling, motivated by the hypothesis that GAP
produces a count-proportional response that scales with the number of objects.

Input:  (B, 3, 512, 512)
Output: (B, 1) scalar count prediction
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Conv -> BatchNorm -> ReLU"""
    def __init__(self, in_channels, out_channels,
                 kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels,
                              kernel_size=kernel_size, stride=stride,
                              padding=padding, bias=False)
        self.bn  = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class ObjectCounterCNN(nn.Module):
    """
    Fully convolutional backbone with GAP regression head.

    Architecture (512x512 input):
        Block 1: 512 -> 256  (stride-2 downsample)
        Block 2: 256 -> 128  (stride-2 downsample)
        Block 3: 128 ->  64  (stride-2 downsample)
        Block 4:  64 ->  32  (stride-2 downsample)
        GAP: (B, 256, 32, 32) -> (B, 256)
        Head: Linear(256->128) -> ReLU -> Linear(128->1)

    AdaptiveAvgPool2d is resolution-agnostic — works for any input size.
    """

    def __init__(self, dropout_p: float = 0.2):
        super().__init__()

        # Block 1: 512 -> 256
        self.block1 = nn.Sequential(
            ConvBlock(3,  32, stride=1),
            ConvBlock(32, 32, stride=1),
            ConvBlock(32, 64, stride=2),
        )

        # Block 2: 256 -> 128
        self.block2 = nn.Sequential(
            ConvBlock(64,  64,  stride=1),
            ConvBlock(64,  128, stride=2),
        )

        # Block 3: 128 -> 64
        self.block3 = nn.Sequential(
            ConvBlock(128, 128, stride=1),
            ConvBlock(128, 256, stride=2),
        )

        # Block 4: 64 -> 32
        self.block4 = nn.Sequential(
            ConvBlock(256, 256, stride=1),
            ConvBlock(256, 256, stride=2),
        )

        # Global average pooling — resolution-agnostic
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.dropout = nn.Dropout(p=dropout_p)
        self.fc1     = nn.Linear(256, 128)
        self.fc2     = nn.Linear(128, 1)

        nn.init.kaiming_normal_(self.fc1.weight, nonlinearity="relu")
        nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.global_pool(x).view(x.size(0), -1)
        x = self.dropout(x)
        x = F.relu(self.fc1(x), inplace=True)
        return self.fc2(x)   # (B, 1)


if __name__ == "__main__":
    model = ObjectCounterCNN()
    model.eval()
    x = torch.randn(2, 3, 512, 512)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 1), f"Wrong shape: {out.shape}"
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"ObjectCounterCNN: output={tuple(out.shape)}, params={n:,}")
    print("Check passed.")