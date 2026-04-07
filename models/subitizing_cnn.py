"""
Subitizing CNN — grid-based counting model (Track A).

Divides the image into a grid of cells, predicts a fractional count per cell
using 1x1 convolutions, then sums across cells for the total count.

Two improvements over the original design:
  1. Wider backbone (64->128->256->512 channels) for greater representational
     capacity on the harder 1-30 count range.
  2. Learnable cell attention weighting - a 1x1 conv produces a per-cell
     confidence weight (sigmoid-activated), so the model can down-weight
     noisy edge cells and up-weight reliable central cells.
"""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    # Conv -> BatchNorm -> ReLU -> MaxPool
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


class SubitizingCNN(nn.Module):
    """
    Grid-based counting model - predicts per-cell fractional counts and sums.

    Architecture (512x512 input):
        Input  [B, 3,   512, 512]
        Block1 [B, 64,  256, 256]   Conv + BN + ReLU + MaxPool
        Block2 [B, 128, 128, 128]   Conv + BN + ReLU + MaxPool
        Block3 [B, 256,  64,  64]   Conv + BN + ReLU + MaxPool
        Block4 [B, 512,  32,  32]   Conv + BN + ReLU + MaxPool
        Pool   [B, 512,  G,   G]    AdaptiveAvgPool2d to grid_size G
        Count  [B, 1,    G,   G]    1x1 conv per-cell count predictions
        Attn   [B, 1,    G,   G]    1x1 conv per-cell attention weights (sigmoid)
        Output [B, 1]               sum(count * attention) over all cells

    The attention mechanism allows the model to learn which cells are more
    reliable e.g. central cells tend to have cleaner object boundaries
    than edge cells.
    """

    def __init__(self,
                 grid_size: int   = 5,
                 dropout:   float = 0.3):
        super().__init__()
        self.grid_size = grid_size

        # Wider backbone: 64->128->256->512 channels
        self.features = nn.Sequential(
            ConvBlock(3,   64,  pool=True),   # 512 -> 256
            ConvBlock(64,  128, pool=True),   # 256 -> 128
            ConvBlock(128, 256, pool=True),   # 128 ->  64
            ConvBlock(256, 512, pool=True),   #  64 ->  32
        )

        self.grid_pool = nn.AdaptiveAvgPool2d((grid_size, grid_size))

        # Per-cell count prediction head
        # ELU intermediate (avoids dying units), no activation on output, non-negativity enforced via clamp in forward()
        self.cell_head = nn.Sequential(
            nn.Conv2d(512, 128, kernel_size=1),
            nn.ELU(),
            nn.Dropout2d(p=dropout),
            nn.Conv2d(128, 1, kernel_size=1),
        )

        # Learnable per-cell attention weights
        # Sigmoid output gives weights in (0, 1) per cell. Allows model to down-weight unreliable cells (e.g. edges)
        self.attn_head = nn.Sequential(
            nn.Conv2d(512, 1, kernel_size=1),
            nn.Sigmoid(),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias,   0)

        # Cell head: ELU intermediate, near-zero output init
        nn.init.kaiming_uniform_(self.cell_head[0].weight, mode='fan_in',
                                 nonlinearity='leaky_relu')
        nn.init.constant_(self.cell_head[0].bias, 0)
        nn.init.normal_(self.cell_head[3].weight, mean=0, std=0.01)
        nn.init.constant_(self.cell_head[3].bias, 0.1)

        # Attention head: initialise to near-uniform weights (bias ~0)
        nn.init.normal_(self.attn_head[0].weight, mean=0, std=0.01)
        nn.init.constant_(self.attn_head[0].bias, 0)

    def get_cell_predictions(self, x: torch.Tensor):
        """
        Returns:
            counts  : [B, 1, grid_size, grid_size] — non-negative cell counts
            weights : [B, 1, grid_size, grid_size] — attention weights in (0,1)
        """
        x       = self.features(x)
        x       = self.grid_pool(x)
        counts  = self.cell_head(x).clamp(min=0)
        weights = self.attn_head(x)
        return counts, weights

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        counts, weights = self.get_cell_predictions(x)
        # Weighted sum: each cell's count scaled by its attention weight. When weights are all 0.5 this approximates the unweighted baseline
        weighted        = counts * weights
        total_count     = weighted.sum(dim=[1, 2, 3])
        return total_count.unsqueeze(1)   # [B, 1]

    def __repr__(self) -> str:
        n = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return f'SubitizingCNN(grid_size={self.grid_size}, params={n:,})'


if __name__ == '__main__':
    print('Testing SubitizingCNN with 512x512 input...\n')
    for grid_size in [3, 5]:
        model = SubitizingCNN(grid_size=grid_size)
        model.eval()
        x = torch.randn(2, 3, 512, 512)
        with torch.no_grad():
            out            = model(x)
            counts, weights = model.get_cell_predictions(x)
        assert out.shape     == (2, 1)
        assert counts.shape  == (2, 1, grid_size, grid_size)
        assert weights.shape == (2, 1, grid_size, grid_size)
        assert (counts  >= 0).all(),   'Cell counts must be non-negative'
        assert (weights >= 0).all(),   'Attention weights must be non-negative'
        assert (weights <= 1).all(),   'Attention weights must be <= 1'
        n = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f'  grid_size={grid_size}: output={tuple(out.shape)}, '
              f'counts={tuple(counts.shape)}, '
              f'weights={tuple(weights.shape)}, params={n:,}')
    print('\nAll checks passed.')