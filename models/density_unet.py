"""
DensityUNet - U-Net architecture for density map regression (Track A).

Hand-crafted encoder-decoder with skip connections. Takes a 512x512 RGB
image and outputs a 512x512 density map whose pixel sum equals the
predicted object count.

The count is recovered by summing all predicted pixel values:
    predicted_count = density_map.sum()

This is unbounded by construction - unlike classification heads, the model
can in principle predict any count regardless of training range.

Config-driven usage (via train_density.py):
    model_module: models.density_unet
    model_class:  DensityUNet
    model_kwargs:
        base_channels: 32
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    # Double Conv -> BN -> ReLU block (standard U-Net building block).
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Down(nn.Module):
    # MaxPool -> ConvBlock (encoder step).
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.MaxPool2d(2),
            ConvBlock(in_ch, out_ch),
        )

    def forward(self, x):
        return self.block(x)


class Up(nn.Module):
    # Bilinear upsample -> concat skip -> ConvBlock (decoder step).
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up   = nn.Upsample(scale_factor=2, mode='bilinear',
                                align_corners=True)
        self.conv = ConvBlock(in_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        # Handle odd spatial dimensions from rounding
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:],
                              mode='bilinear', align_corners=True)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class DensityUNet(nn.Module):
    """
    U-Net for density map regression.

    Architecture (512x512 input, base_channels=32):
        Encoder:
            enc1  [B, 32,  512, 512]   ConvBlock
            enc2  [B, 64,  256, 256]   Down
            enc3  [B, 128, 128, 128]   Down
            enc4  [B, 256,  64,  64]   Down
        Bottleneck:
            bot   [B, 512,  32,  32]   Down
        Decoder:
            dec4  [B, 256,  64,  64]   Up + skip from enc4
            dec3  [B, 128, 128, 128]   Up + skip from enc3
            dec2  [B, 64,  256, 256]   Up + skip from enc2
            dec1  [B, 32,  512, 512]   Up + skip from enc1
        Output:
            [B, 1,  512, 512]          1x1 conv -> ReLU (non-negative density)
    """

    def __init__(self, base_channels: int = 32):
        super().__init__()
        c = base_channels  # 32

        # Encoder
        self.enc1 = ConvBlock(3, c)         
        self.enc2 = Down(c,     c * 2)    
        self.enc3 = Down(c * 2, c * 4)     
        self.enc4 = Down(c * 4, c * 8)    

        # Bottleneck
        self.bot  = Down(c * 8, c * 16)     

        # Decoder
        self.dec4 = Up(c * 16, c * 8,  c * 8)  
        self.dec3 = Up(c * 8,  c * 4,  c * 4)   
        self.dec2 = Up(c * 4,  c * 2,  c * 2)  
        self.dec1 = Up(c * 2,  c,      c)       

        # Output head — 1x1 conv to single-channel density map. ReLU enforces non-negative density values
        self.out_conv = nn.Conv2d(c, 1, kernel_size=1)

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
        # Small init on output conv to prevent large initial density values
        nn.init.normal_(self.out_conv.weight, mean=0, std=0.01)
        nn.init.constant_(self.out_conv.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns:
            density_map : [B, 1, 512, 512] non-negative density map
                          sum over spatial dims = predicted count
        """
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)

        # Bottleneck
        b  = self.bot(e4)

        # Decoder with skip connections
        d4 = self.dec4(b,  e4)
        d3 = self.dec3(d4, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)

        # Output: non-negative density map
        return F.relu(self.out_conv(d1), inplace=True)  

    def predict_count(self, x: torch.Tensor) -> torch.Tensor:
        # Convenience: return predicted scalar count per image.
        density = self.forward(x)                        
        return density.sum(dim=[1, 2, 3]).unsqueeze(1)   

    def __repr__(self):
        n = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return f'DensityUNet(base_channels={self.enc1.block[0].out_channels}, params={n:,})'


if __name__ == '__main__':
    print('Testing DensityUNet with 512x512 input...\n')
    model = DensityUNet(base_channels=32)
    model.eval()
    x = torch.randn(2, 3, 512, 512)
    with torch.no_grad():
        density = model(x)
        count   = model.predict_count(x)
    assert density.shape == (2, 1, 512, 512), f'Wrong shape: {density.shape}'
    assert count.shape   == (2, 1),           f'Wrong shape: {count.shape}'
    assert (density >= 0).all(),              'Density must be non-negative'
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'  Output density map: {tuple(density.shape)}')
    print(f'  Predicted counts:   {count.squeeze().tolist()}')
    print(f'  Parameters:         {n:,}')
    print('\nAll checks passed.')