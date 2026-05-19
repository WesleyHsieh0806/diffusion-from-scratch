"""
U-Net Architecture for Diffusion Models

In this file, you should implements a U-Net architecture suitable for DDPM.

Architecture Overview:
    Input: (batch_size, channels, H, W), timestep
    
    Encoder (Downsampling path)

    Middle
    
    Decoder (Upsampling path)
    
    Output: (batch_size, channels, H, W)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple
from functools import partial

from src.models.blocks import (
    TimestepEmbedding,
    ResBlock,
    AttentionBlock,
    Downsample,
    Upsample,
    GroupNorm32,
)


class UNet(nn.Module):
    """
    TODO: design your own U-Net architecture for diffusion models.

    Args:
        in_channels: Number of input image channels (3 for RGB)
        out_channels: Number of output channels (3 for RGB)
        base_channels: Base channel count (multiplied by channel_mult at each level)
        channel_mult: Tuple of channel multipliers for each resolution level
                     e.g., (1, 2, 4, 8) means channels are [C, 2C, 4C, 8C]
        num_res_blocks: Number of residual blocks per resolution level
        attention_resolutions: Resolutions at which to apply self-attention
                              e.g., [16, 8] applies attention at 16x16 and 8x8
        num_heads: Number of attention heads
        dropout: Dropout probability
        use_scale_shift_norm: Whether to use FiLM conditioning in ResBlocks

    Example:
        >>> model = UNet(
        ...     in_channels=3,
        ...     out_channels=3, 
        ...     base_channels=128,
        ...     channel_mult=(1, 2, 2, 4),
        ...     num_res_blocks=2,
        ...     attention_resolutions=[16, 8],
        ... )
        >>> x = torch.randn(4, 3, 64, 64)
        >>> t = torch.randint(0, 1000, (4,))
        >>> out = model(x, t)
        >>> out.shape
        torch.Size([4, 3, 64, 64])
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        base_channels: int = 128,
        channel_mult: Tuple[int, ...] = (1, 2, 2, 4),
        num_res_blocks: int = 2,
        attention_resolutions: List[int] = [16, 8],
        num_heads: int = 4,
        dropout: float = 0.1,
        use_scale_shift_norm: bool = True,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_channels = base_channels
        self.channel_mult = channel_mult
        self.num_res_blocks = num_res_blocks
        self.attention_resolutions = attention_resolutions
        self.num_heads = num_heads
        self.dropout = dropout
        self.use_scale_shift_norm = use_scale_shift_norm

        # TODO: build your own unet architecture here
        # Initialize dim_in and dim_out
        self.hidden_dim = [self.base_channels, *
                           map(lambda x: x*self.base_channels, self.channel_mult)]
        dim_in_out = list(zip(self.hidden_dim[:-1], self.hidden_dim[1:]))

        # Time embedding
        self.time_embed_dim = self.base_channels * 4
        self.time_mlp = nn.Sequential(
            TimestepEmbedding(time_embed_dim=self.base_channels),
            nn.Linear(self.base_channels, self.time_embed_dim),
            nn.GELU(),
            nn.Linear(self.time_embed_dim, self.time_embed_dim),
        )
        res_block = partial(ResBlock, time_embed_dim=self.time_embed_dim,
                            dropout=dropout, use_scale_shift_norm=use_scale_shift_norm)

        # 1. Initial layers
        self.init_conv = nn.Conv2d(
            in_channels, base_channels, kernel_size=7, padding=3)

        # 2. Downsampling path
        self.down_path = nn.ModuleList([])
        for i, (d_in, d_out) in enumerate(dim_in_out):
            resolution_layers = nn.ModuleList([])
            for j in range(self.num_res_blocks):
                resolution_layers.append(
                    res_block(d_in if j == 0 else d_out, d_out)
                )

            # Attention resolutions as hyperparameters seem weird, so I'm not using them.
            # We typically don't assume input resolution when defining model architectures.
            resolution_layers.append(
                AttentionBlock(d_out, num_heads=num_heads)
            )

            if i != len(dim_in_out)-1:
                resolution_layers.append(Downsample(d_out))

            self.down_path.append(resolution_layers)

        # 3. Middle blocks
        self.middle_path = nn.ModuleList([])
        self.middle_path.append(
            res_block(self.hidden_dim[-1], self.hidden_dim[-1]))
        self.middle_path.append(AttentionBlock(
            self.hidden_dim[-1], num_heads=num_heads))
        self.middle_path.append(
            res_block(self.hidden_dim[-1], self.hidden_dim[-1]))

        # 4. Upsampling path.
        self.up_sample_path = nn.ModuleList([])
        for i, (d_in, d_out) in enumerate(reversed(dim_in_out)):
            resolution_layers = nn.ModuleList([])
            for j in range(self.num_res_blocks):
                resolution_layers.append(
                    res_block(d_out+d_out, d_out)
                )
            resolution_layers.append(
                AttentionBlock(d_out, num_heads=num_heads))
            if i != len(dim_in_out)-1:
                resolution_layers.append(Upsample(d_out))
            resolution_layers.append(
                nn.Conv2d(d_out, d_in, kernel_size=1, padding=0))
            self.up_sample_path.append(resolution_layers)

        self.final_conv = nn.Conv2d(
            self.hidden_dim[0], out_channels, kernel_size=1, padding=0)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        TODO: Implement the forward pass of the unet

        Args:
            x: Input tensor of shape (batch_size, in_channels, height, width)
               This is typically the noisy image x_t
            t: Timestep tensor of shape (batch_size,)

        Returns:
            Output tensor of shape (batch_size, out_channels, height, width)
        """
        time_embed = self.time_mlp(t)
        x = self.init_conv(x)

        # Downsample.
        h = []
        for layer in self.down_path:
            for block in layer:
                if isinstance(block, ResBlock):
                    x = block(x, time_embed)
                    h.append(x)
                else:
                    x = block(x)

        mid_block1, mid_attn, mid_block2 = self.middle_path
        x = mid_block1(x, time_embed)
        x = mid_attn(x)
        x = mid_block2(x, time_embed)

        for layer in self.up_sample_path:
            for block in layer:
                if isinstance(block, ResBlock):
                    x = torch.cat([x, h.pop()], dim=1)
                    x = block(x, time_embed)
                else:
                    x = block(x)

        return self.final_conv(x)


def create_model_from_config(config: dict) -> UNet:
    """
    Factory function to create a UNet from a configuration dictionary.

    Args:
        config: Dictionary containing model configuration
                Expected to have a 'model' key with the relevant parameters

    Returns:
        Instantiated UNet model
    """
    model_config = config['model']
    data_config = config['data']

    return UNet(
        in_channels=data_config['channels'],
        out_channels=data_config['channels'],
        base_channels=model_config['base_channels'],
        channel_mult=tuple(model_config['channel_mult']),
        num_res_blocks=model_config['num_res_blocks'],
        attention_resolutions=model_config['attention_resolutions'],
        num_heads=model_config['num_heads'],
        dropout=model_config['dropout'],
        use_scale_shift_norm=model_config['use_scale_shift_norm'],
    )


# =============================================================================
# Testing
# =============================================================================

if __name__ == "__main__":
    # Test the model
    print("Testing UNet...")

    model = UNet(
        in_channels=3,
        out_channels=3,
        base_channels=128,
        channel_mult=(1, 2, 2, 4),
        num_res_blocks=2,
        attention_resolutions=[16, 8],
        num_heads=4,
        dropout=0.1,
    )

    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Number of parameters: {num_params:,} ({num_params / 1e6:.2f}M)")

    # Test forward pass
    batch_size = 4
    x = torch.randn(batch_size, 3, 64, 64)
    t = torch.rand(batch_size)

    with torch.no_grad():
        out = model(x, t)

    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    assert out.shape == x.shape
    print("✓ Forward pass successful!")
