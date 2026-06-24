import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class TimeEmbedding(nn.Module):
    """Sinusoidal time embedding for flow matching."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        """
        Args:
            t: Time values in [0, 1], shape (batch_size,)
        Returns:
            Time embeddings, shape (batch_size, dim)
        """
        half_dim = self.dim // 2
        emb = torch.log(torch.tensor(10000.0)) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb


class ResidualBlock(nn.Module):
    """Residual block with time conditioning."""

    def __init__(self, in_channels, out_channels, time_emb_dim, dropout=0.1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.time_emb_proj = nn.Linear(time_emb_dim, out_channels)
        # min(32, channels) groups for smaller channel counts
        self.norm1 = nn.GroupNorm(min(32, in_channels), in_channels)
        self.norm2 = nn.GroupNorm(min(32, out_channels), out_channels)
        self.dropout = nn.Dropout(dropout)

        # Residual connection
        self.residual_conv = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x, t_emb):
        h = self.norm1(x)
        h = F.silu(h)
        h = self.conv1(h)

        # Add time embedding
        t_proj = self.time_emb_proj(t_emb)[:, :, None, None]
        h = h + t_proj

        h = self.norm2(h)
        h = F.silu(h)
        h = self.dropout(h)
        h = self.conv2(h)

        return h + self.residual_conv(x)


class AttentionBlock(nn.Module):
    """Self-attention block for U-Net."""

    def __init__(self, channels):
        super().__init__()
        self.norm = nn.GroupNorm(min(32, channels), channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x)
        qkv = self.qkv(h)
        q, k, v = rearrange(qkv, 'b (qkv c) h w -> qkv b c (h w)', qkv=3, c=C)

        # Attention
        scale = C ** -0.5
        attn = torch.matmul(q, k.transpose(-2, -1)) * scale
        attn = F.softmax(attn, dim=-1)

        out = torch.matmul(attn, v)
        out = rearrange(out, 'b c (h w) -> b c h w', h=H, w=W)
        return x + self.proj(out)


class DownBlock(nn.Module):
    """Downsampling block with residual connections and optional attention."""

    def __init__(self, in_channels, out_channels, time_emb_dim, has_attention=False):
        super().__init__()
        self.res_block1 = ResidualBlock(in_channels, out_channels, time_emb_dim)
        self.res_block2 = ResidualBlock(out_channels, out_channels, time_emb_dim)
        self.attention = AttentionBlock(out_channels) if has_attention else nn.Identity()
        self.downsample = nn.Conv2d(out_channels, out_channels, 4, stride=2, padding=1)

    def forward(self, x, t_emb):
        x = self.res_block1(x, t_emb)
        x = self.res_block2(x, t_emb)
        x = self.attention(x)
        skip = x
        x = self.downsample(x)
        return x, skip


class UpBlock(nn.Module):
    """Upsampling block with skip connections and optional attention."""

    def __init__(self, in_channels, out_channels, skip_channels, time_emb_dim, has_attention=False):
        super().__init__()
        self.upsample = nn.ConvTranspose2d(in_channels, in_channels, 4, stride=2, padding=1)
        self.res_block1 = ResidualBlock(in_channels + skip_channels, out_channels, time_emb_dim)
        self.res_block2 = ResidualBlock(out_channels, out_channels, time_emb_dim)
        self.attention = AttentionBlock(out_channels) if has_attention else nn.Identity()

    def forward(self, x, skip, t_emb):
        x = self.upsample(x)
        x = torch.cat([x, skip], dim=1)
        x = self.res_block1(x, t_emb)
        x = self.res_block2(x, t_emb)
        x = self.attention(x)
        return x


class FlowMatchingUNet(nn.Module):
    """
    U-Net to predict velocity field v_t(x) that defines the flow 
    from frame A to frame B.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

        # Time embedding
        time_emb_dim = config.model.time_embedding_dim
        self.time_emb = TimeEmbedding(time_emb_dim)
        self.time_emb_proj = nn.Linear(time_emb_dim, time_emb_dim)

        # Input convolution
        in_channels = config.model.in_channels
        hidden_dims = config.model.hidden_dims
        self.input_conv = nn.Conv2d(in_channels, hidden_dims[0], 3, padding=1)

        # Downsampling path
        self.down_blocks = nn.ModuleList()
        attention_levels = set(config.model.attention_levels)
        for i, (in_dim, out_dim) in enumerate(zip(hidden_dims[:-1], hidden_dims[1:])):
            has_attention = (i + 1) in attention_levels
            self.down_blocks.append(DownBlock(in_dim, out_dim, time_emb_dim, has_attention))

        # Bottleneck
        self.bottleneck = ResidualBlock(hidden_dims[-1], hidden_dims[-1], time_emb_dim)

        # Upsampling path
        self.up_blocks = nn.ModuleList()
        # Skip channels corresponding to output of each down block
        skip_dims = hidden_dims[1:]
        for i, ((in_dim, out_dim), skip_dim) in enumerate(zip(
            zip(hidden_dims[::-1][:-1], hidden_dims[::-1][1:]),
            skip_dims[::-1]
        )):
            has_attention = (len(hidden_dims) - i - 1) in attention_levels
            self.up_blocks.append(UpBlock(in_dim, out_dim, skip_dim, time_emb_dim, has_attention))

        # Output convolution
        out_channels = config.model.out_channels
        self.output_conv = nn.Conv2d(hidden_dims[0], out_channels, 3, padding=1)

    def forward(self, x, t):
        """
        Args:
            x: Input frames, shape (B, C, H, W)
                For video interpolation: concatenated frame A and frame B
            t: Time values in [0, 1], shape (B,)

        Returns:
            Velocity field v_t(x), shape (B, 2, H, W)
        """
        # Time embedding
        t_emb = self.time_emb(t)
        t_emb = self.time_emb_proj(t_emb)

        # Input
        x = self.input_conv(x)

        # Downsampling with skip connections
        skips = []
        for down_block in self.down_blocks:
            x, skip = down_block(x, t_emb)
            skips.append(skip)

        # Bottleneck
        x = self.bottleneck(x, t_emb)

        # Upsampling with skip connections
        skips = skips[::-1]
        for up_block, skip in zip(self.up_blocks, skips):
            x = up_block(x, skip, t_emb)

        # Output velocity field
        v = self.output_conv(x)
        return v
