"""
Encoders producing Gaussian posterior parameters (mu, logvar).

Two flavours:
    * `TransformerEncoder` for variable-length joint trajectories — based on
      the ACTOR/DMBN-style transformer used in Sejnova et al.
    * `FNNEncoder` for the fixed-size task parameter vector.

Both output `(mu, logvar)` of shape `(B, latent_dim)`.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding (batch_first=False)."""

    def __init__(self, d_model: int, max_len: int = 1024):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div)
        pe[:, 1::2] = torch.cos(position * div)
        self.register_buffer("pe", pe.unsqueeze(1), persistent=False)  # (max_len, 1, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (T, B, D)
        return x + self.pe[: x.size(0)] # type: ignore


class TransformerEncoder(nn.Module):
    """
    Encode a (B, T, J) joint trajectory to (mu, logvar) of size latent_dim.

    Pipeline:
        1. Project J -> d_model with a linear "skeleton embedding".
        2. Add sinusoidal positional encoding.
        3. Stack `num_layers` transformer-encoder layers (self-attention).
        4. Mean-pool over the valid timesteps (mask-aware).
        5. Linear heads -> (mu, logvar).
    """

    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        d_model: int = 32,
        num_layers: int = 6,
        num_heads: int = 2,
        ff_size: int = 512,
        dropout: float = 0.1,
        activation: str = "gelu",
        max_len: int = 1024,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.d_model = d_model

        self.embed = nn.Linear(input_dim, d_model)
        self.pos = PositionalEncoding(d_model, max_len=max_len)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=ff_size,
            dropout=dropout,
            activation=activation,
            batch_first=False,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.mu_head = nn.Linear(d_model, latent_dim)
        self.logvar_head = nn.Linear(d_model, latent_dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, T, J) float
            mask: (B, T) bool — True at valid timesteps, False at padding.
        Returns:
            mu, logvar: each (B, latent_dim)
        """
        b, t, _ = x.shape
        if mask is None:
            mask = torch.ones(b, t, dtype=torch.bool, device=x.device)

        h = self.embed(x)                  # (B, T, d)
        h = h.transpose(0, 1)              # (T, B, d) for batch_first=False
        h = self.pos(h)
        # nn.TransformerEncoder expects src_key_padding_mask with True = "ignore".
        h = self.encoder(h, src_key_padding_mask=~mask)
        h = h.transpose(0, 1)              # (B, T, d)

        # Mask-aware mean pool over time.
        m = mask.unsqueeze(-1).float()     # (B, T, 1)
        pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)  # (B, d)

        mu = self.mu_head(pooled)
        logvar = self.logvar_head(pooled)
        return mu, logvar


class FNNEncoder(nn.Module):
    """
    Encode a fixed-size vector (B, input_dim) to (mu, logvar) of size latent_dim.

    Two-layer MLP with GELU activations.
    """

    def __init__(self, input_dim: int, latent_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.mu_head = nn.Linear(hidden_dim, latent_dim)
        self.logvar_head = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x: torch.Tensor, mask=None) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        return self.mu_head(h), self.logvar_head(h)


class CNNEncoder(nn.Module):
    """
    Encode an image (B, C, H, W) to (mu, logvar) of size latent_dim.

    Default architecture is tuned for 42×42 grayscale input (real-robot
    task parameter), but the strided-conv stack and final FC are derived
    from ``image_hw`` so other small spatial sizes also work.

    Pipeline (default 1×42×42 -> 64×6×6):
        Conv(C  -> 16, 3, s=2, p=1)  + GELU      -> (B, 16, 21, 21)
        Conv(16 -> 32, 3, s=2, p=1)  + GELU      -> (B, 32, 11, 11)
        Conv(32 -> 64, 3, s=2, p=1)  + GELU      -> (B, 64,  6,  6)
        Flatten -> Linear(.. -> hidden_dim) + GELU
        mu_head, logvar_head -> latent_dim
    """

    # Channel ladder (kept module-level so CNNDecoder can mirror it.)
    DEFAULT_CHANNELS: tuple[int, int, int] = (16, 32, 64)

    def __init__(
        self,
        in_channels: int = 1,
        image_hw: tuple[int, int] = (42, 42),
        latent_dim: int = 32,
        hidden_dim: int = 256,
        channels: tuple[int, int, int] | None = None,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.image_hw = tuple(image_hw)
        c1, c2, c3 = channels if channels is not None else self.DEFAULT_CHANNELS

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )

        # Compute flatten dim via a dry forward (avoids hand-derived arithmetic).
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, *self.image_hw)
            feat = self.conv(dummy)
        self.feat_channels = feat.shape[1]
        self.feat_hw = (int(feat.shape[2]), int(feat.shape[3]))
        flat_dim = int(feat.numel())

        self.fc = nn.Sequential(
            nn.Linear(flat_dim, hidden_dim),
            nn.GELU(),
        )
        self.mu_head = nn.Linear(hidden_dim, latent_dim)
        self.logvar_head = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x: torch.Tensor, mask=None) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, C, H, W) -- or (B, H, W) for grayscale; the channel dim is auto-added.
            mask: ignored (kept for interface parity with sequence encoders).
        Returns:
            mu, logvar: each (B, latent_dim).
        """
        if x.ndim == 3:
            x = x.unsqueeze(1)              # (B, 1, H, W)
        h = self.conv(x).flatten(1)
        h = self.fc(h)
        return self.mu_head(h), self.logvar_head(h)


class CNNPositionEncoder(nn.Module):
    """
    Encode a flat ψ = [positions ‖ flat_image] tensor to (mu, logvar).

    The input layout is a single (B, n_positions + C*H*W) flat tensor — positions
    first, image-pixels-in-row-major-order second. Internally:
        1. Slice off the first ``n_positions`` columns -> position vector.
        2. Reshape the remainder to (B, C, H, W) and pass through a CNN
           identical to :class:`CNNEncoder`'s conv stack.
        3. Concatenate the CNN feature vector with the raw positions.
        4. FC + (mu_head, logvar_head) -> (B, latent_dim).

    Defaults are tuned for 1×42×42 grayscale + 4 positions (real_*_v1 variants).
    """

    DEFAULT_CHANNELS: tuple[int, int, int] = (16, 32, 64)

    def __init__(
        self,
        n_positions: int = 4,
        in_channels: int = 1,
        image_hw: tuple[int, int] = (42, 42),
        latent_dim: int = 32,
        hidden_dim: int = 256,
        channels: tuple[int, int, int] | None = None,
    ):
        super().__init__()
        self.n_positions = n_positions
        self.in_channels = in_channels
        self.image_hw = tuple(image_hw)
        self.image_flat_dim = in_channels * image_hw[0] * image_hw[1]
        c1, c2, c3 = channels if channels is not None else self.DEFAULT_CHANNELS

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )
        with torch.no_grad():
            feat = self.conv(torch.zeros(1, in_channels, *self.image_hw))
        self.feat_channels = feat.shape[1]
        self.feat_hw = (int(feat.shape[2]), int(feat.shape[3]))
        feat_flat = int(feat.numel())

        # Fuse CNN features with the raw position vector.
        self.fc = nn.Sequential(
            nn.Linear(feat_flat + n_positions, hidden_dim),
            nn.GELU(),
        )
        self.mu_head = nn.Linear(hidden_dim, latent_dim)
        self.logvar_head = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x: torch.Tensor, mask=None) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, n_positions + C*H*W) flat tensor.
            mask: ignored (kept for interface parity with sequence encoders).
        Returns:
            mu, logvar: each (B, latent_dim).
        """
        expected = self.n_positions + self.image_flat_dim
        if x.ndim != 2 or x.shape[-1] != expected:
            raise ValueError(
                f"CNNPositionEncoder expected (B, {expected}) input, got {tuple(x.shape)}."
            )
        pos = x[:, : self.n_positions]                                # (B, n_pos)
        img_flat = x[:, self.n_positions :]                           # (B, C*H*W)
        img = img_flat.view(-1, self.in_channels, *self.image_hw)
        h_img = self.conv(img).flatten(1)                             # (B, feat_flat)
        h = self.fc(torch.cat([h_img, pos], dim=-1))                  # (B, hidden_dim)
        return self.mu_head(h), self.logvar_head(h)
