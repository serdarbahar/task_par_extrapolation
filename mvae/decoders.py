"""
Decoders mapping a latent vector z -> reconstructed modality.

Two flavours:
    * `TransformerDecoder` reconstructs a (B, T, J) joint trajectory by
      cross-attending learned time queries against z (treated as a 1-token
      memory). This mirrors the ACTOR/Sejnova decoder.
    * `FNNDecoder` reconstructs a fixed-size vector (B, output_dim) via MLP.

Both return a tensor of *means*. Reconstruction variance is handled
analytically per-batch by the optimal-σ Gaussian NLL (see `losses.py`).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from encoders import PositionalEncoding


def _compute_deconv_ladder(
    image_hw: tuple[int, int],
    n_layers: int = 3,
) -> tuple[tuple[int, int], list[tuple[int, int]]]:
    """For a ConvTranspose2d ladder with kernel_size=3, stride=2, padding=1,
    compute the feature-map size (input to the first deconv) and the per-layer
    ``output_padding``s so that the final output is exactly ``image_hw``.

    Each layer transforms ``H_in -> H_out`` according to
        H_out = 2 * H_in - 1 + output_padding,    output_padding ∈ {0, 1}.

    This is the exact inverse of the strided-conv stack used in the encoders
    (k=3, s=2, p=1), which produces ``H_out = floor((H_in + 1) / 2)``. Backtracking
    from ``image_hw``:
        H_out even  ->  H_in = H_out / 2,        op = 1
        H_out odd   ->  H_in = (H_out + 1) / 2,  op = 0

    Examples:
        image_hw=(42, 42) -> feat_hw=(6, 6), ops=[(0,0), (0,0), (1,1)]   (6->11->21->42)
        image_hw=(40, 40) -> feat_hw=(5, 5), ops=[(1,1), (1,1), (1,1)]   (5->10->20->40)
    """
    def _backtrack(size: int) -> tuple[list[int], int]:
        ops: list[int] = []
        for _ in range(n_layers):
            if size % 2 == 0:
                ops.append(1)
                size //= 2
            else:
                ops.append(0)
                size = (size + 1) // 2
        return ops, size  # ops collected last-to-first

    ops_h, feat_h = _backtrack(int(image_hw[0]))
    ops_w, feat_w = _backtrack(int(image_hw[1]))
    output_paddings = [
        (int(h), int(w)) for h, w in zip(reversed(ops_h), reversed(ops_w))
    ]
    return (feat_h, feat_w), output_paddings


class TransformerDecoder(nn.Module):
    """
    Decode a latent z (B, latent_dim) to a trajectory (B, T, J).

    Pipeline:
        1. Project latent_dim -> d_model. Reshape to (1, B, d_model) so it acts
           as a single "context token" memory for cross-attention.
        2. Build time queries: zeros (T, B, d_model) + sinusoidal positional encoding.
        3. Stack `num_layers` transformer-decoder layers (self-attn on time,
           cross-attn into the latent memory).
        4. Linear head: d_model -> J.
        5. Zero out outputs at padded timesteps via the supplied mask (if any).
    """

    def __init__(
        self,
        output_dim: int,
        latent_dim: int,
        seq_len: int,
        d_model: int = 32,
        num_layers: int = 6,
        num_heads: int = 2,
        ff_size: int = 512,
        dropout: float = 0.1,
        activation: str = "gelu",
        max_len: int = 1024,
    ):
        super().__init__()
        self.output_dim = output_dim
        self.latent_dim = latent_dim
        self.seq_len = seq_len
        self.d_model = d_model

        self.latent_to_memory = nn.Linear(latent_dim, d_model)
        self.pos = PositionalEncoding(d_model, max_len=max_len)
        layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=ff_size,
            dropout=dropout,
            activation=activation,
            batch_first=False,
            norm_first=False,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=num_layers)
        self.out_head = nn.Linear(d_model, output_dim)

    def forward(self, z: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        Args:
            z: (B, latent_dim)
            mask: (B, T) bool, where True = valid timestep. Used to zero out
                  padded timesteps after the final linear head.
        Returns:
            x_hat: (B, T, J)
        """
        b = z.shape[0]
        # Memory: a single token per batch element.
        memory = self.latent_to_memory(z).unsqueeze(0)         # (1, B, d_model)

        # Time queries: zeros + positional encoding.
        tq = torch.zeros(self.seq_len, b, self.d_model, device=z.device, dtype=z.dtype)
        tq = self.pos(tq)

        # Cross-attention from time queries to the latent memory.
        h = self.decoder(tgt=tq, memory=memory)                # (T, B, d_model)
        out = self.out_head(h).transpose(0, 1)                 # (B, T, J)

        if mask is not None:
            out = out * mask.unsqueeze(-1).to(out.dtype)
        return out


class FNNDecoder(nn.Module):
    """Decode a latent z (B, latent_dim) -> a vector (B, output_dim) via MLP."""

    def __init__(self, output_dim: int, latent_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, z: torch.Tensor, mask=None) -> torch.Tensor:
        return self.net(z)


class CNNDecoder(nn.Module):
    """
    Decode a latent z (B, latent_dim) -> an image (B, C, H, W) via transposed convs.

    Default architecture mirrors :class:`encoders.CNNEncoder` for 42×42 grayscale
    output. The ConvTranspose ladder is configured to recover exactly the input
    spatial size used by the encoder; the FC stack first projects z into the
    encoder's flattened feature dimensions.

    Pipeline (default 1×42×42):
        Linear(latent_dim -> hidden_dim) + GELU
        Linear(hidden_dim -> 64*6*6)    + GELU
        reshape -> (B, 64, 6, 6)
        ConvT(64 -> 32, 3, s=2, p=1, op=0) + GELU   -> (B, 32, 11, 11)
        ConvT(32 -> 16, 3, s=2, p=1, op=0) + GELU   -> (B, 16, 21, 21)
        ConvT(16 -> C,  3, s=2, p=1, op=1)           -> (B, C,  42, 42)

    No activation on the final layer: σ-VAE handles the output scale.
    """

    DEFAULT_CHANNELS: tuple[int, int, int] = (16, 32, 64)

    def __init__(
        self,
        out_channels: int = 1,
        image_hw: tuple[int, int] = (42, 42),
        latent_dim: int = 32,
        hidden_dim: int = 256,
        channels: tuple[int, int, int] | None = None,
    ):
        super().__init__()
        self.out_channels = out_channels
        self.image_hw = tuple(image_hw)
        c1, c2, c3 = channels if channels is not None else self.DEFAULT_CHANNELS
        self.feat_channels = c3

        # Derive feat_hw + per-layer output_paddings so the deconv ladder ends
        # at exactly image_hw — works for any small even/odd HxW, not just the
        # 42x42 case the old hard-coded values were tuned for.
        self.feat_hw, output_paddings = _compute_deconv_ladder(self.image_hw, n_layers=3)
        feat_flat = c3 * self.feat_hw[0] * self.feat_hw[1]

        self.fc = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, feat_flat),
            nn.GELU(),
        )

        op = output_paddings
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(c3, c2, kernel_size=3, stride=2, padding=1, output_padding=op[0]),
            nn.GELU(),
            nn.ConvTranspose2d(c2, c1, kernel_size=3, stride=2, padding=1, output_padding=op[1]),
            nn.GELU(),
            nn.ConvTranspose2d(c1, out_channels, kernel_size=3, stride=2, padding=1, output_padding=op[2]),
        )

    def forward(self, z: torch.Tensor, mask=None) -> torch.Tensor:
        """
        Args:
            z: (B, latent_dim)
            mask: ignored (kept for interface parity).
        Returns:
            x_hat: (B, out_channels, H, W)
        """
        h = self.fc(z).view(-1, self.feat_channels, *self.feat_hw)
        return self.deconv(h)


class CNNPositionDecoder(nn.Module):
    """
    Decode a latent z to ψ = [positions ‖ flat_image] as a flat (B, n_pos + C*H*W) tensor.

    Mirrors :class:`encoders.CNNPositionEncoder`. From a shared hidden vector we
    branch into:
        * a position head (Linear -> n_positions)
        * a deconv image head (Linear -> feat-shaped tensor -> transposed convs)
    The two outputs are then concatenated in the same order the encoder consumes them.
    """

    DEFAULT_CHANNELS: tuple[int, int, int] = (16, 32, 64)

    def __init__(
        self,
        n_positions: int = 4,
        out_channels: int = 1,
        image_hw: tuple[int, int] = (42, 42),
        latent_dim: int = 32,
        hidden_dim: int = 256,
        channels: tuple[int, int, int] | None = None,
    ):
        super().__init__()
        self.n_positions = n_positions
        self.out_channels = out_channels
        self.image_hw = tuple(image_hw)
        self.image_flat_dim = out_channels * image_hw[0] * image_hw[1]
        c1, c2, c3 = channels if channels is not None else self.DEFAULT_CHANNELS
        self.feat_channels = c3

        # Derive feat_hw + per-layer output_paddings from image_hw — see CNNDecoder.
        self.feat_hw, output_paddings = _compute_deconv_ladder(self.image_hw, n_layers=3)
        feat_flat = c3 * self.feat_hw[0] * self.feat_hw[1]

        # Shared hidden representation from z.
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
        )
        # Position branch.
        self.pos_head = nn.Linear(hidden_dim, n_positions)
        # Image branch.
        self.image_feat_proj = nn.Sequential(
            nn.Linear(hidden_dim, feat_flat),
            nn.GELU(),
        )
        op = output_paddings
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(c3, c2, kernel_size=3, stride=2, padding=1, output_padding=op[0]),
            nn.GELU(),
            nn.ConvTranspose2d(c2, c1, kernel_size=3, stride=2, padding=1, output_padding=op[1]),
            nn.GELU(),
            nn.ConvTranspose2d(c1, out_channels, kernel_size=3, stride=2, padding=1, output_padding=op[2]),
        )

    def forward(self, z: torch.Tensor, mask=None) -> torch.Tensor:
        """
        Args:
            z: (B, latent_dim)
            mask: ignored (kept for interface parity).
        Returns:
            x_hat: (B, n_positions + C*H*W) flat tensor — positions first, image second.
        """
        h = self.fc(z)                                                # (B, hidden)
        pos_hat = self.pos_head(h)                                    # (B, n_pos)
        img_feat = self.image_feat_proj(h).view(-1, self.feat_channels, *self.feat_hw)
        img_hat = self.deconv(img_feat)                               # (B, C, H, W)
        img_flat = img_hat.flatten(1)                                 # (B, C*H*W)
        return torch.cat([pos_hat, img_flat], dim=-1)                 # (B, n_pos + C*H*W)