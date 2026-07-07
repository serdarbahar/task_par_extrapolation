"""
Multimodal VAE with Product-of-Experts (MVAE, Wu & Goodman 2018) fusion.

Three modalities are wired:
    * ``fwd_traj``  : forward joint trajectory  -- TransformerEncoder/Decoder
    * ``inv_traj``  : inverse joint trajectory  -- TransformerEncoder/Decoder
    * ``task_param``: task parameter ψ          -- FNNEncoder/Decoder

Training objective (per batch):
    For every non-empty subset S of modalities *present* in the batch:
        1. Encode each modality in S to a Gaussian posterior factor q_m(z|x_m).
        2. Combine with the universal prior expert via Product-of-Experts
           to get the joint posterior q(z | x_S).
        3. Sample z (reparameterized) and decode to every *present* modality.
        4. Accumulate σ-VAE reconstruction NLL + β·KL.
    Average over subsets.

The cross-modal training (decoding to modalities not in the conditioning subset)
is what teaches the model to generate the inverse trajectory at inference time
given only (forward, task parameter).

Auxiliary samples (where the inverse trajectory is missing) just have a smaller
"present" set, so the enumeration shrinks from 7 subsets to 3 — no special-case
code is needed.
"""

from __future__ import annotations

from itertools import combinations
from typing import Iterable

import torch
import torch.nn as nn

from decoders import CNNDecoder, CNNPositionDecoder, FNNDecoder, TransformerDecoder
from encoders import CNNEncoder, CNNPositionEncoder, FNNEncoder, TransformerEncoder
from losses import kl_to_unit_gaussian, optimal_sigma_nll


MOD_FWD = "fwd_traj"
MOD_INV = "inv_traj"
MOD_TASK = "task_param"
ALL_MODS = (MOD_FWD, MOD_INV, MOD_TASK)


def _product_of_experts(
    mus: list[torch.Tensor],
    logvars: list[torch.Tensor],
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    PoE with a universal prior expert N(0, I).

    Args:
        mus:     list of (B, D) means from each expert (modality-specific posterior).
        logvars: list of (B, D) log-variances from each expert.
    Returns:
        joint_mu, joint_logvar  — each (B, D).
    """
    device = mus[0].device
    dim = mus[0].shape
    # Universal prior expert: N(0, I)  →  mu=0, logvar=0.
    mus_stack = torch.stack([torch.zeros(dim, device=device)] + mus, dim=0)
    logvars_stack = torch.stack([torch.zeros(dim, device=device)] + logvars, dim=0)

    var_stack = logvars_stack.exp() + eps
    precision = 1.0 / var_stack                                  # (K, B, D)
    joint_var = 1.0 / precision.sum(dim=0)                       # (B, D)
    joint_mu = (mus_stack * precision).sum(dim=0) * joint_var    # (B, D)
    joint_logvar = joint_var.clamp(min=eps).log()
    return joint_mu, joint_logvar


def _non_empty_subsets(mods: Iterable[str]) -> list[tuple[str, ...]]:
    """All non-empty subsets of `mods` as tuples, sorted by size for stable order."""
    mods = list(mods)
    out: list[tuple[str, ...]] = []
    for r in range(1, len(mods) + 1):
        out.extend(combinations(mods, r))
    return out


class MVAE(nn.Module):
    """
    Product-of-Experts multimodal VAE with three modalities.

    Args:
        latent_dim:           dimensionality of the shared latent z.
        seq_len:              trajectory length T for the two trajectory modalities.
        action_dim:           joint dimensionality J (8 for sim, 9 for real_*, 7 for real_*_v1).
        task_modality:        one of
                                * "vector"               – FNN encoder/decoder, ψ is (B, task_dim).
                                * "image"                – CNN encoder/decoder, ψ is (B, C, H, W).
                                * "image_with_positions" – hybrid CNN+FC encoder/decoder, ψ is
                                  the flat (B, n_positions + C*H*W) concatenation
                                  [positions ‖ flat_image].
        task_dim:             ψ dim when task_modality="vector" (sim default 76).
        task_image_channels:  channels for "image" / "image_with_positions".
        task_image_hw:        (H, W) for the image part.
        task_n_positions:     number of position scalars prepended to the flat ψ
                              when task_modality="image_with_positions" (default 4
                              for real_*_v1).
        d_model, num_layers, num_heads, ff_size, dropout: trajectory transformer config.
        fnn_hidden:           hidden width for the vector task FNN.
        cnn_hidden:           hidden width for the image / hybrid task encoder's FC stage.
        beta:                 weight on the KL term (β-VAE).
        llik_scaling:         "auto" → scale each modality's recon loss by min_feat_dim/this_feat_dim
                              so all modalities contribute comparably; or a dict
                              mapping modality name → float for manual control.
    """

    def __init__(
        self,
        latent_dim: int = 32,
        seq_len: int = 100,
        action_dim: int = 8,
        task_modality: str = "vector",
        task_dim: int = 76,
        task_image_channels: int = 1,
        task_image_hw: tuple[int, int] = (42, 42),
        task_n_positions: int = 4,
        d_model: int = 32,
        num_layers: int = 6,
        num_heads: int = 2,
        ff_size: int = 512,
        dropout: float = 0.1,
        fnn_hidden: int = 128,
        cnn_hidden: int = 256,
        beta: float = 1.0,
        llik_scaling: str | dict[str, float] = "auto",
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.seq_len = seq_len
        self.beta = beta
        self.task_modality = task_modality

        # --- task-modality encoder/decoder + feature dim --------------------
        if task_modality == "vector":
            task_encoder: nn.Module = FNNEncoder(
                input_dim=task_dim, latent_dim=latent_dim, hidden_dim=fnn_hidden,
            )
            task_decoder: nn.Module = FNNDecoder(
                output_dim=task_dim, latent_dim=latent_dim, hidden_dim=fnn_hidden,
            )
            task_feat_dim = task_dim
        elif task_modality == "image":
            task_encoder = CNNEncoder(
                in_channels=task_image_channels,
                image_hw=task_image_hw,
                latent_dim=latent_dim,
                hidden_dim=cnn_hidden,
            )
            task_decoder = CNNDecoder(
                out_channels=task_image_channels,
                image_hw=task_image_hw,
                latent_dim=latent_dim,
                hidden_dim=cnn_hidden,
            )
            task_feat_dim = task_image_channels * task_image_hw[0] * task_image_hw[1]
        elif task_modality == "image_with_positions":
            task_encoder = CNNPositionEncoder(
                n_positions=task_n_positions,
                in_channels=task_image_channels,
                image_hw=task_image_hw,
                latent_dim=latent_dim,
                hidden_dim=cnn_hidden,
            )
            task_decoder = CNNPositionDecoder(
                n_positions=task_n_positions,
                out_channels=task_image_channels,
                image_hw=task_image_hw,
                latent_dim=latent_dim,
                hidden_dim=cnn_hidden,
            )
            task_feat_dim = (
                task_n_positions
                + task_image_channels * task_image_hw[0] * task_image_hw[1]
            )
        else:
            raise ValueError(
                f"Unknown task_modality {task_modality!r}; expected "
                "'vector', 'image', or 'image_with_positions'."
            )

        # --- encoders -------------------------------------------------------
        self.encoders = nn.ModuleDict(
            {
                MOD_FWD: TransformerEncoder(
                    input_dim=action_dim, latent_dim=latent_dim, d_model=d_model,
                    num_layers=num_layers, num_heads=num_heads, ff_size=ff_size, dropout=dropout,
                ),
                MOD_INV: TransformerEncoder(
                    input_dim=action_dim, latent_dim=latent_dim, d_model=d_model,
                    num_layers=num_layers, num_heads=num_heads, ff_size=ff_size, dropout=dropout,
                ),
                MOD_TASK: task_encoder,
            }
        )

        # --- decoders -------------------------------------------------------
        self.decoders = nn.ModuleDict(
            {
                MOD_FWD: TransformerDecoder(
                    output_dim=action_dim, latent_dim=latent_dim, seq_len=seq_len, d_model=d_model,
                    num_layers=num_layers, num_heads=num_heads, ff_size=ff_size, dropout=dropout,
                ),
                MOD_INV: TransformerDecoder(
                    output_dim=action_dim, latent_dim=latent_dim, seq_len=seq_len, d_model=d_model,
                    num_layers=num_layers, num_heads=num_heads, ff_size=ff_size, dropout=dropout,
                ),
                MOD_TASK: task_decoder,
            }
        )

        # --- per-modality likelihood scaling --------------------------------
        feat_dims = {
            MOD_FWD: seq_len * action_dim,
            MOD_INV: seq_len * action_dim,
            MOD_TASK: task_feat_dim,
        }
        if llik_scaling == "auto":
            min_d = min(feat_dims.values())
            self.llik_scaling = {m: float(min_d) / d for m, d in feat_dims.items()}
        else:
            self.llik_scaling = {m: float(llik_scaling.get(m, 1.0)) for m in ALL_MODS} # type: ignore

    # ----------------------------------------------------------------- utils
    @staticmethod
    def _reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = (0.5 * logvar).exp()
        eps = torch.randn_like(std)
        return mu + eps * std

    def _present_mods(self, batch: dict) -> list[str]:
        return [m for m in ALL_MODS if batch.get(m, {}).get("data") is not None]

    def _encode_present(self, batch: dict) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Encode each present modality once; returns mod_name -> (mu, logvar).

        For trajectory modalities, the encoder uses ``obs_mask`` if it is set on
        the batch entry, otherwise the full padding ``mask``. The decoder and
        the reconstruction loss continue to use ``mask`` (see ``compute_loss``)
        — this is what makes the masked training mode an *imputation* objective:
        the encoder is forced to encode a trajectory from partial observations
        and the decoder is scored against the full ground-truth at every
        non-padding position.
        """
        out = {}
        for m in self._present_mods(batch):
            enc = self.encoders[m]
            data = batch[m]["data"]
            enc_mask = batch[m].get("obs_mask")
            if enc_mask is None:
                enc_mask = batch[m].get("mask")
            out[m] = enc(data, mask=enc_mask)
        return out

    # ----------------------------------------------------------------- core
    def compute_loss(self, batch: dict) -> dict[str, torch.Tensor]:
        """
        Subset-enumerated ELBO over all non-empty subsets of *present* modalities.

        Args:
            batch: dict with keys in `ALL_MODS`; each value is
                   `{"data": tensor or None, "mask": tensor or None}`.

        Returns:
            dict with keys:
                loss          : scalar to backprop
                recon         : reconstruction NLL summed across modalities (avg over subsets)
                kl            : KL term (avg over subsets)
                recon_<mod>   : per-modality reconstruction (avg over subsets containing it as a target)
        """
        present = self._present_mods(batch)
        if not present:
            raise RuntimeError("compute_loss called with no present modalities.")

        encodings = self._encode_present(batch)  # mod -> (mu, logvar)
        subsets = _non_empty_subsets(present)

        accum_recon = torch.zeros((), device=encodings[present[0]][0].device)
        accum_kl = torch.zeros_like(accum_recon)
        per_mod_recon = {m: torch.zeros_like(accum_recon) for m in present}

        for S in subsets:
            mus = [encodings[m][0] for m in S]
            logvars = [encodings[m][1] for m in S]
            joint_mu, joint_logvar = _product_of_experts(mus, logvars)

            z = self._reparameterize(joint_mu, joint_logvar)
            kl = kl_to_unit_gaussian(joint_mu, joint_logvar)
            accum_kl = accum_kl + kl

            subset_recon = torch.zeros_like(accum_recon)
            for m_tgt in present:
                mask = batch[m_tgt].get("mask")
                x_hat = self.decoders[m_tgt](z, mask=mask)
                nll = optimal_sigma_nll(x_hat, batch[m_tgt]["data"], mask=mask)
                weighted = self.llik_scaling[m_tgt] * nll
                subset_recon = subset_recon + weighted
                per_mod_recon[m_tgt] = per_mod_recon[m_tgt] + weighted
            accum_recon = accum_recon + subset_recon

        n = float(len(subsets))
        recon_mean = accum_recon / n
        kl_mean = accum_kl / n
        per_mod_recon_mean = {f"recon_{m}": v / n for m, v in per_mod_recon.items()}

        loss = recon_mean + self.beta * kl_mean
        out = {"loss": loss, "recon": recon_mean, "kl": kl_mean}
        out.update(per_mod_recon_mean)
        return out

    # ----------------------------------------------------------------- inference
    @torch.no_grad()
    def cross_generate(self, batch: dict, target_mods: Iterable[str]) -> dict[str, torch.Tensor]:
        """
        Generate the requested target modalities by encoding whichever modalities
        are present in `batch` and decoding from the resulting joint posterior mean.

        At inference we use the posterior MEAN (z = joint_mu) rather than a sample,
        for deterministic reconstructions consistent with how Sejnova evaluates.

        Args:
            batch: same dict format as `compute_loss`.
            target_mods: modalities to decode.

        Returns:
            dict mod_name -> generated tensor.
        """
        encodings = self._encode_present(batch)
        if not encodings:
            raise RuntimeError("cross_generate called with no present modalities.")
        mus = [v[0] for v in encodings.values()]
        logvars = [v[1] for v in encodings.values()]
        joint_mu, _ = _product_of_experts(mus, logvars)
        z = joint_mu  # deterministic inference

        out: dict[str, torch.Tensor] = {}
        for m in target_mods:
            # Use mask from batch if available (e.g. paired val data), otherwise
            # generate full-length trajectories for trajectory modalities.
            mask = batch.get(m, {}).get("mask") if m in batch else None
            out[m] = self.decoders[m](z, mask=mask)
        return out

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
