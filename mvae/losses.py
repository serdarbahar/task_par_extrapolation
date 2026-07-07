"""
Losses for the MVAE training objective.

* `optimal_sigma_nll` — σ-VAE reconstruction (Rybkin et al. 2021):
    σ² is set to the analytic MLE per-batch (= mean squared error), giving
        log p(x) = -((x - x̂)² / σ²)/2 - log σ - 0.5·log(2π).
    Variance is *not* learned; this is the "calibrated decoder" trick that
    keeps reconstruction and KL terms on comparable scales without hand-tuned β.

* `kl_to_unit_gaussian` — closed-form KL(N(μ, σ²) ∥ N(0, I)).

Both functions support an optional per-sequence boolean mask so that padded
timesteps contribute neither to σ̂² nor to the NLL.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _softclip(x: torch.Tensor, min_val: float) -> torch.Tensor:
    """Smooth lower bound — x is clamped so it is at least `min_val`.

    This is the softplus-based clip from Rybkin et al.; avoids hard non-differentiability.
    """
    return min_val + F.softplus(x - min_val)


def optimal_sigma_nll(
    x_hat: torch.Tensor,
    x: torch.Tensor,
    mask: torch.Tensor | None = None,
    log_sigma_min: float = -6.0,
) -> torch.Tensor:
    """
    σ-VAE Gaussian NLL with analytic optimal sigma.

    Args:
        x_hat: predicted mean, same shape as `x`.
        x:     ground truth.
        mask:  optional bool tensor matching `x.shape[:-1]` (i.e. masking over
               sequence/batch dims, never the feature dim). True = include.
        log_sigma_min: softclip lower bound on log σ for stability.

    Returns:
        Scalar NLL averaged over the batch and summed over feature/time dims
        (i.e. the standard ELBO reconstruction term, batch-averaged).
    """
    assert x_hat.shape == x.shape, f"shape mismatch: {x_hat.shape} vs {x.shape}"
    sq = (x_hat - x).pow(2)

    if mask is None:
        # Treat every element as valid.
        sigma_sq = sq.mean()
        log_sigma = 0.5 * sigma_sq.clamp(min=1e-12).log()
        log_sigma = _softclip(log_sigma, log_sigma_min)
        nll_per_elem = 0.5 * sq * torch.exp(-2.0 * log_sigma) + log_sigma + 0.5 * math.log(2.0 * math.pi)
        return nll_per_elem.sum(dim=tuple(range(1, nll_per_elem.ndim))).mean()

    # Mask covers the leading dims; broadcast over the trailing feature dim.
    while mask.ndim < sq.ndim:
        mask = mask.unsqueeze(-1)
    mask_f = mask.to(sq.dtype)
    masked_sq = sq * mask_f
    feat_dim = sq.shape[-1]
    n_valid = mask_f.sum() * feat_dim  # number of valid scalar elements

    sigma_sq = masked_sq.sum() / n_valid.clamp(min=1.0)
    log_sigma = 0.5 * sigma_sq.clamp(min=1e-12).log()
    log_sigma = _softclip(log_sigma, log_sigma_min)

    nll_per_elem = (
        0.5 * masked_sq * torch.exp(-2.0 * log_sigma)
        + (log_sigma + 0.5 * math.log(2.0 * math.pi)) * mask_f
    )
    # Sum over time + features per sample, mean over batch.
    return nll_per_elem.sum(dim=tuple(range(1, nll_per_elem.ndim))).mean()


def kl_to_unit_gaussian(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """
    KL(N(mu, exp(logvar)) || N(0, I)), summed over latent dim, averaged over batch.
    """
    # -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
    return -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).sum(dim=-1).mean()
