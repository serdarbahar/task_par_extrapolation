"""
Flexible inference with a trained (typically masked-trained) MVAE checkpoint.

The masked-training mode trains the encoder to encode a trajectory from a
random subset of timesteps. At inference, you can choose ANY subset of
forward-trajectory timesteps to show the encoder, and the model will generate
the corresponding full inverse trajectory.

This script:
    1. Loads a checkpoint + config.
    2. Pulls one batch from the paired-test dataloader.
    3. For each observation pattern (1 frame / 10 / 50 / full / task-only),
       generates the inverse trajectory and reports RMSE vs ground truth.
    4. Saves the predicted inverse trajectories under
       <output_dir>/<exp_name>/inference/.

Usage:
    python infer.py --config configs/sim_masked.yaml
    python infer.py --config configs/sim_masked.yaml --ckpt runs/mvae_sim_masked/checkpoints/last.ckpt
    python infer.py --config configs/sim_masked.yaml --sample_idx 3

It is intentionally short — copy the `predict_inverse` helper into your own
notebook/eval script and pass any spec accepted by `make_obs_mask` to
`observed=` (int, float, list of indices, or bool tensor).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from datamodule import TEST_SPLIT_NAMES, XArmTaskDataModule, make_obs_mask
from lit_module import LitMVAE
from mvae import MOD_FWD, MOD_INV, MOD_TASK


# --------------------------------------------------------------------- helper

def predict_inverse(model, sample: dict, observed) -> torch.Tensor:
    """Generate the inverse trajectory for a paired sample with a custom
    forward-observation pattern.

    Args:
        model: the underlying ``MVAE`` (not the LitMVAE wrapper).
        sample: paired-test batch dict — keys ``fwd_traj``, ``inv_traj``,
            ``task_param`` each with ``data`` + ``mask``.
        observed: any spec accepted by :func:`datamodule.make_obs_mask`. Pass
            ``None`` to see the full trajectory (equivalent to unmasked
            inference); pass ``0`` for task-only inference.

    Returns:
        (B, T, J) predicted inverse trajectory.
    """
    fwd_pad_mask = sample[MOD_FWD]["mask"]

    # Task-only special case: encoder sees no forward timesteps at all, so we
    # drop the forward modality from the conditioning set entirely (cleaner
    # than passing an all-False obs_mask).
    if isinstance(observed, int) and observed == 0:
        cond = {
            MOD_FWD: {"data": None, "mask": fwd_pad_mask},
            MOD_INV: {"data": None, "mask": sample[MOD_INV]["mask"]},
            MOD_TASK: sample[MOD_TASK],
        }
    else:
        obs_mask = make_obs_mask(fwd_pad_mask, observed)
        cond = {
            MOD_FWD: {
                "data": sample[MOD_FWD]["data"],
                "mask": fwd_pad_mask,
                "obs_mask": obs_mask,
            },
            MOD_INV: {"data": None, "mask": sample[MOD_INV]["mask"]},
            MOD_TASK: sample[MOD_TASK],
        }

    return model.cross_generate(cond, target_mods=[MOD_INV])[MOD_INV]


def _per_sample_rmse_deg(
    pred: torch.Tensor,
    gt: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Per-sample RMSE in degrees.

    For each sample i, the RMSE is computed over its own valid (t, j) entries
    only (so a sample whose padding starts earlier doesn't get an unfair
    weighting), and the result is converted from radians to degrees. The
    returned tensor has shape ``(B,)`` so the caller can report
    ``mean ± std`` across the N test trajectories — never a single global
    scalar over the whole batch.

    Args:
        pred: (B, T, J) predicted trajectory.
        gt:   (B, T, J) ground-truth trajectory.
        mask: (B, T)    bool padding mask, True at valid timesteps.

    Returns:
        (B,) float tensor of per-sample RMSEs in degrees.
    """
    sq = (pred - gt).pow(2)                                       # (B, T, J)
    m = mask.unsqueeze(-1).to(sq.dtype)                           # (B, T, 1)
    sum_sq_per = (sq * m).sum(dim=(1, 2))                         # (B,)
    n_valid_per = mask.sum(dim=1).to(sq.dtype) * sq.shape[-1]     # (B,)
    rmse_rad = sum_sq_per.div(n_valid_per.clamp(min=1.0)).sqrt()  # (B,)
    return rmse_rad * (180.0 / math.pi)


# --------------------------------------------------------------------- main

def _parse_cli():
    p = argparse.ArgumentParser(description="Flexible inference with an MVAE checkpoint.")
    p.add_argument("--config", required=True)
    p.add_argument("--ckpt", default=None,
                   help="Path to a .ckpt file. If omitted, autodiscovers under runs/<exp_name>/checkpoints/.")
    p.add_argument("--sample_idx", type=int, default=0,
                   help="Index into the paired-test batch to focus on for printed metrics.")
    return p.parse_known_args()


def _autodiscover_ckpt(run_dir: Path) -> Path:
    ckpt_dir = run_dir / "checkpoints"
    best = sorted(glob.glob(str(ckpt_dir / "best-*.ckpt")), key=os.path.getmtime, reverse=True)
    if best:
        return Path(best[0])
    last = ckpt_dir / "last.ckpt"
    if last.is_file():
        return last
    raise FileNotFoundError(f"No checkpoints under {ckpt_dir}")


def main():
    args, overrides = _parse_cli()
    cfg = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(overrides))

    run_dir = Path(cfg.output_dir) / cfg.exp_name
    ckpt_path = Path(args.ckpt) if args.ckpt else _autodiscover_ckpt(run_dir)
    print(f"[infer.py] checkpoint: {ckpt_path}")

    # Load model.
    lit = LitMVAE.load_from_checkpoint(str(ckpt_path), map_location="cpu")
    lit.eval()
    model = lit.model

    # Build the test dataloaders. We DO NOT want random masking during inference
    # (we control obs_mask ourselves), so override mask_prob to 0.0.
    dm = XArmTaskDataModule(
        data_root=str(cfg.data.data_root),
        seq_len=int(cfg.data.seq_len),
        batch_size=30,
        paux=float(cfg.data.paux),
        val_split=float(cfg.data.val_split),
        seed=int(cfg.seed),
        num_workers=0,
        variant=str(cfg.data.get("variant", "sim")),
        mask_prob=0.0,
    )
    dm.setup(stage="test")
    loaders = dm.test_dataloader()
    paired_test_loader = loaders[TEST_SPLIT_NAMES.index("test")]

    # Pull the first batch (paired test set).
    batch = next(iter(paired_test_loader))
    B, T, J = batch[MOD_FWD]["data"].shape
    print(f"[infer.py] paired-test batch: B={B}, T={T}, J={J}")

    # Observation patterns to demo. Edit / extend at will.
    patterns = {
        "task_only":     0,                                     # no fwd at all
        "first_frame":   [0],                                   # one observation
        "midpoint":      [T // 2],                              # one frame in the middle
        "start_and_end": [0, T - 1],                            # both endpoints
        "ten_uniform":   torch.linspace(0, T - 1, 10).round().long().tolist(),
        "fifty_uniform": torch.linspace(0, T - 1, 50).round().long().tolist(),
        "half_bernoulli": 0.5,                                  # random 50%
        "full":          None,                                  # all timesteps
    }

    gt_inv = batch[MOD_INV]["data"]
    inv_mask = batch[MOD_INV]["mask"]
    N = gt_inv.shape[0]

    out_dir = run_dir / "inference"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, dict] = {}
    print()
    header = (
        f"{'pattern':<18s} {'#obs':>6s}   "
        f"{'mean ± std (deg)':>20s}   {f'sample-{args.sample_idx}':>10s}    "
        f"{'min':>7s}   {'max':>7s}"
    )
    print(header)
    print("-" * len(header))

    with torch.no_grad():
        for name, spec in patterns.items():
            pred = predict_inverse(model, batch, spec)
            rmse_per_sample = _per_sample_rmse_deg(pred, gt_inv, inv_mask)   # (N,)

            rmse_mean = float(rmse_per_sample.mean().item())
            # Use unbiased=True (N-1 denominator) — standard "sample std" reported
            # in the paper's tables. When N<=1 the std is NaN; guard for that.
            rmse_std = float(rmse_per_sample.std(unbiased=True).item()) if N > 1 else 0.0
            rmse_min = float(rmse_per_sample.min().item())
            rmse_max = float(rmse_per_sample.max().item())
            rmse_i = float(rmse_per_sample[args.sample_idx].item())

            # Count observed timesteps for sample-0 (representative).
            if isinstance(spec, int) and spec == 0:
                n_obs = 0
            elif spec is None:
                n_obs = int(batch[MOD_FWD]["mask"][0].sum().item())
            else:
                tmp = make_obs_mask(batch[MOD_FWD]["mask"][:1], spec)
                n_obs = int(tmp[0].sum().item())

            print(
                f"{name:<18s} {n_obs:>6d}   "
                f"{rmse_mean:>8.4f} ± {rmse_std:>7.4f}   {rmse_i:>10.4f}    "
                f"{rmse_min:>7.4f}   {rmse_max:>7.4f}"
            )
            summary[name] = {
                "n": int(N),
                "n_obs": int(n_obs),
                "rmse_deg_mean": rmse_mean,
                "rmse_deg_std": rmse_std,
                "rmse_deg_min": rmse_min,
                "rmse_deg_max": rmse_max,
                "rmse_deg_per_sample": [float(x) for x in rmse_per_sample.tolist()],
            }

            # Save the full (B, T, J) prediction so the user can inspect/plot.
            np.save(out_dir / f"pred_inv_{name}.npy", pred.cpu().numpy())

    print(f"\n(reported over N={N} paired-test trajectories; std is sample std, N-1)")

    # Save GT for convenience.
    np.save(out_dir / "gt_inv.npy", gt_inv.cpu().numpy())
    np.save(out_dir / "gt_fwd.npy", batch[MOD_FWD]["data"].cpu().numpy())

    with open(out_dir / "rmse_by_pattern.json", "w") as f:
        json.dump(summary, f, indent=2)

    print()
    print(f"[infer.py] predictions saved to {out_dir}")


if __name__ == "__main__":
    main()