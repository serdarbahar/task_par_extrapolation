"""
Plot generated trajectories against ground truth for the test workflow.

For each of the three test splits (`test`, `aux`, `paired`), this module saves
one PNG per sample showing all 8 joint dimensions over time, overlaying:

    * ground-truth trajectory                              (solid black)
    * model output conditioned on (own modality + task)    (dashed blue)
    * model output conditioned on (task only)              (dashed orange)

For the `aux` split the inverse-direction plot is skipped because the auxiliary
samples carry no ground-truth inverse trajectory.

Files land under:

    <out_dir>/plots/<split>/forward_<idx:03d>.png
    <out_dir>/plots/<split>/inverse_<idx:03d>.png

Imported by ``test.py``; nothing here is run automatically.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import torch

from datamodule import TEST_SPLIT_NAMES
from mvae import MOD_FWD, MOD_INV, MOD_TASK


# 8 joint dim labels in the order they appear in the action vector.
JOINT_NAMES = [
    "Joint 1", "Joint 2", "Joint 3", "Joint 4",
    "Joint 5", "Joint 6", "Joint 7",
]


# --------------------------------------------------------------------- helpers


def _condition_dict(batch: dict, condition_on: set[str]) -> dict:
    """Build the cross_generate `cond` dict that keeps only the requested modalities."""
    return {
        m: (
            batch[m]
            if m in condition_on
            else {"data": None, "mask": batch[m].get("mask")}
        )
        for m in (MOD_FWD, MOD_INV, MOD_TASK)
    }


@torch.no_grad()
def _generate(model, batch: dict, target_mod: str, condition_on: set[str]) -> torch.Tensor:
    cond = _condition_dict(batch, condition_on)
    return model.cross_generate(cond, target_mods=[target_mod])[target_mod]


def _masked_rmse(x_hat: torch.Tensor, x: torch.Tensor, mask: torch.Tensor | None) -> float:
    """Scalar RMSE for one sample with optional time mask."""
    sq = (x_hat - x).pow(2)
    if mask is None:
        return float(sq.mean().sqrt())
    m = mask.unsqueeze(-1).to(sq.dtype)
    n = m.sum() * sq.shape[-1]
    return float((sq * m).sum().div(n.clamp(min=1.0)).sqrt())


def _plot_sample(
    gt: torch.Tensor,
    pred_full: torch.Tensor,
    pred_task: torch.Tensor,
    mask: torch.Tensor | None,
    out_path: Path,
    title: str,
    label_full: str,
    label_task: str,
    rmse_full: float,
    rmse_task: float,
) -> None:
    """Render one 8-joint subplot grid for a single sample and save to `out_path`."""
    import matplotlib.pyplot as plt  # local import so import-time matplotlib is opt-in

    T = gt.shape[0]
    t = list(range(T))

    fig, axes = plt.subplots(4, 2, figsize=(10, 9), constrained_layout=True, sharex=True)
    for j, ax in enumerate(axes.flatten()):
        if j >= gt.shape[1]:
            ax.axis("off")
            continue
        ax.plot(t, gt[:, j].cpu().numpy(),
                color="black", linewidth=1.6, label="GT", zorder=3)
        ax.plot(t, pred_full[:, j].cpu().numpy(),
                color="tab:blue", linewidth=1.2, linestyle="--",
                label=label_full, zorder=2)
        ax.plot(t, pred_task[:, j].cpu().numpy(),
                color="tab:orange", linewidth=1.2, linestyle="--",
                label=label_task, zorder=2)

        # Shade masked-out region if any timesteps were padding.
        if mask is not None:
            valid = mask.bool().cpu().numpy()
            if not valid.all():
                first_pad = int(valid.argmin()) if valid.any() else 0
                ax.axvspan(first_pad, T - 1, alpha=0.08, color="gray")

        ax.set_title(JOINT_NAMES[j], fontsize=9)
        ax.tick_params(axis="both", labelsize=8)
        ax.grid(True, alpha=0.25, linewidth=0.5)
        if j == 0:
            ax.legend(fontsize=8, loc="best", framealpha=0.85)
        if j >= 6:
            ax.set_xlabel("timestep", fontsize=8)

    fig.suptitle(
        f"{title}\n"
        f"RMSE: {label_full} = {rmse_full:.4f}   |   {label_task} = {rmse_task:.4f}",
        fontsize=10,
    )
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------- public


def save_test_plots(
    lit_module,
    datamodule,
    out_dir: Path | str,
    max_per_split: int = 10,
) -> None:
    """Iterate the three test dataloaders and save GT-vs-prediction PNGs per sample.

    Args:
        lit_module:   the trained ``LitMVAE`` (already in eval mode).
        datamodule:   the configured ``XArmTaskDataModule`` (``setup()`` called).
        out_dir:      run directory under which a ``plots/`` subdir is created.
        max_per_split: cap on how many samples to render per split. Set to 0 to skip.
    """
    if max_per_split <= 0:
        return

    import matplotlib
    matplotlib.use("Agg")

    model = lit_module.model
    model.eval()

    plots_root = Path(out_dir) / "plots"
    plots_root.mkdir(parents=True, exist_ok=True)

    loaders = datamodule.test_dataloader()
    assert len(loaders) == len(TEST_SPLIT_NAMES), \
        f"expected {len(TEST_SPLIT_NAMES)} test dataloaders, got {len(loaders)}"

    print(f"[plotting] saving up to {max_per_split} samples per split under {plots_root}")

    for split_idx, split_name in enumerate(TEST_SPLIT_NAMES):
        split_dir = plots_root / split_name
        split_dir.mkdir(exist_ok=True)

        sample_idx = 0
        for batch in loaders[split_idx]:
            if sample_idx >= max_per_split:
                break

            bs = batch[MOD_FWD]["data"].shape[0]
            has_inv = batch[MOD_INV].get("data") is not None

            # Forward generations (cond = {fwd,task} and cond = {task}).
            fwd_full = _generate(model, batch, MOD_FWD, {MOD_FWD, MOD_TASK})
            fwd_task = _generate(model, batch, MOD_FWD, {MOD_TASK})

            # Inverse generations: cross-modal (the paper's task) and task-only.
            inv_full = inv_task = None
            if has_inv:
                inv_full = _generate(model, batch, MOD_INV, {MOD_FWD, MOD_TASK})
                inv_task = _generate(model, batch, MOD_INV, {MOD_TASK})

            for i in range(bs):
                if sample_idx >= max_per_split:
                    break

                fwd_mask_i = batch[MOD_FWD]["mask"][i]
                fwd_gt_i = batch[MOD_FWD]["data"][i]
                _plot_sample(
                    gt=fwd_gt_i,
                    pred_full=fwd_full[i],
                    pred_task=fwd_task[i],
                    mask=fwd_mask_i,
                    out_path=split_dir / f"forward_{sample_idx:03d}.png",
                    title=f"[{split_name}]  sample {sample_idx}  —  forward trajectory",
                    label_full="(fwd, task) → fwd",
                    label_task="(task) → fwd",
                    rmse_full=_masked_rmse(fwd_full[i], fwd_gt_i, fwd_mask_i),
                    rmse_task=_masked_rmse(fwd_task[i], fwd_gt_i, fwd_mask_i),
                )

                if has_inv:
                    inv_mask_i = batch[MOD_INV]["mask"][i]
                    inv_gt_i = batch[MOD_INV]["data"][i]
                    _plot_sample(
                        gt=inv_gt_i,
                        pred_full=inv_full[i],
                        pred_task=inv_task[i],
                        mask=inv_mask_i,
                        out_path=split_dir / f"inverse_{sample_idx:03d}.png",
                        title=f"[{split_name}]  sample {sample_idx}  —  inverse trajectory",
                        label_full="(fwd, task) → inv",
                        label_task="(task) → inv",
                        rmse_full=_masked_rmse(inv_full[i], inv_gt_i, inv_mask_i),
                        rmse_task=_masked_rmse(inv_task[i], inv_gt_i, inv_mask_i),
                    )

                sample_idx += 1

        print(f"  [{split_name}] saved {sample_idx} sample(s) to {split_dir}")