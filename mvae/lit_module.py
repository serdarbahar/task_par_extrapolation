"""
PyTorch Lightning module wrapping the MVAE.

The test step iterates THREE dataloaders (held-out test, aux, paired-train) and
emits the same suite of metrics with a split-specific prefix:

    {test, aux, paired}/loss
    {test, aux, paired}/recon
    {test, aux, paired}/kl
    {test, aux, paired}/fwd_traj_rmse              -- (fwd, task) -> fwd
    {test, aux, paired}/fwd_traj_task_only_rmse    -- (task) -> fwd
    {test, aux, paired}/inv_traj_rmse              -- (fwd, task) -> inv  [cross-modal extrapolation]
    {test, aux, paired}/inv_traj_task_only_rmse    -- (task) -> inv

Inverse-related metrics are skipped on aux batches because the auxiliary set
has no ground-truth inverse trajectories.
"""

from __future__ import annotations

import math
import os
from typing import Any

import lightning.pytorch as pl
import numpy as np
import torch
from torch import optim

from mvae import MOD_FWD, MOD_INV, MOD_TASK, MVAE
from datamodule import TEST_SPLIT_NAMES


def _masked_rmse(x_hat: torch.Tensor, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """RMSE averaged over valid (B, T) entries and across the feature dim."""
    sq = (x_hat - x).pow(2)
    if mask is None:
        return sq.mean().sqrt()
    m = mask.unsqueeze(-1).to(sq.dtype)
    n = m.sum() * sq.shape[-1]
    return (sq * m).sum().div(n.clamp(min=1.0)).sqrt()


class LitMVAE(pl.LightningModule):
    """
    Args:
        model_cfg: dict of kwargs passed to ``MVAE.__init__``.
        lr:        learning rate for AdamW.
        weight_decay: weight decay for AdamW.
    """

    def __init__(self, model_cfg: dict[str, Any], lr: float = 5e-4, weight_decay: float = 1e-3):
        super().__init__()
        self.save_hyperparameters()
        self.model = MVAE(**model_cfg)
        self.lr = lr
        self.weight_decay = weight_decay
        self.exp_name = None

    def set_exp_name(self, exp_name: str) -> None:
        """Called by test.py after parsing the config to extract exp_name."""
        self.exp_name = exp_name

    # --------------------------------------------------------------- train
    def training_step(self, batch, batch_idx):
        out = self.model.compute_loss(batch)
        bs = self._batch_size(batch)
        self.log("train/loss", out["loss"], batch_size=bs, prog_bar=True, on_step=False, on_epoch=True)
        self.log("train/recon", out["recon"], batch_size=bs, on_step=False, on_epoch=True)
        self.log("train/kl", out["kl"], batch_size=bs, on_step=False, on_epoch=True)
        for k, v in out.items():
            if k.startswith("recon_"):
                self.log(f"train/{k}", v, batch_size=bs, on_step=False, on_epoch=True)
        return out["loss"]

    # ----------------------------------------------------------------- val
    def validation_step(self, batch, batch_idx):
        out = self.model.compute_loss(batch)
        bs = self._batch_size(batch)
        self.log("val/loss", out["loss"], batch_size=bs, prog_bar=True)
        self.log("val/recon", out["recon"], batch_size=bs)
        self.log("val/kl", out["kl"], batch_size=bs)

        cond = {
            MOD_FWD: batch[MOD_FWD],
            MOD_INV: {"data": None, "mask": batch[MOD_INV]["mask"]},
            MOD_TASK: batch[MOD_TASK],
        }
        gen = self.model.cross_generate(cond, target_mods=[MOD_FWD])
        rmse = _masked_rmse(gen[MOD_FWD], batch[MOD_FWD]["data"], batch[MOD_FWD]["mask"])
        self.log("val/fwd_traj_rmse", rmse, batch_size=bs, prog_bar=True)

        cond = {
            MOD_FWD: {"data": None, "mask": batch[MOD_FWD]["mask"]},
            MOD_INV: {"data": None, "mask": batch[MOD_INV]["mask"]},
            MOD_TASK: batch[MOD_TASK],
        }
        gen2 = self.model.cross_generate(cond, target_mods=[MOD_FWD])
        rmse2 = _masked_rmse(gen2[MOD_FWD], batch[MOD_FWD]["data"], batch[MOD_FWD]["mask"])
        self.log("val/fwd_traj_task_only_rmse", rmse2, batch_size=bs, prog_bar=True)

        return out["loss"]

    # ----------------------------------------------------------------- test
    def test_step(self, batch, batch_idx, dataloader_idx: int = 0):
        """Dispatch on `dataloader_idx` to pick the right split prefix.

        The dataloader order is fixed by `XArmTaskDataModule.test_dataloader`
        and exported as `TEST_SPLIT_NAMES`. Inverse metrics are emitted only
        when the batch carries GT inverse data (i.e. NOT for the aux split).
        """
        prefix = TEST_SPLIT_NAMES[dataloader_idx]
        self._log_split_metrics(batch, prefix=prefix)
        # Lightning still requires a return for test_step in some versions.
        self._save_split_trajectories(batch, batch_idx, prefix=prefix)
        return None

    # ----------------------------------------------- helper: per-split metrics
    def _log_split_metrics(self, batch: dict, prefix: str) -> None:
        bs = self._batch_size(batch)
        has_inv = batch[MOD_INV].get("data") is not None
        # Every test-time .log() must suppress Lightning's automatic dataloader-
        # idx suffix; we encode the split in the metric name explicitly.
        log = lambda k, v: self.log(f"{prefix}/{k}", v, batch_size=bs, add_dataloader_idx=False)

        # --- ELBO terms (compute_loss handles missing modalities natively).
        out = self.model.compute_loss(batch)
        log("loss", out["loss"])
        log("recon", out["recon"])
        log("kl", out["kl"])

        # --- forward generation: (fwd, task) -> fwd  [auto-encoding]
        cond_fwd = {
            MOD_FWD: batch[MOD_FWD],
            MOD_INV: {"data": None, "mask": batch[MOD_INV].get("mask")},
            MOD_TASK: batch[MOD_TASK],
        }
        gen = self.model.cross_generate(cond_fwd, target_mods=[MOD_FWD])
        log("fwd_traj_rmse",
            _masked_rmse(gen[MOD_FWD], batch[MOD_FWD]["data"], batch[MOD_FWD]["mask"]))

        # --- forward generation: (task) -> fwd  [task-only]
        cond_fwd_task = {
            MOD_FWD: {"data": None, "mask": batch[MOD_FWD]["mask"]},
            MOD_INV: {"data": None, "mask": batch[MOD_INV].get("mask")},
            MOD_TASK: batch[MOD_TASK],
        }
        gen = self.model.cross_generate(cond_fwd_task, target_mods=[MOD_FWD])
        log("fwd_traj_task_only_rmse",
            _masked_rmse(gen[MOD_FWD], batch[MOD_FWD]["data"], batch[MOD_FWD]["mask"]))

        # --- inverse metrics require GT inverse; skip for aux batches.
        if not has_inv:
            return

        # (fwd, task) -> inv  [cross-modal extrapolation; THE metric for the paper's task]
        cond_inv = {
            MOD_FWD: batch[MOD_FWD],
            MOD_INV: {"data": None, "mask": batch[MOD_INV]["mask"]},
            MOD_TASK: batch[MOD_TASK],
        }
        gen = self.model.cross_generate(cond_inv, target_mods=[MOD_INV])
        log("inv_traj_rmse",
            _masked_rmse(gen[MOD_INV], batch[MOD_INV]["data"], batch[MOD_INV]["mask"]))

        # (task) -> inv  [task-only generation]
        cond_inv_task = {
            MOD_FWD: {"data": None, "mask": batch[MOD_FWD]["mask"]},
            MOD_INV: {"data": None, "mask": batch[MOD_INV]["mask"]},
            MOD_TASK: batch[MOD_TASK],
        }
        gen_cond = self.model.cross_generate(cond_inv_task, target_mods=[MOD_INV])
        log("inv_traj_task_only_rmse",
            _masked_rmse(gen_cond[MOD_INV], batch[MOD_INV]["data"], batch[MOD_INV]["mask"]))
        
        
    def _save_split_trajectories(self, batch: dict, batch_idx: int, prefix: str) -> None:
        """Generates and saves ground-truth and predicted trajectories to disk."""

        if prefix != "test":
            return

        has_inv = batch[MOD_INV].get("data") is not None
        
        # Define a save directory (using lightning logger directory if available)
        save_dir = "saved_trajectories"
        if self.logger and hasattr(self.logger, "log_dir") and self.logger.log_dir:
            save_dir = os.path.join(self.logger.log_dir, "trajectories")
            
        os.makedirs(save_dir, exist_ok=True)

        # --- 2. Inverse generation: only if GT inverse exists
        if not has_inv:
            return

        # (fwd, task) -> inv
        cond_inv = {
            MOD_FWD: batch[MOD_FWD],
            MOD_INV: {"data": None, "mask": batch[MOD_INV]["mask"]},
            MOD_TASK: batch[MOD_TASK],
        }
        gen_inv = self.model.cross_generate(cond_inv, target_mods=[MOD_INV])
        pred_inv_from_fwd = gen_inv[MOD_INV].detach().cpu().numpy()

        # (task) -> inv
        cond_inv_task = {
            MOD_FWD: {"data": None, "mask": batch[MOD_FWD]["mask"]},
            MOD_INV: {"data": None, "mask": batch[MOD_INV]["mask"]},
            MOD_TASK: batch[MOD_TASK],
        }
        gen_inv_task = self.model.cross_generate(cond_inv_task, target_mods=[MOD_INV])
        pred_inv_task_only = gen_inv_task[MOD_INV].detach().cpu().numpy()

        np.save(os.path.join(save_dir, f"{self.exp_name}_{prefix}_pred_inv_from_fwd.npy"), 
                pred_inv_from_fwd)
        np.save(os.path.join(save_dir, f"{self.exp_name}_{prefix}_pred_inv_task_only.npy"), 
                pred_inv_task_only)
        

    # ------------------------------------------------------------ optimizer
    def configure_optimizers(self):
        return optim.AdamW(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _batch_size(batch: dict) -> int:
        for v in batch.values():
            if v.get("data") is not None:
                return v["data"].shape[0]
        return 1

    # ------------------------------------------------------------ logging
    def on_fit_start(self) -> None:
        n = self.model.num_parameters()
        self.print(f"[LitMVAE] trainable parameters: {n:,}")