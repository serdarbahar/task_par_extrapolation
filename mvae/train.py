"""
Train the MVAE baseline.

Usage:
    python train.py --config configs/default.yaml
    python train.py --config configs/default.yaml data.data_root=/abs/path/to/lerobot

OmegaConf-style CLI overrides are accepted as positional ``key=value`` pairs.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from omegaconf import OmegaConf

from datamodule import XArmTaskDataModule
from lit_module import LitMVAE


def _parse_cli() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description="Train the MVAE baseline.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    return parser.parse_known_args()


def main():
    args, overrides = _parse_cli()

    base = OmegaConf.load(args.config)
    cli = OmegaConf.from_dotlist(overrides)
    cfg = OmegaConf.merge(base, cli)

    pl.seed_everything(int(cfg.seed), workers=True)

    # ---- data ----
    dm = XArmTaskDataModule(
        data_root=str(cfg.data.data_root),
        seq_len=int(cfg.data.seq_len),
        batch_size=int(cfg.data.batch_size),
        paux=float(cfg.data.paux),
        val_split=float(cfg.data.val_split),
        seed=int(cfg.seed),
        num_workers=int(cfg.data.num_workers),
        variant=str(cfg.data.get("variant", "sim")),
        mask_prob=float(cfg.data.get("mask_prob", 0.0)),
    )

    # ---- model ----
    model_cfg = OmegaConf.to_container(cfg.model, resolve=True)
    # Keep seq_len consistent with data.seq_len.
    model_cfg["seq_len"] = int(cfg.data.seq_len) # type: ignore
    lit = LitMVAE(model_cfg=model_cfg, lr=float(cfg.optim.lr), weight_decay=float(cfg.optim.weight_decay)) # type: ignore

    # ---- output dir ----
    out_dir = Path(cfg.output_dir) / cfg.exp_name
    out_dir.mkdir(parents=True, exist_ok=True)
    # Persist resolved config alongside the run for reproducibility.
    with open(out_dir / "config.resolved.yaml", "w") as f:
        OmegaConf.save(cfg, f)

    # ---- callbacks / loggers ----
    ckpt = ModelCheckpoint(
        dirpath=str(out_dir / "checkpoints"),
        filename="best-{epoch:03d}-{val/fwd_traj_rmse:.4f}",
        monitor="val/fwd_traj_rmse",
        mode="min",
        save_top_k=1,
        save_last=True,
    )
    csv_logger = CSVLogger(save_dir=str(out_dir), name="logs", flush_logs_every_n_steps=50)

    trainer = pl.Trainer(
        accelerator=cfg.trainer.accelerator,
        devices=cfg.trainer.devices,
        max_epochs=int(cfg.trainer.max_epochs),
        precision=cfg.trainer.precision,
        gradient_clip_val=cfg.trainer.gradient_clip_val,
        log_every_n_steps=int(cfg.trainer.log_every_n_steps),
        check_val_every_n_epoch=int(cfg.trainer.check_val_every_n_epoch),
        callbacks=[ckpt],
        logger=csv_logger,
        default_root_dir=str(out_dir),
        deterministic=False,
    )

    trainer.fit(lit, datamodule=dm)
    trainer.test(lit, datamodule=dm, ckpt_path="best")


if __name__ == "__main__":
    main()
