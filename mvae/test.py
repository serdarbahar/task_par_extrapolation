"""
Run test-set evaluation on a trained checkpoint, without training.

Usage:
    # Explicit checkpoint:
    python test.py --config configs/default.yaml --ckpt runs/exp/checkpoints/best-xyz.ckpt

    # Auto-discover the best checkpoint under runs/<exp_name>/checkpoints/:
    python test.py --config configs/default.yaml

    # Disable plotting:
    python test.py --config configs/default.yaml --max_plots 0

    # Plot more samples per split:
    python test.py --config configs/default.yaml --max_plots 30

OmegaConf-style CLI overrides are accepted as positional ``key=value`` pairs,
exactly the same as in ``train.py``:
    python test.py --config configs/default.yaml data.batch_size=64

The resolved metrics are printed to stdout and also written to
``<output_dir>/<exp_name>/test_metrics.json`` so they can be picked up by
downstream analysis scripts.

After ``trainer.test()`` finishes, per-sample GT-vs-prediction plots are saved
under ``<output_dir>/<exp_name>/plots/<split>/{forward,inverse}_<idx>.png``
for each of the three test splits. Use ``--max_plots`` to control how many.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import lightning.pytorch as pl
from omegaconf import OmegaConf

from datamodule import XArmTaskDataModule
from lit_module import LitMVAE
from plotting import save_test_plots


def _parse_cli() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description="Evaluate a trained MVAE checkpoint.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument(
        "--ckpt",
        default=None,
        help=(
            "Path to a Lightning checkpoint (.ckpt). If omitted, the script "
            "looks for the most recent best-*.ckpt under runs/<exp_name>/checkpoints/."
        ),
    )
    parser.add_argument(
        "--split",
        choices=["test", "val"],
        default="test",
        help="Which dataloader to evaluate on. 'test' (default) runs test_step "
        "across the three test dataloaders; 'val' runs validation_step.",
    )
    parser.add_argument(
        "--max_plots",
        type=int,
        default=10,
        help="Number of samples to plot per test split. Set to 0 to disable plotting. "
        "Plots are only generated when --split=test (validation_step does not "
        "produce per-sample test loaders).",
    )
    return parser.parse_known_args()


def _autodiscover_ckpt(run_dir: Path) -> Path:
    """Find the most recently-modified best-*.ckpt under <run_dir>/checkpoints/."""
    ckpt_dir = run_dir / "checkpoints"
    candidates = sorted(
        glob.glob(str(ckpt_dir / "best-*.ckpt")),
        key=os.path.getmtime,
        reverse=True,
    )
    if not candidates:
        # Fall back to 'last.ckpt' if no best-* file exists.
        last = ckpt_dir / "last.ckpt"
        if last.is_file():
            return last
        raise FileNotFoundError(
            f"No checkpoints found under {ckpt_dir}. "
            f"Either train first, or pass --ckpt explicitly."
        )
    return Path(candidates[0])


def main() -> None:
    args, overrides = _parse_cli()

    base = OmegaConf.load(args.config)
    cli = OmegaConf.from_dotlist(overrides)
    cfg = OmegaConf.merge(base, cli)

    pl.seed_everything(int(cfg.seed), workers=True)

    # ---- locate the checkpoint --------------------------------------------
    run_dir = Path(cfg.output_dir) / cfg.exp_name
    if args.ckpt:
        ckpt_path = Path(args.ckpt)
    else:
        ckpt_path = _autodiscover_ckpt(run_dir)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    print(f"[test.py] using checkpoint: {ckpt_path}")

    # ---- data --------------------------------------------------------------
    dm = XArmTaskDataModule(
        data_root=str(cfg.data.data_root),
        seq_len=int(cfg.data.seq_len),
        batch_size=200, #int(cfg.data.batch_size), # avoid partial batches for cleaner metrics
        paux=float(cfg.data.paux),
        val_split=float(cfg.data.val_split),
        seed=int(cfg.seed),
        num_workers=int(cfg.data.num_workers),
        variant=str(cfg.data.get("variant", "sim")),
        mask_prob=float(cfg.data.get("mask_prob", 0.0)),
    )
    dm.setup(stage="test")

    # ---- model -------------------------------------------------------------
    # `load_from_checkpoint` restores the saved hparams (including model_cfg) so we
    # don't need to re-supply them from the YAML — the training-time architecture wins.
    lit = LitMVAE.load_from_checkpoint(str(ckpt_path), map_location="cpu")
    lit.set_exp_name(cfg.exp_name)
    lit.eval()

    # ---- trainer (no training, just evaluation) ----------------------------
    trainer = pl.Trainer(
        accelerator=cfg.trainer.accelerator,
        devices=cfg.trainer.devices,
        precision=cfg.trainer.precision,
        logger=False,           # don't litter the runs/ dir with another log version
        enable_checkpointing=False,
        enable_progress_bar=True,
        deterministic=False,
    )

    if args.split == "test":
        results = trainer.test(lit, datamodule=dm)
    else:
        results = trainer.validate(lit, datamodule=dm)

    # ---- present the metrics -----------------------------------------------
    # `results` is a list of dicts (one per dataloader).
    flat = {}
    for d in results:
        flat.update(d)

    print()
    print("=" * 60)
    print(f" {args.split.upper()} METRICS")
    print("=" * 60)
    for k in sorted(flat.keys()):
        print(f"  {k:<40s} {flat[k]:.6f}")
    print("=" * 60)

    # ---- save metrics for downstream tooling --------------------------------
    out_path = run_dir / f"{args.split}_metrics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(
            {
                "checkpoint": str(ckpt_path),
                "split": args.split,
                "config": OmegaConf.to_container(cfg, resolve=True),
                "metrics": {k: float(v) for k, v in flat.items()},
            },
            f,
            indent=2,
        )
    print(f"[test.py] metrics written to {out_path}")

    # ---- per-sample plots ---------------------------------------------------
    # Only meaningful when --split=test, because validation_step uses a single
    # aux-only loader and the plotting module assumes the three-loader layout.
    if args.split == "test":
        save_test_plots(
            lit_module=lit,
            datamodule=dm,
            out_dir=run_dir,
            max_per_split=int(args.max_plots),
        )


if __name__ == "__main__":
    main()