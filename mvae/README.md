# MVAE baseline for forward/inverse trajectory task extrapolation

A clean, standalone implementation of a Product-of-Experts Multimodal VAE
(Wu & Goodman 2018) as a capacity-matched baseline for forward/inverse task
extrapolation on the xArm-7 dataset. Implements the core training recipe from
Sejnova et al. (IROS 2024) — Transformer encoders/decoders for trajectories,
FNN for the task parameter, σ-VAE reconstruction (Rybkin et al. 2021) — but
adapted to:

* a **three-modality** setup (forward trajectory, inverse trajectory, task parameter ψ),
* an **incomplete dataset** where 20 of 80 forward demos have no inverse counterpart
  (auxiliary set), trained via stochastic paired/auxiliary batch mixing, and
* a **matched capacity budget** of ~990K trainable parameters.

## Project layout

```
.
├── pyproject.toml
├── configs/
│   └── default.yaml          # all hyperparameters in one place
├── train.py                  # entry point
└── mvae_xarm/
    ├── lerobot_data.py       # parquet ingestion + sub-sampling
    ├── datamodule.py         # paired + auxiliary mixed dataloader
    ├── encoders.py           # TransformerEncoder, FNNEncoder
    ├── decoders.py           # TransformerDecoder, FNNDecoder
    ├── losses.py             # σ-VAE NLL + closed-form KL
    ├── mvae.py               # PoE MVAE with subset-enumerated ELBO
    └── lit_module.py         # Lightning wrapper + cross-modal RMSE metric
```

## Installation

Python 3.10+. From the project root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
```

This pulls in `torch`, `lightning>=2.2`, `pandas`, `pyarrow`, `omegaconf`, and
their transitive deps via the entries in `pyproject.toml`. (Install a
CUDA-matched torch wheel first if you need GPU — `pip install -e .` will respect
the existing torch install.)

## Data

The loader expects a LeRobot v3 dataset directory:

```
<data_root>/
└── data/
    └── chunk-000/
        └── file-000.parquet
```

Each row must have columns:

| column | dtype | shape | meaning |
|---|---|---|---|
| `action` | float32 | [8] | 7 joint angles + gripper |
| `observation.environment_state` | float32 | [77] | Mode (1), Position (1), Reduced_Image (75) |
| `episode_index` | int64 | scalar | 0..139 |
| `frame_index` | int64 | scalar | within-episode index |

Episode-to-bucket convention (enforced by the loader):

| episodes | role |
|---|---|
| 0 .. 59   | forward, paired |
| 60 .. 119 | inverse, paired  (i+60 is the inverse of i) |
| 120 .. 139 | forward, auxiliary (no inverse counterpart) |

The loader uniformly sub-samples each episode to `data.seq_len` frames (default 100)
and extracts the task parameter ψ = `[Position, Reduced_Image]` from the first
frame of each forward episode.

## Run

Edit `configs/default.yaml` and set `data.data_root` to your dataset directory,
then:

```bash
python train.py --config configs/default.yaml
```

CLI overrides work in OmegaConf dotlist style:

```bash
python train.py --config configs/default.yaml \
    data.data_root=/abs/path/to/lerobot \
    data.batch_size=32 \
    optim.lr=1e-4 \
    trainer.max_epochs=200
```

Outputs (checkpoints, resolved config, CSV logs) land under
`./runs/<exp_name>/`.

## What gets trained

For every training batch (paired *or* auxiliary), the ELBO objective enumerates
all non-empty subsets of *present* modalities. For each subset:

1. encode each member to a Gaussian posterior factor,
2. combine via Product-of-Experts with a unit-Gaussian prior expert,
3. sample z and decode to all *present* modalities,
4. accumulate σ-VAE reconstruction NLL + β·KL,

and average over subsets. This is the standard MVAE training recipe; the
cross-modal generation we care about (inverse from forward + ψ) emerges
naturally from training on subsets that exclude the inverse.

Auxiliary batches have `mod_2 = None`, so the enumeration shrinks from 7 subsets
to 3 (over {fwd, task} only). The inverse encoder/decoder receive **no gradient
update** during auxiliary passes, exactly mirroring the design intent in
Section II-E of the project paper.

## Validation metric

The headline metric is `val/inv_traj_rmse` — RMSE between the inverse
trajectory generated from (forward, ψ) and the held-out ground truth. The model
checkpointer monitors this and saves the best.

A symmetric `val/fwd_traj_rmse` (generating forward from (inverse, ψ)) is also
logged as a sanity check.

## Capacity check

With the default config (`latent_dim=32, d_model=32, num_layers=6, ff_size=512`),
the model has ≈ **990K trainable parameters** — matching the ~940K of the
proposed CNP/DMBN-based method to within a few percent. The trainer prints the
exact count at the start of training.

If you want a smaller or larger budget, the easy knobs are `model.num_layers`
(6 → 4 ⇒ ~675K, 6 → 8 ⇒ ~1.3M) and `model.ff_size` (512 → 256 ⇒ ~600K,
512 → 768 ⇒ ~1.3M).
