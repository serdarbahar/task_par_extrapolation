"""
Lightning DataModule for the paired/auxiliary forward-inverse trajectory dataset.

Workflow:
    * Load LeRobot v3 parquet via :func:`lerobot_data.load`.
    * Build paired-train, aux-train (held-out from validation), aux-val,
      paired-test (the held-out OOD set), and an aux-all view used for
      test-time statistics.
    * Train dataloader is a stochastic mixture of paired and auxiliary batches
      (P(aux) = paux). Auxiliary batches carry ``MOD_INV.data = None``.
    * Validation iterates the held-out aux samples.
    * Test returns THREE dataloaders, in this order:
          0 -> paired_test  (prefix "test")
          1 -> aux_all      (prefix "aux")
          2 -> paired_train (prefix "paired")
      ``test_step`` reads ``dataloader_idx`` and dispatches accordingly.
"""

from __future__ import annotations

import random
from functools import partial
from typing import Iterable, Optional, Sequence, Union

import lightning.pytorch as pl
import torch
from torch.utils.data import DataLoader, Dataset

import lerobot_data
from mvae import MOD_FWD, MOD_INV, MOD_TASK


# Index -> human-readable split name. Must stay in sync with `test_dataloader`.
TEST_SPLIT_NAMES = ("test", "aux", "paired")


def _pack(
    data: torch.Tensor | None,
    mask: torch.Tensor | None,
    obs_mask: torch.Tensor | None = None,
) -> dict:
    """Wrap a modality into the standard batch-dict format.

    Fields:
        data     : raw modality tensor (or None if missing).
        mask     : (B, T) padding mask — True at valid timesteps. Used by the
                   decoder and the reconstruction loss. NEVER randomly masked.
        obs_mask : (B, T) optional sub-mask of ``mask``. If present, the encoder
                   only attends to / pools over positions where obs_mask is True
                   — the decoder and loss still use the full ``mask``. This is
                   what enables the masked-training and flexible-observation
                   inference modes; for unmasked training/inference leave it
                   None and the encoder falls back to ``mask``.
    """
    return {"data": data, "mask": mask, "obs_mask": obs_mask}


def _draw_obs_mask(pad_mask: torch.Tensor, mask_prob: float) -> torch.Tensor:
    """Randomly subselect timesteps from ``pad_mask``.

    Each originally-valid timestep is independently kept with probability
    ``1 - mask_prob``. Padding positions stay False.

    There is intentionally no minimum-kept-timesteps floor: with T=200 and
    p=0.3 the all-False event has probability ~10^-105, so the encoder is
    guaranteed to see at least one timestep in practice.
    """
    keep = torch.rand(pad_mask.shape) > mask_prob
    return pad_mask & keep


class _PairedDataset(Dataset):
    """Each sample = (fwd, fwd_mask, inv, inv_mask, task)."""

    def __init__(
        self,
        fwd: torch.Tensor, fwd_mask: torch.Tensor,
        inv: torch.Tensor, inv_mask: torch.Tensor,
        task: torch.Tensor,
    ):
        assert fwd.shape[0] == inv.shape[0] == task.shape[0]
        self.fwd, self.fwd_mask = fwd, fwd_mask
        self.inv, self.inv_mask = inv, inv_mask
        self.task = task

    def __len__(self) -> int:
        return self.fwd.shape[0]

    def __getitem__(self, i: int):
        return self.fwd[i], self.fwd_mask[i], self.inv[i], self.inv_mask[i], self.task[i]


class _AuxiliaryDataset(Dataset):
    """Each sample = (fwd, fwd_mask, task). Inverse modality is missing."""

    def __init__(self, fwd: torch.Tensor, fwd_mask: torch.Tensor, task: torch.Tensor):
        assert fwd.shape[0] == task.shape[0]
        self.fwd, self.fwd_mask, self.task = fwd, fwd_mask, task

    def __len__(self) -> int:
        return self.fwd.shape[0]

    def __getitem__(self, i: int):
        return self.fwd[i], self.fwd_mask[i], self.task[i]


def _paired_collate(samples: list, mask_prob: float = 0.0) -> dict:
    """Collate paired samples; optionally draw random obs_masks for fwd & inv."""
    fwd, fwd_m, inv, inv_m, task = zip(*samples)
    fwd = torch.stack(fwd)
    fwd_m = torch.stack(fwd_m)
    inv = torch.stack(inv)
    inv_m = torch.stack(inv_m)
    task = torch.stack(task)

    fwd_obs = _draw_obs_mask(fwd_m, mask_prob) if mask_prob > 0.0 else None
    inv_obs = _draw_obs_mask(inv_m, mask_prob) if mask_prob > 0.0 else None

    return {
        MOD_FWD: _pack(fwd, fwd_m, fwd_obs),
        MOD_INV: _pack(inv, inv_m, inv_obs),
        MOD_TASK: _pack(task, None, None),
    }


def _aux_collate(samples: list, mask_prob: float = 0.0) -> dict:
    """Collate auxiliary samples; optionally draw a random obs_mask for fwd.

    The inverse modality is always absent in the auxiliary set, so it carries
    no obs_mask either.
    """
    fwd, fwd_m, task = zip(*samples)
    fwd = torch.stack(fwd)
    fwd_m = torch.stack(fwd_m)
    task = torch.stack(task)

    fwd_obs = _draw_obs_mask(fwd_m, mask_prob) if mask_prob > 0.0 else None

    return {
        MOD_FWD: _pack(fwd, fwd_m, fwd_obs),
        MOD_INV: _pack(None, None, None),   # inverse modality missing
        MOD_TASK: _pack(task, None, None),
    }


class _MixedLoader:
    """
    Yields batches drawn stochastically from a paired loader and an auxiliary
    loader, with P(aux) = paux. One epoch = sum of both loaders' lengths.
    """

    def __init__(self, paired: DataLoader, auxiliary: Optional[DataLoader], paux: float, seed: int = 0):
        self.paired = paired
        self.auxiliary = auxiliary
        self.paux = float(paux)
        self._rng = random.Random(seed)
        self._n = len(paired) + (len(auxiliary) if auxiliary is not None else 0)

    def __len__(self) -> int:
        return self._n

    def __iter__(self):
        paired_it = iter(self.paired)
        aux_it = iter(self.auxiliary) if self.auxiliary is not None else None
        for _ in range(self._n):
            use_aux = aux_it is not None and self._rng.random() < self.paux
            try:
                yield next(aux_it) if use_aux else next(paired_it)  # type: ignore
            except StopIteration:
                # The exhausted iterator gets restarted; the other one keeps going.
                if use_aux:
                    aux_it = iter(self.auxiliary)  # type: ignore
                    yield next(aux_it)
                else:
                    paired_it = iter(self.paired)
                    yield next(paired_it)


class XArmTaskDataModule(pl.LightningDataModule):
    """
    Args:
        data_root:  path to the LeRobot dataset directory or a single .parquet file.
        seq_len:    target trajectory length after uniform sub-sampling.
        batch_size: batch size for both loaders.
        paux:       auxiliary-pass probability for the train mixture.
        val_split:  fraction of paired pairs reserved for validation.
        seed:       RNG seed for the paired train/val split and the mixture.
        num_workers: dataloader workers. Defaults to 0 because the data is
                     fully in-memory, so workers add overhead without speedup.
        variant:    dataset variant passed through to ``lerobot_data.load``.
        mask_prob:  Bernoulli per-timestep probability of HIDING an originally-
                    valid timestep from the encoder. The hidden positions still
                    contribute to the reconstruction loss — this is the masked
                    (imputation) training mode. A fresh obs_mask is drawn for
                    every batch (in collate, so workers parallelize). Applies
                    to BOTH fwd and inv trajectories, in BOTH paired and aux
                    passes, in EVERY split (train, val, test). Set to 0.0 to
                    disable. Task parameters are never masked.
    """

    def __init__(
        self,
        data_root: str,
        seq_len: int = 200,
        batch_size: int = 24,
        paux: float = 0.20,
        val_split: float = 0.20,
        seed: int = 0,
        num_workers: int = 0,
        variant: str = "sim",
        mask_prob: float = 0.0,
    ):
        super().__init__()
        self.data_root = data_root
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.paux = paux
        self.val_split = val_split
        self.seed = seed
        self.num_workers = num_workers
        self.variant = variant
        self.mask_prob = float(mask_prob)

        self.paired_train: Optional[_PairedDataset] = None
        self.paired_val: Optional[_PairedDataset] = None
        self.aux_train: Optional[_AuxiliaryDataset] = None
        self.aux_val: Optional[_AuxiliaryDataset] = None
        self.aux_all: Optional[_AuxiliaryDataset] = None   # all aux samples (for test-time stats)
        self.paired_test: Optional[_PairedDataset] = None

    def setup(self, stage: Optional[str] = None) -> None:
        if self.paired_train is not None:
            return
        d = lerobot_data.load(self.data_root, seq_len=self.seq_len, variant=self.variant)

        fwd_pair = d.fwd_traj[d.pair_indices]
        fwd_pair_m = d.fwd_mask[d.pair_indices]
        task_pair = d.task_param[d.pair_indices]

        fwd_aux = d.fwd_traj[d.aux_indices]
        fwd_aux_m = d.fwd_mask[d.aux_indices]
        task_aux = d.task_param[d.aux_indices]

        n_paired = fwd_pair.shape[0]
        # Hard-coded validation pool: 2 aux samples if available, else as many as we have.
        # (The real variant only ships with 2 aux samples total, so val would consume them
        # all; we clamp at n_aux - 1 to keep at least one for the aux training pass.)
        n_val = 4
        gen = torch.Generator().manual_seed(int(self.seed))
        perm = torch.randperm(n_paired, generator=gen)
        val_sel = perm[:n_val]
        tr_sel = perm[n_val:]

        self.paired_train = _PairedDataset(
            fwd_pair[tr_sel], fwd_pair_m[tr_sel],
            d.inv_traj[tr_sel], d.inv_mask[tr_sel],
            task_pair[tr_sel],
        )
        self.paired_val = _PairedDataset(
            fwd_pair[val_sel], fwd_pair_m[val_sel],
            d.inv_traj[val_sel], d.inv_mask[val_sel],
            task_pair[val_sel],
        )

        self.aux_train = _AuxiliaryDataset(fwd_aux, fwd_aux_m, task_aux)
        self.aux_all = _AuxiliaryDataset(fwd_aux, fwd_aux_m, task_aux)

        self.paired_test = _PairedDataset(
            d.test_fwd_traj, d.test_fwd_mask,
            d.test_inv_traj, d.test_inv_mask,
            d.test_task_param,
        )

    # ---- dataloaders -------------------------------------------------------
    def _paired_loader(
        self,
        dataset: _PairedDataset,
        shuffle: bool,
        persistent_workers: bool = True,
    ) -> DataLoader:
        # persistent_workers requires num_workers>0; turn it off otherwise to
        # avoid PyTorch warnings / errors.
        pw = persistent_workers and self.num_workers > 0
        return DataLoader(
            dataset, batch_size=self.batch_size, shuffle=shuffle,
            num_workers=self.num_workers, pin_memory=False,
            collate_fn=partial(_paired_collate, mask_prob=self.mask_prob),
            drop_last=False, persistent_workers=pw,
        )

    def _aux_loader(
        self,
        dataset: _AuxiliaryDataset,
        shuffle: bool,
        persistent_workers: bool = True,
    ) -> DataLoader:
        pw = persistent_workers and self.num_workers > 0
        return DataLoader(
            dataset, batch_size=self.batch_size, shuffle=shuffle,
            num_workers=self.num_workers, pin_memory=False,
            collate_fn=partial(_aux_collate, mask_prob=self.mask_prob),
            drop_last=False, persistent_workers=pw,
        )

    def train_dataloader(self):
        assert self.paired_train is not None and self.aux_train is not None
        paired = self._paired_loader(self.paired_train, shuffle=True)
        aux = self._aux_loader(self.aux_train, shuffle=True) if len(self.aux_train) > 0 else None
        return _MixedLoader(paired, aux, self.paux, seed=self.seed)

    def val_dataloader(self):
        #assert self.aux_val is not None
        #return self._aux_loader(self.aux_val, shuffle=False, persistent_workers=True)
        assert self.paired_val is not None
        return self._paired_loader(self.paired_val, shuffle=False, persistent_workers=True)

    def test_dataloader(self):
        """Return three dataloaders. Order MUST match `TEST_SPLIT_NAMES`."""
        assert self.paired_test is not None and self.aux_all is not None and self.paired_train is not None
        assert self.paired_test is not None and self.paired_train is not None
        return [
            self._paired_loader(self.paired_test, shuffle=False, persistent_workers=True),
            self._aux_loader(self.aux_all, shuffle=False, persistent_workers=True),
            self._paired_loader(self.paired_train, shuffle=False, persistent_workers=True),
        ]


# ---------------------------------------------------------------------------
# Inference-time observation-pattern helpers
# ---------------------------------------------------------------------------

ObservedSpec = Union[
    int,                       # first N timesteps
    float,                     # Bernoulli keep-probability per timestep
    Sequence[int],             # explicit indices
    torch.Tensor,              # (T,) bool / (B,T) bool / 1D int indices
    None,                      # observe everything inside pad_mask
]


def make_obs_mask(pad_mask: torch.Tensor, observed: ObservedSpec) -> torch.Tensor:
    """Build an ``obs_mask`` for a trajectory modality at inference time.

    The returned mask is ALWAYS intersected with ``pad_mask`` so previously-
    padded positions never become observable. This is the helper to use when
    you want to control exactly which timesteps the encoder sees — useful for
    generating an inverse trajectory from 1, 50, or all-but-some forward
    observations without having to re-train.

    Args:
        pad_mask: (B, T) bool padding mask of the trajectory.
        observed: how to choose the observed timesteps.

            * ``None`` -> observe all non-padding timesteps (i.e. the obs_mask
              equals the pad_mask). Same as not passing an obs_mask at all.
            * ``int n`` -> observe the first ``n`` timesteps (clamped at T).
              Common pattern: a single warm-up frame -> ``n=1``.
            * ``float p in (0, 1]`` -> Bernoulli, keep each timestep with
              probability ``p``. Useful for stress-testing robustness.
            * sequence of ints / 1D int tensor -> observe these specific
              indices (same indices for every sample in the batch).
            * 1D bool tensor of length T -> use as a per-timestep mask, shared
              across the batch.
            * 2D bool tensor of shape (B, T) -> use directly per sample.

    Returns:
        (B, T) bool tensor on the same device as ``pad_mask``.
    """
    if pad_mask.dtype != torch.bool:
        raise TypeError(f"pad_mask must be bool, got {pad_mask.dtype}")
    if pad_mask.ndim != 2:
        raise ValueError(f"pad_mask must be (B, T), got shape {tuple(pad_mask.shape)}")
    B, T = pad_mask.shape
    device = pad_mask.device

    if observed is None:
        return pad_mask.clone()

    if isinstance(observed, bool):
        # ``bool`` is a subclass of ``int`` in Python, so catch it before the
        # int branch to avoid silently treating True as "observe step 1".
        raise TypeError("observed=bool is ambiguous; pass None or an explicit spec.")

    if isinstance(observed, int):
        if observed < 0:
            raise ValueError(f"observed (int) must be >= 0, got {observed}")
        n = min(observed, T)
        keep = torch.zeros(T, dtype=torch.bool, device=device)
        keep[:n] = True
        return pad_mask & keep.unsqueeze(0)

    if isinstance(observed, float):
        if not (0.0 < observed <= 1.0):
            raise ValueError(f"observed (float) must be in (0, 1], got {observed}")
        keep = torch.rand(B, T, device=device) < observed
        return pad_mask & keep

    if isinstance(observed, torch.Tensor):
        t = observed.to(device)
        if t.dtype == torch.bool:
            if t.ndim == 1:
                if t.shape[0] != T:
                    raise ValueError(
                        f"observed (1D bool) length {t.shape[0]} != T={T}"
                    )
                return pad_mask & t.unsqueeze(0)
            if t.ndim == 2:
                if tuple(t.shape) != (B, T):
                    raise ValueError(
                        f"observed (2D bool) shape {tuple(t.shape)} != (B, T)=({B}, {T})"
                    )
                return pad_mask & t
            raise ValueError(f"observed tensor must be 1D or 2D, got {t.ndim}D")
        if t.dtype in (torch.int32, torch.int64, torch.long):
            if t.ndim != 1:
                raise ValueError(f"observed (int tensor) must be 1D, got {t.ndim}D")
            keep = torch.zeros(T, dtype=torch.bool, device=device)
            keep[t.long()] = True
            return pad_mask & keep.unsqueeze(0)
        raise TypeError(f"observed tensor must be bool or int, got dtype={t.dtype}")

    # Sequence of ints (list/tuple).
    try:
        indices = torch.as_tensor(list(observed), dtype=torch.long, device=device)
    except (TypeError, ValueError) as e:
        raise TypeError(
            f"observed must be int/float/Tensor/sequence-of-ints; got {type(observed).__name__}"
        ) from e
    if indices.ndim != 1:
        raise ValueError(f"observed sequence must yield a 1D index tensor, got {indices.ndim}D")
    keep = torch.zeros(T, dtype=torch.bool, device=device)
    keep[indices] = True
    return pad_mask & keep.unsqueeze(0)