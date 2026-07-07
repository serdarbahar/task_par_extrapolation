"""
LeRobot v3 parquet loader for the forward/inverse task-extrapolation dataset.

Two variants are supported via the ``variant`` argument of :func:`load`:

* ``"sim"`` — the original simulation dataset (default; preserves prior behavior).
    - 140 train episodes (60 fwd-paired, 60 inv-paired, 20 aux-fwd)
    - 60  test episodes  (30 fwd-paired, 30 inv-paired)
    - action_dim = 8
    - env_state_dim = 77 = Mode(1) + Position(1) + Reduced_Image(75)
    - task parameter ψ = [Position, Reduced_Image] (vector of length 76)

* ``"real"`` — the new xArm7 real-robot dataset.
    - 84 train episodes (40 fwd-paired, 40 inv-paired, 2 aux-fwd, 2 aux-inv [SKIPPED])
    - 40 test  episodes (20 fwd-paired, 20 inv-paired)
    - action_dim = 9 (Joint 1..7 + Position X + Position Y)
    - env_state_dim = 1765 = Mode(1) + Image_Dim_0..1763 (1764)
    - task parameter ψ = 42×42 grayscale image, normalized to [0, 1] by /255.
      Stored as a (1, 42, 42) tensor for direct CNN consumption.

Layout expected on disk:
    <root>/data/chunk-{cid:03d}/file-{fid:03d}.parquet     -- train split
    <root>/test/chunk-{cid:03d}/file-{fid:03d}.parquet     -- test split

Episode-to-bucket convention (sim):
    episodes  0 ..  59   -> forward, paired
    episodes 60 .. 119   -> inverse, paired
    episodes 120 .. 139  -> forward, auxiliary 

Episode-to-bucket convention (real):
    episodes  0 ..  39   -> forward, paired
    episodes 40 ..  79   -> inverse, paired 
    episodes 80 ..  81   -> forward, auxiliary
    episodes 82 ..  83   -> inverse, auxiliary 
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import torch


# ---------------------------------------------------------------------------
# Variant configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class VariantConfig:
    """All variant-specific constants live here so :func:`load` stays generic."""
    name: str
    # episode-layout knobs
    n_paired_pairs: int           # number of fwd-inv pairs in train
    n_aux_fwd: int                # auxiliary forward (no inverse counterpart)
    n_aux_inv_skip: int           # auxiliary inverse episodes that are *discarded*
    n_paired_pairs_test: int      # fwd-inv pairs in held-out test split
    # tensor shapes
    action_dim: int
    env_state_dim: int            # full env-state width incl. Mode
    # task-parameter ψ extraction
    task_modality: str            # "vector" | "image" | "image_with_positions"
    task_param_shape: tuple       # shape per sample (excluding batch)
    image_normalize: bool         # divide raw pixel values by 255
    # "image_with_positions" only: env[0, 1 : 1 + n_positions] are kept verbatim
    # (no normalization); env[0, 1 + n_positions :] is the image, normalized
    # iff ``image_normalize`` is True.
    n_positions: int = 0
    # filesystem
    train_dir: str = "train"
    test_dir: str = "test"

    @property
    def total_train_episodes(self) -> int:
        return 2 * self.n_paired_pairs + self.n_aux_fwd + self.n_aux_inv_skip

    @property
    def total_test_episodes(self) -> int:
        return 2 * self.n_paired_pairs_test


_SIM = VariantConfig(
    name="sim",
    n_paired_pairs=60,
    n_aux_fwd=20,
    n_aux_inv_skip=0,
    n_paired_pairs_test=30,
    action_dim=8,
    env_state_dim=77,
    task_modality="vector",
    task_param_shape=(76,),          # env[0, 1:]  → drop Mode
    image_normalize=False,
)

_REAL_20_1 = VariantConfig(
    name="real",
    n_paired_pairs=40,
    n_aux_fwd=2,
    n_aux_inv_skip=2,
    n_paired_pairs_test=20,
    action_dim=7,
    env_state_dim=1769,
    task_modality="image_with_positions",
    task_param_shape=(1768,),
    image_normalize=True,
    n_positions=4,
)

_REAL_20_10 = VariantConfig(
    name="real",
    n_paired_pairs=40,
    n_aux_fwd=20,
    n_aux_inv_skip=20,
    n_paired_pairs_test=20,
    action_dim=7,
    env_state_dim=1769,
    task_modality="image_with_positions",
    task_param_shape=(1768,),
    image_normalize=True,
    n_positions=4,
)

_REAL_GLASS1 = VariantConfig(
    name="real",
    n_paired_pairs=45,
    n_aux_fwd=1,
    n_aux_inv_skip=1,
    n_paired_pairs_test=54,
    action_dim=7,
    env_state_dim=1602,
    task_modality="image_with_positions",
    task_param_shape=(1601,),
    image_normalize=True,
    n_positions=1,
)

_REAL_GLASS2_1 = VariantConfig(
    name="real",
    n_paired_pairs=36,
    n_aux_fwd=2,
    n_aux_inv_skip=2,
    n_paired_pairs_test=54,
    action_dim=7,
    env_state_dim=1602,
    task_modality="image_with_positions",
    task_param_shape=(1601,),
    image_normalize=True,
    n_positions=1,
)

_REAL_GLASS3_1 = VariantConfig(
    name="real",
    n_paired_pairs=27,
    n_aux_fwd=3,
    n_aux_inv_skip=3,
    n_paired_pairs_test=54,
    action_dim=7,
    env_state_dim=1602,
    task_modality="image_with_positions",
    task_param_shape=(1601,),
    image_normalize=True,
    n_positions=1,
)

_REAL_GLASS9 = VariantConfig(
    name="real",
    n_paired_pairs=45,
    n_aux_fwd=9,
    n_aux_inv_skip=9,
    n_paired_pairs_test=54,
    action_dim=7,
    env_state_dim=1602,
    task_modality="image_with_positions",
    task_param_shape=(1601,),
    image_normalize=True,
    n_positions=1,
)

_REAL_GLASS2_9 = VariantConfig(
    name="real",
    n_paired_pairs=36,
    n_aux_fwd=18,
    n_aux_inv_skip=18,
    n_paired_pairs_test=54,
    action_dim=7,
    env_state_dim=1602,
    task_modality="image_with_positions",
    task_param_shape=(1601,),
    image_normalize=True,
    n_positions=1,
)

_REAL_GLASS3_9 = VariantConfig(
    name="real",
    n_paired_pairs=27,
    n_aux_fwd=27,
    n_aux_inv_skip=27,
    n_paired_pairs_test=54,
    action_dim=7,
    env_state_dim=1602,
    task_modality="image_with_positions",
    task_param_shape=(1601,),
    image_normalize=True,
    n_positions=1,
)

_REAL_GLASS_EXTRA0 = VariantConfig(
    name="real",
    n_paired_pairs=36,
    n_aux_fwd=0,
    n_aux_inv_skip=0,
    n_paired_pairs_test=54,
    action_dim=7,
    env_state_dim=1602,
    task_modality="image_with_positions",
    task_param_shape=(1601,),
    image_normalize=True,
    n_positions=1,
)

_REAL_GLASS_EXTRA1 = VariantConfig(
    name="real",
    n_paired_pairs=36,
    n_aux_fwd=1,
    n_aux_inv_skip=1,
    n_paired_pairs_test=54,
    action_dim=7,
    env_state_dim=1602,
    task_modality="image_with_positions",
    task_param_shape=(1601,),
    image_normalize=True,
    n_positions=1,
)

_REAL_GLASS_EXTRA9 = VariantConfig(
    name="real",
    n_paired_pairs=36,
    n_aux_fwd=9,
    n_aux_inv_skip=9,
    n_paired_pairs_test=54,
    action_dim=7,
    env_state_dim=1602,
    task_modality="image_with_positions",
    task_param_shape=(1601,),
    image_normalize=True,
    n_positions=1,
)


VARIANTS: dict[str, VariantConfig] = {
    "sim": _SIM,
    "real_20_1": _REAL_20_1,
    "real_20_10": _REAL_20_10,
    "real_glass1": _REAL_GLASS1,
    "real_glass9": _REAL_GLASS9,
    "real_glass2_1": _REAL_GLASS2_1,
    "real_glass2_9": _REAL_GLASS2_9,
    "real_glass3_1": _REAL_GLASS3_1, 
    "real_glass3_9": _REAL_GLASS3_9,
    "real_glass_extra0": _REAL_GLASS_EXTRA0,
    "real_glass_extra1": _REAL_GLASS_EXTRA1,
    "real_glass_extra9": _REAL_GLASS_EXTRA9,
}


# ---------------------------------------------------------------------------
# Backward-compatible module-level constants (frozen at the sim defaults).
# Existing imports like ``from lerobot_data import ACTION_DIM`` keep working.
# ---------------------------------------------------------------------------

N_PAIRED_PAIRS = _SIM.n_paired_pairs
N_AUX = _SIM.n_aux_fwd
TOTAL_EPISODES = _SIM.total_train_episodes
N_PAIRED_PAIRS_TEST = _SIM.n_paired_pairs_test
TOTAL_TEST_EPISODES = _SIM.total_test_episodes
ACTION_DIM = _SIM.action_dim
ENV_STATE_DIM = _SIM.env_state_dim
TASK_PARAM_DIM = _SIM.env_state_dim - 1


# ---------------------------------------------------------------------------
# Output dataclass
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LeRobotData:
    """All trajectory tensors after parquet ingestion + sub-sampling.

    Shapes:
        fwd_traj          : (N_pair + N_aux, T, action_dim)
        inv_traj          : (N_pair,         T, action_dim)
        fwd_mask          : (N_pair + N_aux, T)  bool
        inv_mask          : (N_pair,         T)  bool
        task_param        : (N_pair + N_aux, *variant.task_param_shape)
        pair_indices      : (N_pair,)   indexes into fwd_traj / task_param
        aux_indices       : (N_aux,)    indexes into fwd_traj / task_param

        test_fwd_traj     : (N_pair_test, T, action_dim)
        test_inv_traj     : (N_pair_test, T, action_dim)
        test_fwd_mask     : (N_pair_test, T)  bool
        test_inv_mask     : (N_pair_test, T)  bool
        test_task_param   : (N_pair_test, *variant.task_param_shape)
        test_pair_indices : (N_pair_test,)
    """
    fwd_traj: torch.Tensor
    inv_traj: torch.Tensor
    fwd_mask: torch.Tensor
    inv_mask: torch.Tensor
    task_param: torch.Tensor
    pair_indices: torch.Tensor
    aux_indices: torch.Tensor

    test_fwd_traj: torch.Tensor
    test_inv_traj: torch.Tensor
    test_fwd_mask: torch.Tensor
    test_inv_mask: torch.Tensor
    test_task_param: torch.Tensor
    test_pair_indices: torch.Tensor

    variant: VariantConfig = field(default=_SIM)

    @property
    def n_pair(self) -> int:
        return int(self.pair_indices.shape[0])

    @property
    def n_aux(self) -> int:
        return int(self.aux_indices.shape[0])


# Module-level cache so repeated calls with the same (root, seq_len, variant) don't re-parse.
_CACHE: dict[str, LeRobotData] = {}


# ---------------------------------------------------------------------------
# Parquet I/O
# ---------------------------------------------------------------------------

def _discover_parquet_files(data_root: str, dir_name: str) -> list[str]:
    if data_root.endswith(".parquet") and os.path.isfile(data_root):
        return [data_root]
    pattern = os.path.join(data_root, dir_name, "chunk-*", "file-*.parquet")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(
            f"No parquet files under {data_root}/{dir_name}/chunk-*/file-*.parquet "
            f"(also tried {data_root!r} as a direct file path)."
        )
    return files


def _read_all_frames(data_root: str, dir_name: str) -> pd.DataFrame:
    paths = _discover_parquet_files(data_root, dir_name)
    parts = [pd.read_parquet(p) for p in paths]
    df = pd.concat(parts, ignore_index=True)
    required = {"action", "observation.environment_state", "episode_index", "frame_index"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Parquet is missing required columns: {missing}")
    return df


def _episode_arrays(
    df: pd.DataFrame,
    episode_id: int,
    cfg: VariantConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    ep = df[df["episode_index"] == episode_id].sort_values("frame_index")
    if len(ep) == 0:
        raise ValueError(f"Episode {episode_id} has zero frames.")
    actions = np.stack([np.asarray(a, dtype=np.float32) for a in ep["action"].values])
    env = np.stack(
        [np.asarray(a, dtype=np.float32) for a in ep["observation.environment_state"].values]
    )
    if actions.shape[-1] != cfg.action_dim:
        raise ValueError(
            f"[{cfg.name}] Episode {episode_id}: action dim={actions.shape[-1]}, "
            f"expected {cfg.action_dim}"
        )
    if env.shape[-1] != cfg.env_state_dim:
        raise ValueError(
            f"[{cfg.name}] Episode {episode_id}: env-state dim={env.shape[-1]}, "
            f"expected {cfg.env_state_dim}"
        )
    # Sanity: Mode (column 0) is constant within an episode by convention.
    if not np.allclose(env[:, 0], env[0, 0]):
        raise ValueError(
            f"[{cfg.name}] Episode {episode_id}: Mode is not constant within episode "
            f"({env[:, 0].min()}..{env[:, 0].max()})."
        )
    return actions, env


def _uniform_subsample(traj: np.ndarray, target_len: int) -> np.ndarray:
    """Pick `target_len` evenly-spaced frames (inclusive of both ends)."""
    length = traj.shape[0]
    if length == target_len:
        return traj
    if length < target_len:
        raise ValueError(
            f"Trajectory length {length} < target {target_len}; cannot sub-sample. "
            f"Either pad first or lower target_len."
        )
    idx = np.linspace(0, length - 1, num=target_len).round().astype(np.int64)
    return traj[idx]


def _extract_task_param(env_frame0: np.ndarray, cfg: VariantConfig) -> np.ndarray:
    """Build the ψ tensor for a single episode from frame-0's env state.

    sim                    : env[0, 1:]                  → (76,) float32
    image                  : env[0, 1:]  / 255 reshaped  → (1, 42, 42) float32
    image_with_positions   : positions || (image / 255)  → (n_pos + C*H*W,) flat
                             Positions are env[0, 1 : 1 + n_pos] (kept verbatim);
                             the remaining env state is the flat image, optionally
                             divided by 255.
    """
    raw = env_frame0[1:].astype(np.float32)   # drop Mode
    if cfg.task_modality == "vector":
        if raw.shape != cfg.task_param_shape:
            raise ValueError(
                f"[{cfg.name}] task-param shape {raw.shape} != expected {cfg.task_param_shape}"
            )
        return raw
    elif cfg.task_modality == "image":
        if cfg.image_normalize:
            raw = raw / 255.0
        # cfg.task_param_shape == (C, H, W); raw is flat length C*H*W
        return raw.reshape(cfg.task_param_shape)
    elif cfg.task_modality == "image_with_positions":
        n_pos = cfg.n_positions
        positions = raw[:n_pos]                       # (n_pos,)  verbatim
        image_flat = raw[n_pos:]                      # (C*H*W,)
        if cfg.image_normalize:
            image_flat = image_flat / 255.0
        out = np.concatenate([positions, image_flat], axis=0)  # (n_pos + C*H*W,)
        if out.shape != cfg.task_param_shape:
            raise ValueError(
                f"[{cfg.name}] task-param shape {out.shape} != expected {cfg.task_param_shape}"
            )
        return out
    else:
        raise ValueError(f"Unknown task_modality: {cfg.task_modality!r}")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load(
    data_root: str,
    seq_len: int = 100,
    variant: str = "sim",
) -> LeRobotData:
    """Load + process the dataset. Cached on ``(data_root, seq_len, variant)``."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {list(VARIANTS)}.")
    cfg = VARIANTS[variant]

    cache_key = f"{os.path.abspath(data_root)}::T={seq_len}::V={cfg.name}"
    if cache_key in _CACHE:
        return _CACHE[cache_key]

    # ---- train split ------------------------------------------------------
    df = _read_all_frames(data_root, dir_name=cfg.train_dir)
    episode_ids = sorted(df["episode_index"].unique().tolist())
    if len(episode_ids) != cfg.total_train_episodes:
        raise ValueError(
            f"[{cfg.name}] expected {cfg.total_train_episodes} train episodes, "
            f"got {len(episode_ids)}. Parquet shards under {data_root!r}/{cfg.train_dir} "
            f"may be incomplete."
        )

    # Episode-bucket boundaries derived from the variant config.
    fwd_paired_end = cfg.n_paired_pairs                              # exclusive
    inv_paired_end = 2 * cfg.n_paired_pairs
    aux_fwd_end    = inv_paired_end + cfg.n_aux_fwd
    # everything from aux_fwd_end .. total_train_episodes is aux-inv (skipped)

    fwd_paired_ids = list(range(0, fwd_paired_end))
    inv_paired_ids = list(range(fwd_paired_end, inv_paired_end))
    aux_fwd_ids    = list(range(inv_paired_end, aux_fwd_end))

    # Forward array order: [paired_forward..., auxiliary_forward...].
    fwd_traj_list: list[np.ndarray] = []
    task_param_list: list[np.ndarray] = []
    for eid in fwd_paired_ids + aux_fwd_ids:
        actions, env = _episode_arrays(df, eid, cfg)
        fwd_traj_list.append(_uniform_subsample(actions, seq_len))
        task_param_list.append(_extract_task_param(env[0], cfg))

    inv_traj_list: list[np.ndarray] = []
    for eid in inv_paired_ids:
        actions, _ = _episode_arrays(df, eid, cfg)
        inv_traj_list.append(_uniform_subsample(actions, seq_len))

    fwd_traj = torch.from_numpy(np.stack(fwd_traj_list, axis=0)).float()
    inv_traj = torch.from_numpy(np.stack(inv_traj_list, axis=0)).float()
    task_param = torch.from_numpy(np.stack(task_param_list, axis=0)).float()

    fwd_mask = torch.ones(fwd_traj.shape[0], seq_len, dtype=torch.bool)
    inv_mask = torch.ones(inv_traj.shape[0], seq_len, dtype=torch.bool)

    pair_indices = torch.arange(0, cfg.n_paired_pairs, dtype=torch.long)
    aux_indices  = torch.arange(cfg.n_paired_pairs,
                                cfg.n_paired_pairs + cfg.n_aux_fwd,
                                dtype=torch.long)

    # ---- test split -------------------------------------------------------
    df_test = _read_all_frames(data_root, dir_name=cfg.test_dir)
    episode_ids_test = sorted(df_test["episode_index"].unique().tolist())
    if len(episode_ids_test) != cfg.total_test_episodes:
        raise ValueError(
            f"[{cfg.name}] expected {cfg.total_test_episodes} test episodes, "
            f"got {len(episode_ids_test)}. Parquet shards under {data_root!r}/{cfg.test_dir} "
            f"may be incomplete."
        )

    test_fwd_paired_ids = list(range(0, cfg.n_paired_pairs_test))
    test_inv_paired_ids = list(range(cfg.n_paired_pairs_test, 2 * cfg.n_paired_pairs_test))

    test_fwd_traj_list: list[np.ndarray] = []
    test_task_param_list: list[np.ndarray] = []
    for eid in test_fwd_paired_ids:
        actions, env = _episode_arrays(df_test, eid, cfg)
        test_fwd_traj_list.append(_uniform_subsample(actions, seq_len))
        test_task_param_list.append(_extract_task_param(env[0], cfg))

    test_inv_traj_list: list[np.ndarray] = []
    for eid in test_inv_paired_ids:
        actions, _ = _episode_arrays(df_test, eid, cfg)
        test_inv_traj_list.append(_uniform_subsample(actions, seq_len))

    test_fwd_traj   = torch.from_numpy(np.stack(test_fwd_traj_list, axis=0)).float()
    test_inv_traj   = torch.from_numpy(np.stack(test_inv_traj_list, axis=0)).float()
    test_task_param = torch.from_numpy(np.stack(test_task_param_list, axis=0)).float()

    test_fwd_mask = torch.ones(test_fwd_traj.shape[0], seq_len, dtype=torch.bool)
    test_inv_mask = torch.ones(test_inv_traj.shape[0], seq_len, dtype=torch.bool)

    test_pair_indices = torch.arange(0, cfg.n_paired_pairs_test, dtype=torch.long)

    out = LeRobotData(
        fwd_traj=fwd_traj,
        inv_traj=inv_traj,
        fwd_mask=fwd_mask,
        inv_mask=inv_mask,
        task_param=task_param,
        pair_indices=pair_indices,
        aux_indices=aux_indices,
        test_fwd_traj=test_fwd_traj,
        test_inv_traj=test_inv_traj,
        test_task_param=test_task_param,
        test_pair_indices=test_pair_indices,
        test_fwd_mask=test_fwd_mask,
        test_inv_mask=test_inv_mask,
        variant=cfg,
    )
    _CACHE[cache_key] = out
    return out
