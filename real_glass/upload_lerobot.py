#!/usr/bin/env python3
"""
upload_lerobot.py — build & push a LeRobotDataset from a run-length dataset_config.

Consumes the SAME composition string used in training (kinds: pair / forward /
none), either directly or from a yaml:

    python upload_lerobot.py --dataset-config "45*pair, 1*forward, 7*none, 1*forward"
    python upload_lerobot.py --config-file config-defaults.yaml   # reads dataset_config.value

Data layout follows train.load_data() exactly (the pre_data/ convention):
    forward_data.npy : (N, T, J)   joint trajectories, forward task
    inverse_data.npy : (N, T, J)   joint trajectories, inverse task
    image_data.npy   : (G, ...)    one image per glass        -> IMG[i // n_pos]
    pos_data.npy     : (n_pos, P)  one position per rack slot  -> POS[i % n_pos]
There is a SINGLE position per demo (the rack-slot scalar), shared by the
forward and inverse executions — NOT separate fwd/inv positions.

Episodes follow the fwd-then-inv layout:
    [ paired FORWARD episodes ]      episodes 0 .. P-1
    [ paired INVERSE episodes ]      episodes P .. 2P-1   (paired slot k's inverse
                                     is episode k+P, i.e. the (i, i+N) pairing, N=P)
    [ auxiliary FORWARD-only ]       appended at the end
    'none' demos are skipped (not uploaded).
"""

import os
import argparse

import torch
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset


# ---------------------------------------------------------------------------
# dataset_config parsing  (same grammar as train.parse_dataset_config)
# ---------------------------------------------------------------------------
_KIND_BY_NAME = {
    "pair": "pair", "p": "pair",
    "forward": "forward", "f": "forward", "fwd": "forward",
    "none": "none", "n": "none", "hidden": "none",
}


def parse_dataset_config(s):
    """'45*pair, 1*forward, 7*none, 1*forward' -> list of kind strings."""
    kinds = []
    for token in str(s).split(","):
        token = token.strip()
        if not token:
            continue
        count_str, _, kind_str = token.partition("*")
        kind = _KIND_BY_NAME[kind_str.strip().lower()]
        kinds.extend([kind] * int(count_str.strip()))
    return kinds


def dataset_config_from_yaml(path):
    """Pull a dataset_config string out of a wandb config / sweep yaml."""
    import yaml
    with open(path) as f:
        doc = yaml.safe_load(f)

    def _unwrap(v):
        return v["value"] if isinstance(v, dict) and "value" in v else v

    if "dataset_config" in doc:
        return _unwrap(doc["dataset_config"])
    if "parameters" in doc and "dataset_config" in doc["parameters"]:
        return _unwrap(doc["parameters"]["dataset_config"])
    raise SystemExit(f"no 'dataset_config' found in {path}")


def slugify(config_str):
    """'45*pair, 1*forward, 7*none, 1*forward' -> '45pair_1forward_7none_1forward'."""
    return (config_str.replace("*", "").replace(" ", "")
            .replace(",", "_").replace("/", "").strip("_"))


# ---------------------------------------------------------------------------
# Episode plan: kinds -> ordered list of (demo_idx, source, mode)
# ---------------------------------------------------------------------------
def build_episode_plan(kinds):
    pair_idx = [i for i, k in enumerate(kinds) if k == "pair"]
    fwd_idx  = [i for i, k in enumerate(kinds) if k == "forward"]
    # 'none' indices are intentionally dropped.

    plan = []
    for i in pair_idx:                 # paired forwards    -> episodes 0 .. P-1
        plan.append((i, "fwd", 0.0))
    for i in pair_idx:                 # paired inverses    -> episodes P .. 2P-1  (slot k -> k+P)
        plan.append((i, "inv", 1.0))
    for i in fwd_idx:                  # auxiliary forwards -> appended at the end
        plan.append((i, "fwd", 0.0))
    for i in fwd_idx:
        plan.append((i, "inv", 1.0))
    return plan, pair_idx, fwd_idx


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="Create a LeRobot dataset from a dataset_config string.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--dataset-config", help="composition string, e.g. '45*pair, 1*forward, 7*none, 1*forward'")
    src.add_argument("--config-file", help="yaml file carrying dataset_config (.value)")
    p.add_argument("--data-dir", default="pre_data",
                   help="folder with forward_data/inverse_data/image_data/pos_data .npy (default pre_data)")
    p.add_argument("--repo-id", default=None,
                   help="hub repo id (default: serdarbahar/task_exp_real_robot_<slug>_v1)")
    p.add_argument("--normalize-image", action="store_true",
                   help="divide image pixels by 255 (train.py does this; off = store raw, like the old uploader)")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--robot-type", default="xArm7")
    p.add_argument("--task-description", default="real robot")
    p.add_argument("--no-push", action="store_true", help="build locally but skip push_to_hub()")
    args = p.parse_args()

    config_str = args.dataset_config or dataset_config_from_yaml(args.config_file)
    kinds = parse_dataset_config(config_str)
    repo_id = f"serdarbahar/task_exp_real_{args.repo_id}" if args.repo_id else f"serdarbahar/task_exp_real_robot_{slugify(config_str)}"

    # ---- Load data (mirrors train.load_data) --------------------------------
    Y_fwd = np.load(os.path.join(args.data_dir, "forward_data.npy"))   # (N, T, J)
    Y_inv = np.load(os.path.join(args.data_dir, "inverse_data.npy"))   # (N, T, J)
    IMG   = np.load(os.path.join(args.data_dir, "image_data.npy"))     # (G, ...)
    POS   = np.load(os.path.join(args.data_dir, "pos_data.npy"))       # (n_pos, P)

    N = Y_fwd.shape[0]
    if Y_inv.shape[0] != N:
        raise SystemExit(f"forward/inverse demo counts differ: {N} vs {Y_inv.shape[0]}")
    if len(kinds) != N:
        raise SystemExit(
            f"dataset_config covers {len(kinds)} demos but the data has {N}. "
            f"Fix the counts so they sum to {N}  (config: '{config_str}')."
        )

    IMG = IMG.reshape(IMG.shape[0], -1).astype(np.float32)   # (G, image_dim)
    if args.normalize_image:
        IMG = IMG / 255.0
    POS = POS.astype(np.float32)                              # (n_pos, pos_dim)

    n_glasses = IMG.shape[0]
    image_dim = IMG.shape[1]
    n_pos = POS.shape[0]
    pos_dim = POS.shape[1] if POS.ndim > 1 else 1
    POS = POS.reshape(n_pos, pos_dim)
    n_joints = Y_fwd.shape[2]
    episode_length = Y_fwd.shape[1]

    # train.get_context: image = IMG[i // n_pos], position = POS[i % n_pos]
    def image_index(i):
        return i // n_pos

    def pos_index(i):
        return i % n_pos

    # ---- Episode plan + sanity checks --------------------------------------
    plan, pair_idx, fwd_idx = build_episode_plan(kinds)
    none_count = kinds.count("none")
    if not plan:
        raise SystemExit("config produced 0 episodes (all 'none'?). Nothing to upload.")

    used = sorted(set(i for i, _, _ in plan))
    max_img = max(image_index(i) for i in used)
    if max_img >= n_glasses:
        raise SystemExit(
            f"image_index reaches {max_img} but image_data has only {n_glasses} images "
            f"(n_pos={n_pos}). Data and config disagree on the glass/position grid."
        )

    P = len(pair_idx)
    print(f"config '{config_str}'")
    print(f"  {P} paired (-> {2*P} episodes), {len(fwd_idx)} forward-only, "
          f"{none_count} hidden ('none')")
    print(f"  total episodes: {len(plan)} | {episode_length} frames | {n_joints} joints | "
          f"pos_dim {pos_dim} | image_dim {image_dim} | grid {n_glasses}x{n_pos} | N={P}")
    print(f"  repo_id: {repo_id}\n")

    # ---- Features -----------------------------------------------------------
    pos_names = ["Position"] if pos_dim == 1 else [f"Position_{k}" for k in range(pos_dim)]
    features = {
        "action": {
            "dtype": "float32",
            "shape": (n_joints,),
            "names": [f"Joint {j+1}" for j in range(n_joints)],
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (1,),
            "names": ["Progress"],
        },
        "observation.environment_state": {
            "dtype": "float32",
            "shape": (1 + pos_dim + image_dim,),
            "names": ["Mode"] + pos_names + [f"Image_Dim_{i}" for i in range(image_dim)],
        },
    }

    sources = {"fwd": Y_fwd, "inv": Y_inv}

    # ---- Create + record ----------------------------------------------------
    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=args.fps,
        robot_type=args.robot_type,
        features=features,
        batch_encoding_size=1,
    )

    T = np.linspace(0, 1, episode_length)
    env_dim = 1 + pos_dim + image_dim

    for ep_idx, (demo_idx, source, mode) in enumerate(plan):
        trajectory = sources[source][demo_idx]              # (T, n_joints)
        pos_vec = POS[pos_index(demo_idx)]                  # (pos_dim,)
        image_vec = IMG[image_index(demo_idx)]              # (image_dim,)

        print(f"Recording episode {ep_idx}/{len(plan) - 1}  "
              f"(demo {demo_idx}, {source}, mode {mode:.0f}, "
              f"glass {image_index(demo_idx)}, rack {pos_index(demo_idx)})...")

        for frame_idx in range(episode_length):
            env = torch.zeros(env_dim, dtype=torch.float32)
            env[0] = mode
            env[1:1 + pos_dim] = torch.tensor(pos_vec, dtype=torch.float32)
            env[1 + pos_dim:] = torch.tensor(image_vec, dtype=torch.float32)
            frame = {
                "action": torch.tensor(trajectory[frame_idx, :], dtype=torch.float32),
                "observation.state": torch.tensor([T[frame_idx]], dtype=torch.float32),
                "observation.environment_state": env,
                "task": args.task_description,
            }
            dataset.add_frame(frame)

        dataset.save_episode()

    dataset.finalize()
    print(f"\nDataset creation complete: {len(plan)} episodes")

    if args.no_push:
        print("(--no-push) skipping push_to_hub()")
    else:
        dataset.push_to_hub()
        print(f"pushed to hub: {repo_id}")


if __name__ == "__main__":
    main()