import argparse
import torch
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

# ---------------------------------------------------------------------------
# Dataset layout definitions
# ---------------------------------------------------------------------------
# Each layout is a list of blocks. Each block is (source, start, end, image_idx, mode):
#   source     -- "fwd" or "inv": which .npy file the trajectories come from
#   start, end -- slice into that file
#   image_idx  -- index into context_data (0..3)
#   mode       -- 0.0 (forward) or 1.0 (inverse)
# Episodes are laid out by concatenating blocks in order.

LAYOUTS = {
    # 40 paired (fwd+inv) + 2 aux fwd + 2 aux inv  ->  84 episodes
    "20_1": [
        ("fwd",  0, 20, 0, 0.0),
        ("fwd", 20, 40, 1, 0.0),
        ("inv",  0, 20, 0, 1.0),
        ("inv", 20, 40, 1, 1.0),
        ("fwd", 40, 41, 2, 0.0),
        ("fwd", 41, 42, 3, 0.0),
        ("inv", 40, 41, 2, 1.0),
        ("inv", 41, 42, 3, 1.0),
    ],
    # 40 paired (fwd+inv) + 20 aux fwd + 20 aux inv  ->  120 episodes
    "20_10": [
        ("fwd",  0, 20, 0, 0.0),
        ("fwd", 20, 40, 1, 0.0),
        ("inv",  0, 20, 0, 1.0),
        ("inv", 20, 40, 1, 1.0),
        ("fwd", 40, 50, 2, 0.0),
        ("fwd", 50, 60, 3, 0.0),
        ("inv", 40, 50, 2, 1.0),
        ("inv", 50, 60, 3, 1.0),
    ],
    # 20 paired fwd + 20 paired inv on held-out images (2, 3)  ->  40 episodes
    "test": [
        ("fwd",  0, 10, 2, 0.0),
        ("fwd", 10, 20, 3, 0.0),
        ("inv",  0, 10, 2, 1.0),
        ("inv", 10, 20, 3, 1.0),
    ],
}

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Create real-robot LeRobot dataset")
parser.add_argument(
    "--config",
    choices=list(LAYOUTS.keys()),
    required=True,
    help="Which dataset configuration to build",
)
args = parser.parse_args()

layout = LAYOUTS[args.config]
repo_id = f"serdarbahar/task_exp_real_robot_{args.config}_v1"

# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------
features = {
    "action": {
        "dtype": "float32",
        "shape": (7,),
        "names": [
            "Joint 1", "Joint 2", "Joint 3", "Joint 4",
            "Joint 5", "Joint 6", "Joint 7",
        ],
    },
    "observation.state": {
        "dtype": "float32",
        "shape": (1,),
        "names": ["Progress"],
    },
    "observation.environment_state": {
        "dtype": "float32",
        "shape": (1 + 4 + 1764,),
        "names": ["Mode"] + ["Fwd Position X", "Fwd Position Y"] + ["Inv Position X", "Inv Position Y"] + [f"Image_Dim_{i}" for i in range(1764)],
    },
}

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------

if args.config == "20_1":
    Y_fwd = np.load("real_robot_data/extrapolation20_1/forward_data.npy")     # (N_fwd, 200, 9)
    Y_inv = np.load("real_robot_data/extrapolation20_1/inverse_data.npy")     # (N_inv, 200, 9)
    ctx_imgs = np.load("real_robot_data/extrapolation20_1/context_data.npy")  # (4, 1764) or (4, 42, 42)
elif args.config == "20_10":
    Y_fwd = np.load("real_robot_data/extrapolation20_10/forward_data.npy")     # (N_fwd, 200, 9)
    Y_inv = np.load("real_robot_data/extrapolation20_10/inverse_data.npy")     # (N_inv, 200, 9)
    ctx_imgs = np.load("real_robot_data/extrapolation20_1/context_data.npy")  # (4, 1764
elif args.config == "test":
    Y_fwd = np.load("real_robot_data/extrapolation20_10/forward_data.npy")[40:60,:,:]     # (20, 200, 9)
    Y_inv = np.load("real_robot_data/extrapolation20_10/inverse_data.npy")[40:60,:,:]     # (20, 200, 9)
    ctx_imgs = np.load("real_robot_data/extrapolation20_1/context_data.npy")  # (4, 1764
else:
    raise ValueError(f"Unknown config '{args.config}'")

ctx_imgs = ctx_imgs.reshape(4, -1)                      # (4, 1764)
ctx_fwd_pos = Y_fwd[:, 0, -2:].copy()                                # (N_fwd, 2) - use first frame's position as context
ctx_inv_pos = Y_inv[:, 0, -2:].copy()                                # (N_inv, 2) - use first frame's position as context
Y_fwd = Y_fwd[:, :, :7].copy()  # (N_fwd, 200, 7) - drop position from trajectory
Y_inv = Y_inv[:, :, :7].copy()  # (N_inv, 200, 7) - drop position from trajectory

assert Y_fwd.shape[1:] == (200, 7), f"forward_data shape mismatch: {Y_fwd.shape}"
assert Y_inv.shape[1:] == (200, 7), f"inverse_data shape mismatch: {Y_inv.shape}"
assert ctx_imgs.shape == (4, 42 * 42), f"context_data shape mismatch: {ctx_imgs.shape}"

# ---------------------------------------------------------------------------
# Resolve layout -> per-episode (trajectory, mode, image_vec)
# ---------------------------------------------------------------------------
sources = {"fwd": Y_fwd, "inv": Y_inv}

episodes = []
for src, start, end, img_idx, mode in layout:
    arr = sources[src]
    assert end <= arr.shape[0], (
        f"Block ({src}, {start}:{end}) exceeds available data (shape {arr.shape[0]})"
    )
    for i in range(start, end):
        episodes.append((arr[i], mode, ctx_fwd_pos[i], ctx_inv_pos[i], ctx_imgs[img_idx]))

number_of_episodes = len(episodes)
episode_length = Y_fwd.shape[1]  # 200

print(f"Config '{args.config}': {number_of_episodes} episodes, {episode_length} frames each")

# ---------------------------------------------------------------------------
# Create dataset
# ---------------------------------------------------------------------------
dataset = LeRobotDataset.create(
    repo_id=repo_id,
    fps=30,
    robot_type="xArm7",
    features=features,
    batch_encoding_size=1,
)

T = np.linspace(0, 1, episode_length)

for ep_idx, (trajectory, mode, fwd_pos, inv_pos, image_vec) in enumerate(episodes):
    print(f"Recording episode {ep_idx}/{number_of_episodes - 1}...")
    task_description = "real robot"

    for frame_idx in range(episode_length):
        frame = {
            "action": torch.tensor(trajectory[frame_idx, :], dtype=torch.float32),
            "observation.state": torch.tensor([T[frame_idx]], dtype=torch.float32),
            "observation.environment_state": torch.zeros(1 + 4 + 1764, dtype=torch.float32),
            "task": task_description,
        }
        frame["observation.environment_state"][0] = mode
        frame["observation.environment_state"][1:3] = torch.tensor(fwd_pos, dtype=torch.float32)
        frame["observation.environment_state"][3:5] = torch.tensor(inv_pos, dtype=torch.float32)
        frame["observation.environment_state"][5:] = torch.tensor(image_vec, dtype=torch.float32)
        dataset.add_frame(frame)

    dataset.save_episode()

dataset.finalize()
print(f"Dataset creation complete: {number_of_episodes} episodes")
dataset.push_to_hub()