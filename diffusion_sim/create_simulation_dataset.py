import torch
import numpy as np
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.dataset_tools import split_dataset
import argparse

# Define parser for dataset ID
parser = argparse.ArgumentParser(description="Create Simulation Dual Dataset")
parser.add_argument("--data_id", type=int, required=True, help="Dataset ID to use")
args = parser.parse_args()

# Define Features
features = {
    "action": {
        "dtype": "float32",
        "shape": (8,), 
        "names": ["Joint 1", "Joint 2", "Joint 3", "Joint 4", "Joint 5", "Joint 6", "Joint 7", "Gripper"]
    },
    "observation.state": {
        "dtype": "float32",
        "shape": (1,),
        "names": ["Progress"],
    },
    "observation.environment_state": {
        "dtype": "float32",
        "shape": (77,),
        "names": ["Mode", "Position"] + [f"Reduced_Image_Dim_{i}" for i in range(75)],
    }

}

# 2. Create the Dataset Instance
dataset = LeRobotDataset.create(
    repo_id=f"serdarbahar/task_exp_simulation_{args.data_id}",
    fps=30,
    robot_type="xArm7",
    features=features,
    batch_encoding_size=1,
)

# load perfect paired data for test seed 1

Y1 = np.load("data/perfect_paired/forward_perfect_paired_data.npy")
Y2 = np.load("data/perfect_paired/inverse_perfect_paired_data.npy")
Y1_Extra = np.load(f"data/{args.data_id}/forward_extra_data.npy")

C = np.zeros((Y1.shape[0] + Y1_Extra.shape[0],  75 + 1))
CI = np.load(f"data/{args.data_id}/perfect_paired/context_pretrained_features_lower_train_dim75.npy")
C1_Paired = np.load("data/perfect_paired/context_perfect_paired_data.npy")[:Y1.shape[0], 0]
C1_Extra = np.load(f"data/{args.data_id}/context_extra_data.npy")[:, 0]

C[:Y1.shape[0], 0] = C1_Paired
C[Y1.shape[0]:, 0] = C1_Extra
C[:Y1.shape[0], 1:] = CI[:Y1.shape[0], :]
C[Y1.shape[0]:, 1:] = CI[Y1.shape[0]:, :]

assert C.shape[0] == Y1.shape[0] + Y1_Extra.shape[0], "Context samples must match total episodes."

assert Y1.shape[0] == Y2.shape[0], "Y1 and Y2 must have the same number of samples."
assert Y1.shape[0] == 60, "Y1 and Y2 must have 60 samples."
assert Y1_Extra.shape[0] == 20, "Y1_Extra must have 20 samples."

number_of_episodes = 2 * Y1.shape[0] + Y1_Extra.shape[0]  # 60 forward + 60 inverse

assert Y1.shape[1] == 200, "Each episode must have 200 frames."
assert Y1_Extra.shape[1] == 200, "Each extra episode must have 200 frames."
episode_length = Y1.shape[1] 

assert C.shape[1] == 76, "Context must have 76 features."
assert Y1.shape[2] == 8, "Action dimension must be 8."
assert Y2.shape[2] == 8, "Action dimension must be 8."
assert Y1_Extra.shape[2] == 8, "Extra action dimension must be 8."

# time axis
T = np.linspace(0, 1, episode_length)

for ep_idx in range(number_of_episodes):
    
    print(f"Recording episode {ep_idx}...")    
    
    task_description = "simulation seed 2 perfect paired data"
    
    for frame_idx in range(episode_length):
        frame = {
            "action": torch.zeros(8, dtype=torch.float32),
            "observation.state": torch.zeros(1, dtype=torch.float32),
            "observation.environment_state": torch.zeros(77, dtype=torch.float32),
            "task": task_description
        }
        
        frame["observation.state"] = torch.tensor([T[frame_idx]], dtype=torch.float32)
        if ep_idx < Y1.shape[0]:
            frame["action"] = torch.tensor(Y1[ep_idx, frame_idx, :], dtype=torch.float32)
            frame["observation.environment_state"][1:] = torch.tensor(C[ep_idx, :], dtype=torch.float32)
            frame["observation.environment_state"][0] = 0.0  # forward mode
        elif ep_idx < 2 * Y1.shape[0]:
            inv_ep_idx = ep_idx - Y1.shape[0]
            frame["action"] = torch.tensor(Y2[inv_ep_idx, frame_idx, :], dtype=torch.float32)
            frame["observation.environment_state"][1:] = torch.tensor(C[inv_ep_idx, :], dtype=torch.float32)
            frame["bservation.environment_state"][0] = 1.0  # inverse mode
        else:
            extra_idx = ep_idx - 2 * Y1.shape[0]
            frame["action"] = torch.tensor(Y1_Extra[extra_idx, frame_idx, :], dtype=torch.float32)
            frame["observation.environment_state"][1:] = torch.tensor(C[Y1.shape[0] + extra_idx, :], dtype=torch.float32)
            frame["observation.environment_state"][0] = 0.0  # forward mode

        # 5. Add Frame
        dataset.add_frame(frame)

    # 6. Save Episode
    dataset.save_episode()
o
# 7. Finalize Dataset
dataset.finalize()

print("Dataset creation complete!")

# 8. Push Dataset to Hub
dataset.push_to_hub()