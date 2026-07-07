from pathlib import Path

import torch
import numpy as np

from sim.simulation.utils import *
import pandas as pd

# Data directory relative to this file
DATA_DIR = Path(__file__).parent.parent / "data"
PREDICTED_DATA_DIR =Path(__file__).parent.parent / "diffusion_traj"
RESULTS_DIR = Path(__file__).parent.parent / "results"
XFORW, XINV = 0.50, 0.60
object_type = 'cylinder'

folders = ["1/", "2/", "3/", "4/", "5/", "6/", "7/", "8/"]
errors = []

for j in range(len(folders)):

    folder = folders[j]

    errors.append([])

    Y1_Paired = torch.tensor(np.load(DATA_DIR / "perfect_paired/forward_perfect_paired_data.npy"), dtype=torch.float32)
    Y2_Paired = torch.tensor(np.load(DATA_DIR / "perfect_paired/inverse_perfect_paired_data.npy"), dtype=torch.float32)

    Y1_Extra = torch.tensor(np.load(DATA_DIR / (folder + "forward_extra_data.npy")), dtype=torch.float32)
    Y2_Extra = torch.tensor(np.load(DATA_DIR / (folder + "inverse_extra_data.npy")), dtype=torch.float32)

    Y1 = torch.cat((Y1_Paired, Y1_Extra), dim=0)
    Y2 = torch.cat((Y2_Paired, Y2_Extra), dim=0)

    C1_Paired = torch.tensor(np.load(DATA_DIR / "perfect_paired/context_perfect_paired_data.npy"), dtype=torch.float32)[:80, [0]]
    C1_Extra = torch.tensor(np.load(DATA_DIR / (folder + "context_extra_data.npy")), dtype=torch.float32)[:, [0]]
    C1 = torch.cat((C1_Paired, C1_Extra), dim=0)

    Y2_Test = np.load(DATA_DIR / (folder + "inverse_test_data.npy"))

    context_test_data = np.load(DATA_DIR / (folder + "context_pretrained_features_lower_test_dim75.npy"))
    high_level_test_context_data = np.load(DATA_DIR / (folder + "high_level_test_context_data.npy"))

    normalization_values = {"traj": {}, "context": {}}
    for i in range(Y1.shape[2]):
        normalization_values["traj"][i] = {
            "min": min(Y1[:, :, i].min(), Y2[:, :, i].min()),
            "max": max(Y1[:, :, i].max(), Y2[:, :, i].max())
        }
        normalization_values["context"][0] = {
            "min": -0.15,
            "max": 0.15
        }

    predicted_data = np.load(PREDICTED_DATA_DIR / (folder + "predicted_inverse_actions.npy"))#f"mvae_sim_{j+1}_test_pred_inv_from_fwd.npy"))
    #predicted_data = np.load(PREDICTED_DATA_DIR / (folder + f"mvae_sim_8_v4_test_pred_inv_from_fwd.npy"))

    forward = False
    modalities = [0, 1, 2]  # sphere, box, cylinder
    for modality in modalities:

        errors[-1].append([])

        indices = [i for i in range(0, 10)] if modality == 0 else ([i for i in range(10, 20)] if modality == 1 else [i for i in range(20, 30)])
        object_type = 'sphere' if modality == 0 else 'box'
        
        for i in indices:

            y_position = high_level_test_context_data[i, 6]
            # if abs(y_position) > 0.08: 
            #     continue

            ground_truth_index = i

            unnormalized_traj = predicted_data[i]
            ground_truth = Y2_Test[ground_truth_index, :, :]

            ground_truth = ground_truth / np.pi
            ground_truth *= 180

            unnormalized_traj = unnormalized_traj / np.pi
            unnormalized_traj *= 180

            # jerk = third time derivative (per-frame finite differences along time axis)
            gt_jerk = np.diff(ground_truth, n=3, axis=0)
            pred_jerk = np.diff(unnormalized_traj, n=3, axis=0)

            # jerk rmse
            jerk_rmse = np.mean((gt_jerk - pred_jerk) ** 2) ** 0.5
            errors[-1][-1].append(jerk_rmse)


# errors = np.array(errors) # 5, 3, 10
# errors = errors.reshape(len(folders), -1)
# errors = errors.mean(axis=1) # 5, 3, 10 -> 5

# for j in range(len(folders)):
#     run_folder = folders[j]
#     print(f"Run: {run_folder}, Mean Jerk RMSE: {errors[j]:.6f}")

# print(f"Average Jerk RMSE across all runs: {errors.mean():.6f}")


errors = np.array(errors) # 5, 3, 10
errors_avg = np.array(errors) # 5, 3, 10
print(errors_avg.mean())
errors_avg = errors_avg.reshape(len(folders), -1)
errors_avg = errors_avg.mean(axis=0, keepdims=True) # 1, 30
# write errors to a csv
columns = [f"Case {i+1}" for i in range(30)]
df = pd.DataFrame(errors.reshape(8, -1), columns=columns)
save_path = RESULTS_DIR / "csv/mvae_jerk_errors.csv"
df.to_csv(save_path, index=False)