from pathlib import Path

import torch
import numpy as np
from scipy.spatial.transform import Rotation as R
import matplotlib.pyplot as plt

from sim.simulation import environment
from sim.simulation.utils import *
from sim.model import model_perfect_paired_old as dual_enc_dec_cnmp
from sim.model import model_predict

import pandas as pd

# Data directory relative to this file
DATA_DIR = Path(__file__).parent.parent / "data"
MODEL_DIR = Path(__file__).parent.parent.parent / "model" / "save"
RESULTS_DIR = Path(__file__).parent.parent / "results"
XFORW, XINV = 0.50, 0.60
object_type = 'cylinder'

folders = ["1/", "2/", "3/"]
subfolders = ["run2", "run1", "run1", "run2", "run2", "run2", "run1", "run1", "run2"]
noise_seeds = [1, 2, 3, 4, 5, 6, 7, 8, 9]
errors = []

for noise_seed in noise_seeds:

    errors.append([])
    subfolder = subfolders[noise_seed - 1]

    for folder in folders:

        errors[-1].append([])


        errors[-1][-1].append([])

        Y1_Paired = torch.tensor(np.load(DATA_DIR / f"perfect_paired_obsnoise{noise_seed}/forward_perfect_paired_data.npy"), dtype=torch.float32)
        Y2_Paired = torch.tensor(np.load(DATA_DIR / f"perfect_paired_obsnoise{noise_seed}/inverse_perfect_paired_data.npy"), dtype=torch.float32)

        Y1_Extra = torch.tensor(np.load(DATA_DIR / (folder + f"obsnoise{noise_seed}/forward_extra_obsnoise_data.npy")), dtype=torch.float32)
        Y2_Extra = torch.tensor(np.load(DATA_DIR / (folder + f"obsnoise{noise_seed}/inverse_extra_obsnoise_data.npy")), dtype=torch.float32)

        Y1 = torch.cat((Y1_Paired, Y1_Extra), dim=0)
        Y2 = torch.cat((Y2_Paired, Y2_Extra), dim=0)

        C1_Paired = torch.tensor(np.load(DATA_DIR / f"perfect_paired_obsnoise{noise_seed}/context_perfect_paired_data.npy"), dtype=torch.float32)[:80, [0]]
        C1_Extra = torch.tensor(np.load(DATA_DIR / (folder + f"obsnoise{noise_seed}/context_extra_obsnoise_data.npy")), dtype=torch.float32)[:, [0]]
        C1 = torch.cat((C1_Paired, C1_Extra), dim=0)

        Y2_Test = np.load(DATA_DIR / (folder + f"obsnoise{noise_seed}/inverse_test_obsnoise_data.npy"))

        context_test_data = np.load(DATA_DIR / (folder + f"obsnoise{noise_seed}/context_pretrained_features_lower_test_dim75.npy"))
        high_level_test_context_data = np.load(DATA_DIR / (folder + f"obsnoise{noise_seed}/high_level_test_context_data.npy"))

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

        forward = False
        modalities = [0, 1, 2]  # sphere, box, cylinder
        for modality in modalities:

            errors[-1][-1][-1].append([])

            indices = [i for i in range(0, 10)] if modality == 0 else ([i for i in range(10, 20)] if modality == 1 else [i for i in range(20, 30)])
            object_type = 'sphere' if modality == 0 else 'box'
            
            for i in indices:

                x_position = XFORW if forward else XINV
                y_position = high_level_test_context_data[i, 6]
                orientation = high_level_test_context_data[i, 3:6]
                size = high_level_test_context_data[i, :3]

                #if abs(y_position) < 0.05:
                #    y_position = 0.07 if y_position >= 0 else -0.07
                
                #print(f"Object {i+1}: unnormalized y={y_position}")

                objects = [
                    {'name': 'obj',
                    'type': object_type,
                    'pos': [x_position, y_position, 1.0],
                    'quat': R.from_euler('xyz', orientation, degrees=False).as_quat().tolist(),
                    'size': size,
                    'rgba': [0, 0, 1, 1],  # Blue color
                    'friction': [1.2, 0.5, 0.5],  # High friction for stability
                    'density': 1000}
                ]

                time_len=200
                model = dual_enc_dec_cnmp.DualEncoderDecoder(d_x=1, d_y1=8, d_y2=8, d_param=75+1)
                model.load_state_dict(torch.load(MODEL_DIR / (folder + subfolder + f'/perfect_paired_obsnoise{noise_seed}.pth'), weights_only=True))
                model.eval()

                context_data = torch.zeros((1, 75 + 1), dtype=torch.float32)
                context_data[0, 0] = (y_position - normalization_values['context'][0]['min']) / \
                                        (normalization_values['context'][0]['max'] - normalization_values['context'][0]['min'])
                context_data[0, 1:] = torch.tensor(context_test_data[i, :], dtype=torch.float32)

                #print(f"Object {i+1}: normalized y={context_data[0, 0].item()}")
                #print("--------------------------")

                condition_points = []
                condition_points.append([0.0, Y1[0, 0, :]]) 

                x_position = XFORW if forward else XINV
                objects[0]['pos'] = [x_position, y_position, 1.0]

                traj = model_predict.predict_forward(
                    model=model,
                    time_len = time_len,
                    context = context_data,
                    condition_points = condition_points,
                    d_x = 1,
                    d_y1 = 8,
                    d_y2 = 8) if forward else \
                    model_predict.predict_inverse(
                    model=model,
                    time_len = time_len,
                    context = context_data,
                    condition_points = condition_points,
                    d_x = 1,
                    d_y1 = 8,
                    d_y2 = 8)

                traj_mean, _ = traj

                unnormalized_traj = np.zeros_like(traj_mean)
                for j in range(traj_mean.shape[0]):
                    for k in range(traj_mean.shape[1]):
                        unnormalized_traj[j, k] = traj_mean[j, k] *  (normalization_values['traj'][k]['max'] - 
                                                            normalization_values['traj'][k]['min']) + (
                                                            normalization_values['traj'][k]['min'])
                    
                ground_truth_index = i
                ground_truth = Y2_Test[ground_truth_index, :, :7]

                ground_truth = ground_truth / np.pi
                ground_truth *= 180

                unnormalized_traj = unnormalized_traj / np.pi
                unnormalized_traj *= 180

                # mse
                mse_value = np.mean((ground_truth[:, :7] - unnormalized_traj[:, :7]) ** 2) ** 0.5
                errors[-1][-1][-1][-1].append(mse_value)

errors = np.array(errors) # 9, 3, 2, 3, 10
errors = errors.reshape(len(noise_seeds), len(folders), -1) # 9, 3, 2, 30

errors = errors.mean(axis=(2))

print(errors.mean(axis=1))
print(errors.std(axis=1))

# perform pair-wise t-tests between noise seeds for each model
from scipy.stats import ttest_rel

for i in range(len(noise_seeds)):
    for j in range(i+1, len(noise_seeds)):
        t_stat, p_value = ttest_rel(errors[i], errors[j])
        #print(f"Noise Seed {noise_seeds[i]} vs Noise Seed {noise_seeds[j]}: t-statistic={t_stat:.4f}, p-value={p_value:.4f}")
        
#print("Mean RMSE by Noise Seed:")
#print(errors.mean(axis=1))
#print(errors.std(axis=1))
# print(errors.mean(axis=(1, 2, 3, 4)))
# print(errors.std(axis=(1, 2, 3, 4)))

"""
# --- Option 1: A simple, flat table format ---

# Reshape the 3D array into a 2D array
# This will result in 5 rows (one for each model) and 30 columns (3 modalities x 10 cases)
reshaped_data = errors.reshape(len(folders), 30)

print("Averaged Trajectory Errors:", reshaped_data.mean())

# Create a pandas DataFrame for better labeling
# Create column headers to identify each modality and case
modalities = ['Modality A', 'Modality B', 'Modality C']
cases = [f'Case {i+1}' for i in range(10)]
columns = [f'{mod} - {case}' for mod in modalities for case in cases]

# Create row headers (index) to identify each model
index = [f'Model {i+1}' for i in range(len(folders))]

df = pd.DataFrame(reshaped_data, index=index, columns=columns)

# --- Save to a CSV file (Recommended Method) ---
# This file can be directly opened with Excel
save_path = RESULTS_DIR / "csv/traj_errors_perfect_paired_obsnoise1_v3.csv"
df.to_csv(save_path)
"""

