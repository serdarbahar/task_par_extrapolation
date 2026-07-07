from pathlib import Path

import torch
import numpy as np
from scipy.spatial.transform import Rotation as R
import matplotlib.pyplot as plt

from sim.simulation import environment
from sim.simulation.utils import *
from sim.model import model_perfect_paired as dual_enc_dec_cnmp
from sim.model import model_predict

import pandas as pd

# Data directory relative to this file
DATA_DIR = Path(__file__).parent.parent / "data"
MODEL_DIR = Path(__file__).parent.parent.parent / "model" / "runs_best"
RESULTS_DIR = Path(__file__).parent.parent / "results"
XFORW, XINV = 0.50, 0.60
object_type = 'cylinder'

# iterate runs dir and append the dirs to a run_folders list
# 
run_folders = sorted([dir.name for dir in MODEL_DIR.iterdir() if dir.is_dir()])
#run_folders = ["1_run1_1779354958"]#, "2/", "3/", "4/", "5/"]
errors = []

for j in range(len(run_folders)):

    #folder = data_folders[j]
    run_folder = run_folders[j]
    folder = run_folder.split("_")[0] + "/"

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

    Y1_Test = np.load(DATA_DIR / (folder + "forward_test_data.npy"))
    Y1_Test = torch.tensor(Y1_Test, dtype=torch.float32)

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

    forward = False
    modalities = [0, 1, 2]  # sphere, box, cylinder
    for modality in modalities:

        errors[-1].append([])

        indices = [i for i in range(0, 10)] if modality == 0 else ([i for i in range(10, 20)] if modality == 1 else [i for i in range(20, 30)])
        object_type = 'sphere' if modality == 0 else 'box'
        
        for i in indices:

            x_position = XFORW if forward else XINV
            y_position = high_level_test_context_data[i, 6]
            orientation = high_level_test_context_data[i, 3:6]
            size = high_level_test_context_data[i, :3]

            #if abs(y_position) > 0.08: 
            #    continue
            #    y_position = 0.07 if y_position >= 0 else -0.07
            
            #print(f"Object {i+1}: unnormalized y={y_position}")

            print(y_position)
            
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
            if folder == "3/":
                model = dual_enc_dec_cnmp.DualEncoderDecoder(d_x=1, d_y1=8, d_y2=8, d_param=75+1, activation=torch.nn.ReLU())
                model.load_state_dict(torch.load(MODEL_DIR / (run_folder + '/final_ema.pth'), weights_only=True))
            else:
                model = dual_enc_dec_cnmp.DualEncoderDecoder(d_x=1, d_y1=8, d_y2=8, d_param=75+1)
                model.load_state_dict(torch.load(MODEL_DIR / (run_folder + '/perfect_paired.pth'), weights_only=True))


            model.eval()

            context_data = torch.zeros((1, 75 + 1), dtype=torch.float32)
            context_data[0, 0] = (y_position - normalization_values['context'][0]['min']) / \
                                    (normalization_values['context'][0]['max'] - normalization_values['context'][0]['min'])
            context_data[0, 1:] = torch.tensor(context_test_data[i, :], dtype=torch.float32)

            #print(f"Object {i+1}: normalized y={context_data[0, 0].item()}")
            #print("--------------------------")

            condition_points = []
            T = torch.linspace(0, 1, steps=time_len).unsqueeze(1)  # Shape: (time_len, 1)
            for t in [0]:  # Initial, middle, and final time steps
                condition_points.append([T[t].item(), Y1_Test[i, t, :]])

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



errors = np.array(errors) # 5, 3, 10

errors = errors.reshape(len(run_folders), -1)
errors_mean = errors.mean(axis=1) # 5, 3, 10 -> 5
errors_std = errors.std(axis=1)

for j in range(len(run_folders)):
    run_folder = run_folders[j]

    print(f"Run: {run_folder}, Mean Jerk RMSE: {errors_mean[j]:.6f}")#, Std Jerk RMSE: {errors_std[j]:.6f}, maximum Jerk RMSE: {errors[j].max():.6f}, minimum Jerk RMSE: {errors[j].min():.6f}")

print(f"Overall Mean Jerk RMSE: {errors_mean.mean():.6f}")
      
"""
errors = np.array(errors)
errors_mean = errors.mean(axis=(1,2))

results_dict = []
for j in range(len(run_folders)):
    run_folder = run_folders[j]
    folder = run_folder.split("_")[0] + "/"
    results_dict.append({
        "data_dir": run_folder.split("_")[0],
        "run_folder": run_folder,
        "error_mean": errors_mean[j],
    })

results_dict = sorted(results_dict, key=lambda x: (x["data_dir"], x["error_mean"]))
for result in results_dict:
    print(f"Run: {result['run_folder']}, Mean Jerk RMSE: {result['error_mean']:.4f}") 



errors = np.array(errors) # 5, 3, 10
errors_avg = np.array(errors) # 5, 3, 10
errors_avg = errors_avg.reshape(len(run_folders), -1)
errors_avg = errors_avg.mean(axis=0, keepdims=True) # 1, 30
# write errors to a csv
columns = [f"Case {i+1}" for i in range(30)]

df = pd.DataFrame(errors.reshape(1, -1), columns=columns)
save_path = RESULTS_DIR / "csv/ours_jerk_errors.csv"
df.to_csv(save_path, index=False)
"""