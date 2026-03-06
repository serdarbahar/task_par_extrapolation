import os
from pathlib import Path

import torch
import numpy as np
from scipy.spatial.transform import Rotation as R
import matplotlib.pyplot as plt

from sim.simulation import environment
from sim.simulation.utils import *
from sim.model import model_noisy_paired as dual_enc_dec_cnmp
from sim.model import model_predict

# Data directory relative to this file
DATA_DIR = Path(__file__).parent.parent / "data"
MODEL_DIR = Path(__file__).parent.parent.parent / "model" / "save"
RESULTS_DIR = Path(__file__).parent.parent / "results"

XFORW, XINV = 0.50, 0.60

folders = ["1/", "2/", "3/", "4/", "5/"]
subfolders = ["run2/", "run2/", "run2/", "run1/", "run1/"]

for j in range(len(folders)):

    folder = folders[j]
    subfolder = subfolders[j]
    Y1_Paired = torch.tensor(np.load(DATA_DIR / "noisy_paired" / "forward_noisy_paired_data.npy"), dtype=torch.float32)
    Y2_Paired = torch.tensor(np.load(DATA_DIR / "noisy_paired" / "inverse_noisy_paired_data.npy"), dtype=torch.float32)

    Y1_Extra = torch.tensor(np.load(DATA_DIR / folder / "forward_extra_data.npy"), dtype=torch.float32)
    Y2_Extra = torch.tensor(np.load(DATA_DIR / folder / "inverse_extra_data.npy"), dtype=torch.float32)

    Y1 = torch.cat((Y1_Paired, Y1_Extra), dim=0)
    Y2 = torch.cat((Y2_Paired, Y2_Extra), dim=0)

    context_test_data = np.load(DATA_DIR / folder / "context_pretrained_features_lower_test_dim75.npy")
    high_level_test_context_data = np.load(DATA_DIR / folder / "high_level_test_context_data.npy")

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
    modalities = [2]  # sphere, box, cylinder
    for modality in modalities:
        indices = [i for i in range(0, 10)] if modality == 0 else ([i for i in range(10, 20)] if modality == 1 else [i for i in range(20, 30)])
        object_type = 'sphere' if modality == 0 else 'box'

        for i in indices:

            x_position = XFORW if forward else XINV
            y_position = high_level_test_context_data[i, 6]
            orientation = high_level_test_context_data[i, 3:6]
            size = high_level_test_context_data[i, :3]

            print(size)
            print(f"Object {i+1}: unnormalized y={y_position}")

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
            model = dual_enc_dec_cnmp.DualEncoderDecoder(d_x=1, d_y1=8, d_y2=8, d_param=75+2)
            model.load_state_dict(torch.load(MODEL_DIR / folder / subfolder / 'noisy_paired.pth', weights_only=True))
            model.eval()

            context_data = torch.zeros((1, 75 + 2), dtype=torch.float32)
            context_data[0, 0] = (y_position - normalization_values['context'][0]['min']) / \
                                    (normalization_values['context'][0]['max'] - normalization_values['context'][0]['min'])
            context_data[0, 1] = (y_position - normalization_values['context'][0]['min']) / \
                                    (normalization_values['context'][0]['max'] - normalization_values['context'][0]['min'])
            context_data[0, 2:] = torch.tensor(context_test_data[i, :], dtype=torch.float32)

            print(f"Object {i+1}: normalized y={context_data[0, 0].item()}")
            print("--------------------------")

            condition_points = []
            condition_points.append([0.0, Y1[0, 0, :]]) 

            env = environment.BaseXArm7Env('gui')
            x_position = XFORW if forward else XINV
            objects[0]['pos'] = [x_position, y_position, 1.0]

            env.reset(objects=objects)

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

            for i in range(traj_mean.shape[0]):
                target = {
                    0: traj_mean[i][0] * (normalization_values['traj'][0]['max'] - normalization_values['traj'][0]['min']) + normalization_values['traj'][0]['min'],
                    1: traj_mean[i][1] * (normalization_values['traj'][1]['max'] - normalization_values['traj'][1]['min']) + normalization_values['traj'][1]['min'],
                    2: traj_mean[i][2] * (normalization_values['traj'][2]['max'] - normalization_values['traj'][2]['min']) + normalization_values['traj'][2]['min'],
                    3: traj_mean[i][3] * (normalization_values['traj'][3]['max'] - normalization_values['traj'][3]['min']) + normalization_values['traj'][3]['min'],
                    4: traj_mean[i][4] * (normalization_values['traj'][4]['max'] - normalization_values['traj'][4]['min']) + normalization_values['traj'][4]['min'],
                    5: traj_mean[i][5] * (normalization_values['traj'][5]['max'] - normalization_values['traj'][5]['min']) + normalization_values['traj'][5]['min'],
                    6: traj_mean[i][6] * (normalization_values['traj'][6]['max'] - normalization_values['traj'][6]['min']) + normalization_values['traj'][6]['min'],
                    7: 0.525 if traj_mean[i][7] * (normalization_values['traj'][7]['max'] - normalization_values['traj'][7]['min']) + normalization_values['traj'][7]['min'] > 0.4 else traj_mean[i][7] * (normalization_values['traj'][7]['max'] - normalization_values['traj'][7]['min']) + normalization_values['traj'][7]['min'] 
                }
                env._set_joint_position(target, max_iters=200)

                print(traj_mean[i][7] * (normalization_values['traj'][7]['max'] - normalization_values['traj'][7]['min']) + normalization_values['traj'][7]['min'])

            print()

            env._wait_for_stable_state()
            env._wait_for_stable_state()
            env.reset()

