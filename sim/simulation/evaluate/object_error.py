import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

from sim.simulation import environment
from sim.simulation.utils import *

import pandas as pd

# Data directory relative to this file
DATA_DIR = Path(__file__).parent.parent / "data"
PREDICTED_DATA_DIR = Path(__file__).parent.parent / "mvae_traj"
RESULTS_DIR = Path(__file__).parent.parent / "results"

XFORW, XINV = 0.50, 0.60

folders = ["1/", "2/", "3/", "4/", "5/", "6/", "7/", "8/"]
errors = []
for j in range(len(folders)):

    print(f"Processing folder: {folders[j]}")

    folder = folders[j]

    errors.append([])

    Y2_Test = np.load(DATA_DIR / folder / "inverse_test_data.npy")
    high_level_test_context_data = np.load(DATA_DIR / folder / "high_level_test_context_data.npy")

    # Pre-predicted MVAE inverse trajectories (already unnormalized joint angles)
    predicted_data = np.load(
        PREDICTED_DATA_DIR / folder / "pred_inv_ten_uniform.npy"
    )

    forward = False
    modalities = [0, 1, 2]  # sphere, box, cylinder
    for modality in modalities:
        print(f"    Processing modality: {modality}")

        errors[-1].append([])

        indices = (
            list(range(0, 10)) if modality == 0
            else (list(range(10, 20)) if modality == 1 else list(range(20, 30)))
        )
        object_type = 'sphere' if modality == 0 else ('box' if modality == 1 else 'cylinder')

        for i in indices:

            x_position = XFORW if forward else XINV
            y_position = high_level_test_context_data[i, 6]
            orientation = high_level_test_context_data[i, 3:6]
            size = high_level_test_context_data[i, :3]

            objects = [
                {'name': 'obj',
                 'type': object_type,
                 'pos': [x_position, y_position, 1.0],
                 'quat': R.from_euler('xyz', orientation, degrees=False).as_quat().tolist(),
                 'size': size,
                 'rgba': [0, 0, 1, 1],
                 'friction': [1.2, 0.5, 0.5],
                 'density': 1000}
            ]

            env = environment.BaseXArm7Env('offscreen')
            env.reset(objects=objects)

            # --- Predicted (MVAE) rollout ---
            pred_traj = predicted_data[i][8:]

            for k in range(pred_traj.shape[0]):
                target = {dof: pred_traj[k][dof] for dof in range(8)}
                env._set_joint_position(target, max_iters=200)

            env._wait_for_stable_state()
            env._wait_for_stable_state()

            object_final_position = env.get_object_position(env.data, 'obj')

            # --- Ground-truth rollout ---
            env.reset(objects=objects)
            gt_traj = Y2_Test[i]

            for k in range(gt_traj.shape[0]):
                target = {dof: gt_traj[k][dof] for dof in range(8)}
                env._set_joint_position(target, max_iters=200)

            env._wait_for_stable_state()
            env._wait_for_stable_state()

            object_gt_final_position = env.get_object_position(env.data, 'obj')

            errors[-1][-1].append(
                np.linalg.norm(object_final_position - object_gt_final_position)
            )

            env.reset()

errors = np.array(errors)
print(errors.shape)
print(errors.mean())

# Reshape (n_models, 3, 10) -> (n_models, 30)
reshaped_data = errors.reshape(len(folders), 30)

modality_names = ['Modality A', 'Modality B', 'Modality C']
cases = [f'Case {i+1}' for i in range(10)]
columns = [f'{mod} - {case}' for mod in modality_names for case in cases]
index = [f'Model {i+1}' for i in range(len(folders))]

df = pd.DataFrame(reshaped_data, index=index, columns=columns)

save_path = os.path.join(RESULTS_DIR, 'csv', 'mvarobsmasked_tenuni_object_errors.csv')
df.to_csv(save_path)