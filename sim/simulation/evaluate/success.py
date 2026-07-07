import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

from sim.simulation import environment
from sim.simulation.utils import *

# Data directory relative to this file
DATA_DIR = Path(__file__).parent.parent / "data"
PREDICTED_DATA_DIR = Path(__file__).parent.parent / "mvae_traj"
RESULTS_DIR = Path(__file__).parent.parent / "results"

XFORW, XINV = 0.50, 0.60

folders = ["1/", "2/", "3/", "4/", "5/", "6/", "7/", "8/"]

for j in range(len(folders)):

    folder = folders[j]

    high_level_test_context_data = np.load(DATA_DIR / folder / "high_level_test_context_data.npy")

    # Pre-predicted MVAE inverse trajectories (already unnormalized joint angles)
    predicted_data = np.load(
        PREDICTED_DATA_DIR / folder / "pred_inv_ten_uniform.npy"
    )

    forward = False
    modalities = [0, 1, 2]  # sphere, box, cylinder
    for modality in modalities:

        indices = [i for i in range(0, 10)] if modality == 0 else ([i for i in range(10, 20)] if modality == 1 else [i for i in range(20, 30)])
        object_type = 'sphere' if modality == 0 else 'box'

        for i in indices:

            x_position = XFORW if forward else XINV
            y_position = high_level_test_context_data[i, 6]
            orientation = high_level_test_context_data[i, 3:6]
            size = high_level_test_context_data[i, :3]

            #y_position = np.random.uniform(-0.15, 0.15)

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

            env = environment.BaseXArm7Env('gui')
            env.reset(objects=objects)

            unnormalized_traj = predicted_data[i]

            for k in range(unnormalized_traj.shape[0]):
                target = {
                    0: unnormalized_traj[k][0],
                    1: unnormalized_traj[k][1],
                    2: unnormalized_traj[k][2],
                    3: unnormalized_traj[k][3],
                    4: unnormalized_traj[k][4],
                    5: unnormalized_traj[k][5],
                    6: unnormalized_traj[k][6],
                    7: 0.8 if unnormalized_traj[k][7] > 0.4 else unnormalized_traj[k][7]
                }
                env._set_joint_position(target, max_iters=200)
                #print(unnormalized_traj[k][7])

            for _ in range(50):
                target = {
                    0: unnormalized_traj[-1][0],
                    1: unnormalized_traj[-1][1],
                    2: unnormalized_traj[-1][2],
                    3: unnormalized_traj[-1][3],
                    4: unnormalized_traj[-1][4],
                    5: unnormalized_traj[-1][5],
                    6: unnormalized_traj[-1][6],
                    7: 0.0
                }
                env._set_joint_position(target, max_iters=200)

            env._wait_for_stable_state()
            env._wait_for_stable_state()
            env.reset()