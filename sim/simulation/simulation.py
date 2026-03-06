from itertools import filterfalse
from math import e
from operator import inv
import mujoco
from .environment import BaseXArm7Env
from scipy.spatial.transform import Rotation as R
from . import actions
import numpy as np

env = BaseXArm7Env(render_mode="gui")

XFORW, XINV = 0.40, 0.60
YMIN, YMAX = -0.25, 0.25
OBJ_TYPES = ['box', 'cylinder'] #, 'hex_prism']
ROTATION = [-180, 180, 0]
PICK_THRESHOLD = 0.028

def execute(forward, env, object_type, y_position, size, orientation=0):
    """Perform a forward action on the object."""
    if object_type == 'sphere':
        if forward:
            actions.forward_poke(env, y_position, size[0])
        else:
            actions.inverse_poke(env, y_position, size[0])
    elif object_type == 'box':
        if size[0] > PICK_THRESHOLD:
            if forward:
                actions.forward_push(env, y_position, size[2])
            else:
                actions.inverse_push(env, y_position, size[2], orientation=orientation)
        else:
            actions.pick(env, y_position, size, True, orientation, forward=forward)
    elif object_type == 'cylinder':
        if orientation[1] == 90:
            if size[1] > PICK_THRESHOLD:
                if forward:
                    actions.forward_poke(env, y_position, size[1])
                else:
                    actions.inverse_poke(env, y_position, size[1])
            else:
                actions.pick(env, y_position, size, False, orientation, forward=forward)
        else:
            if forward:
                actions.forward_push(env, y_position, size[1])
            else:
                actions.inverse_push(env, y_position, size[1])   

# Set the random seed for reproducibility
np.random.seed(42)

NUM_DATA = 28

for i in range(NUM_DATA):

    object_type = "box"
    sub_type = "long"

    y_position = np.random.uniform(YMIN, YMAX)
    
    orientation = [0, 0, 0]

    if object_type == 'sphere':
        size = [np.random.uniform(0.02, 0.05)]
    
    elif object_type == 'box':

        height = np.random.uniform(0.02, 0.09)
        height = 0.10

        if sub_type == "short":
            size1 = np.random.uniform(0.02, 0.027)
            size2 = np.random.uniform(0.02, 0.027)
        elif sub_type == "long":
            size1 = np.random.uniform(0.027, 0.05)
            size2 = np.random.uniform(0.027, 0.05)

        size = [np.minimum(size1, size2), np.maximum(size1, size2), height]

        orientation[0] = np.random.uniform(70, 110)
        
    elif object_type == 'cylinder':
       
        if sub_type == "horizontal_long":
            height = np.random.uniform(0.028, 0.05)
            radius = np.random.uniform(0.02, 0.05)
            orientation[1] = 90
            orientation[2] = np.random.uniform(70, 110)
        elif sub_type == "vertical":
            height = np.random.uniform(0.02, 0.09)
            radius = np.random.uniform(0.02, 0.05)
        elif sub_type == "horizontal_short":
            height = np.random.uniform(0.02, 0.028)
            radius = np.random.uniform(0.02, 0.09)
            orientation[1] = 90
            orientation[2] = np.random.uniform(70, 110)

        size = [radius, height]

    else:
        raise ValueError(f"Unknown object type: {object_type}")
    
    x_position = XFORW
    objects = [
        {
            'name': f'obj_{i}',
            'type': object_type,
            'pos': [x_position, y_position, 1.0],
            'quat': R.from_euler('xyz', orientation, degrees=True).as_quat().tolist(),
            'size': size,
            'rgba': [0, 0, 1, 1],  # Blue color
            'friction': [1.2, 0.5, 0.5],  # High friction for stability
            'density': 1000
        },
       {
            'name': f'obj_{i+1}',
            'type': object_type,
            'pos': [x_position, y_position + 0.1, 1.0],
            'quat': R.from_euler('xyz', orientation, degrees=True).as_quat().tolist(),
            'size': size,
            'rgba': [0, 0, 1, 1],  # Blue color
            'friction': [1.2, 0.5, 0.5],  # High friction for stability
            'density': 1000
        }
    ]

    env.reset(objects=objects)
    execute(True, env, object_type, y_position, size, orientation)
    
    forward_trajectory = env.trajectory_data.copy()

    env._wait_for_stable_state()


    objects[0]['pos'][0] = XINV
    env.reset(objects=objects)
    execute(False, env, object_type, y_position, size, orientation)
    inverse_trajectory = env.trajectory_data.copy()
    env._wait_for_stable_state()
