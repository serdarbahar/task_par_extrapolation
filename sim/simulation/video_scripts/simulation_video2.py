from itertools import filterfalse
from math import e
from operator import inv
import mujoco
from ..environment import BaseXArm7Env
from scipy.spatial.transform import Rotation as R
from .. import actions
import numpy as np

env = BaseXArm7Env(render_mode="gui")

XFORW, XINV = 0.40, 0.70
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

object_type = "box"
sub_type = "long"

y_position = np.random.uniform(YMIN, YMAX)

orientation = [0, 0, 0]

x_position = XFORW

paired_rgba = [0.7, 0.0, 0.0, 1]  
aux_rgba = [0.35, 0.35, 0.35, 1]

forward_object_types = ["cylinder",
                        "cylinder",
                        "sphere",
                        "box",
                        "cylinder",
                        "box",
                        "cylinder"]

forward_object_sizes = [[0.02, 0.04],
                        [0.02, 0.04], 
                        [0.045], 
                        [0.03, 0.03, 0.06],
                        [0.03, 0.03],
                        [0.022, 0.022, 0.022],
                        [0.05, 0.027]]

forward_orientations = [[0, 90, 90],
                        [0, 0, 0],
                        [0, 0, 0],
                        [110, 0, 0],
                        [0, 90, 85], 
                        [98, 0, 0],
                        [0, 90, 110]]

forward_y_positions = [-0.24,
                        -0.15,
                        -0.06,
                        0.03, 
                        0.11, 
                        0.175,
                        0.25]




inverse_object_sizes = [[0.027, 0.05],
                        [0.032, 0.028], 
                        [0.023, 0.023], 
                        [0.04, 0.047],
                        [0.03, 0.03],
                        [0.022, 0.022, 0.022],
                        [0.07, 0.02]]

inverse_orientations = [[0, 0, 0],
                        [0, 90, 98],
                        [0, 0, 0],
                        [0, 90, 95],
                        [0, 0, 0],
                        [0, 90, 75], 
                        [0, 90, 80]]

inverse_y_positions = [-0.23,
                        -0.15,
                        -0.06,
                        0.0, 
                        0.11, 
                        0.175,
                        0.23]

objects = []
for i in range(len(forward_object_types)):
    objects.append(
        {
        'name': f'obj_{i}',
        'type': forward_object_types[i],
        'pos': [x_position, forward_y_positions[i], 1.0],
        'quat': R.from_euler('xyz', forward_orientations[i], degrees=True).as_quat().tolist(),
        'size': forward_object_sizes[i],
        'rgba': paired_rgba if forward_object_types[i] == "cylinder" else aux_rgba,
        'friction': [1.2, 0.5, 0.5],  # High friction for stability
        'density': 1000
        }
    )
for i in range(len(forward_object_types)):
    objects.append(
        {
        'name': f'obj_{i+len(forward_object_types)}',
        'type': "cylinder",
        'pos': [x_position + 0.3, inverse_y_positions[i], 1.0],
        'quat': R.from_euler('xyz', inverse_orientations[i], degrees=True).as_quat().tolist(),
        'size': inverse_object_sizes[i],
        'rgba': [0.7, 0.0, 0.0, 1],
        'friction': [1.2, 0.5, 0.5],  # High friction for stability
        'density': 1000
        }
    )

env.reset(objects=objects)

env._wait_for_stable_state()
env._wait_for_stable_state()
