from copy import deepcopy
from turtle import pu

XFORW, XINV = 0.50, 0.60
ROTATION = [-180, 180, 0]
POKE_H = 0.755

def forward_poke(env, y_position, height):
    """Perform a forward poke action on the object."""

    poke_height = POKE_H + 2*height
    key_points = [[XFORW-0.10, y_position, poke_height],
                [XFORW, y_position, poke_height]]

    env.close_gripper()
    env._set_ee_in_cartesian(position=key_points[0], rotation_euler=ROTATION)
    env._set_ee_in_cartesian(position=key_points[1], rotation_euler=ROTATION)

def inverse_poke(env, y_position, height):
    """Perform an inverse poke action on the object."""
    
    poke_height = POKE_H + 2*height
    key_points = [[XINV+0.10, y_position, poke_height + 0.2],
                [XINV+0.10, y_position, poke_height],
                [XINV+0.02, y_position, poke_height]]

    env.close_gripper()
    env._set_ee_in_cartesian(position=key_points[0], rotation_euler=ROTATION)
    env._set_ee_in_cartesian(position=key_points[1], rotation_euler=ROTATION)
    env._set_ee_in_cartesian(position=key_points[2], rotation_euler=ROTATION)

def forward_push(env, y_position, height):
    rotation = [-180, 180 + 30, 0]
    push_height = POKE_H + height*0.33 + 0.06
    key_points = [[XFORW-0.12, y_position, push_height], 
                [XFORW+0.10, y_position, push_height]]

    #env._set_ee_in_cartesian(position=key_points[0], rotation_euler=rotation_0)
    env._set_gripper_position(0.7)
    env._set_ee_in_cartesian(position=key_points[0], rotation_euler=rotation)
    env._wait_for_stable_state()
    env._set_ee_in_cartesian(position=key_points[1], rotation_euler=rotation)


def inverse_push(env, y_position, height, orientation=None):
    rotation = [-180, 180, 30]

    push_height = POKE_H + height*0.33 + 0.06

    y_hover = 0
    if y_position <= 0:
        y_hover = y_position + 0.20
        if orientation is not None:
            y_position = y_position - abs(orientation[0]-90)*0.001
    else:
        y_hover = y_position - 0.20
        if orientation is not None:
            y_position = y_position + abs(orientation[0]-90)*0.001
        rotation[2] = -30  # Adjust rotation for positive y_position

    key_points = [[XINV+0.15, y_hover, push_height],
                [XINV+0.15, y_position, push_height],
                [XINV+0.10, y_position, push_height],
                [XINV-0.10, y_position, push_height]]
    
    if orientation is not None:
        final_rotation = deepcopy(rotation)
        final_rotation[0] += (orientation[0] - 90)
    else:
        final_rotation = rotation
    
    env._set_ee_in_cartesian(position=key_points[0], rotation_euler=rotation)
    env.close_gripper()
    env._set_ee_in_cartesian(position=key_points[1], rotation_euler=rotation)
    env._set_ee_in_cartesian(position=key_points[2], rotation_euler=final_rotation)
    env._wait_for_stable_state()
    env._set_ee_in_cartesian(position=key_points[3], rotation_euler=rotation)

def pick(env, y_position, size, is_box, orientation_list, forward=True):

    x_position = XFORW if forward else XINV
    MULT = 1.0 if forward else -1.0
    
    pick_height = 0.755
    orientation = 0
    if is_box:
        orientation = orientation_list[0] - 90
        pick_height += 2*size[2]
    else:
        orientation = -1 * (orientation_list[2] - 90)
        pick_height += 2*size[0]

    
    key_points = [[x_position, y_position, 1.05],
                [x_position, y_position, pick_height],
                [x_position, y_position, 1.00],
                [x_position + MULT*0.10, y_position, 1.00]]

    rotation = [-180 + orientation, 180, 0]
    env._set_ee_in_cartesian(position=key_points[0], rotation_euler=rotation)
    env._wait_for_stable_state()
    env._set_ee_in_cartesian(position=key_points[1], rotation_euler=rotation)
    env._wait_for_stable_state()
    #env.close_gripper()
    env._set_gripper_position(0.9)
    env._set_ee_in_cartesian(position=key_points[2], rotation_euler=rotation)
    env._set_ee_in_cartesian(position=key_points[3], rotation_euler=rotation)
    env._wait_for_stable_state()
    env.open_gripper()
