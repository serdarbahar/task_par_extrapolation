import environment
from scipy.spatial.transform import Rotation as R
import actions
import numpy as np
from scipy.interpolate import interp1d
import depth_environment

env = environment.BaseXArm7Env("offscreen")

XFORW, XINV = 0.50, 0.60
YMIN, YMAX = -0.15, 0.15
OBJ_TYPES = ['box', 'cylinder', 'sphere']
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


for SEED in [0, 1, 2]:

    print(f"Generating data for seed {SEED+1}...")

    np.random.seed(2 * SEED)

    forward_extra_trajectories = []
    inverse_extra_trajectories = []

    extra_object_infos = []

    EXTRA_DIST = [4, 8, 8] # poke, push, pick
    NUM_EXTRA_DATA = sum(EXTRA_DIST)

    for i in range(NUM_EXTRA_DATA):
        if i < EXTRA_DIST[0]:
            object_type = "sphere"
        else:
            object_type = "box"
        orientation = [0, 0, 0]
            
        if object_type == 'sphere':
            forward_position = np.random.uniform(YMIN, YMAX)
            inverse_position = forward_position

            size = [np.random.uniform(0.02, 0.05)]
        
        elif object_type == 'box':

            forward_position = np.random.uniform(YMIN, YMAX)
            inverse_position = forward_position

            height = np.random.uniform(0.02, 0.05)

            if i < EXTRA_DIST[0] + EXTRA_DIST[1]:
                size1 = np.random.uniform(0.037, 0.05)
                size2 = np.random.uniform(0.037, 0.05)
            else:
                size1 = np.random.uniform(0.027, 0.028)
                size2 = np.random.uniform(0.027, 0.028)
            
            size = [np.minimum(size1, size2), np.maximum(size1, size2), height]
            orientation[0] = np.random.uniform(70, 110)

        object = [
            {
                'name': f'obj_{i}',
                'type': object_type,
                'pos': [XFORW, forward_position, 1.0],
                'quat': R.from_euler('xyz', orientation, degrees=True).as_quat().tolist(),
                'size': size,
                'rgba': [0, 0, 1, 1],  # Blue color
                'friction': [1.2, 0.5, 0.5],  # High friction for stability
                'density': 1000
            }
        ]

        extra_object_infos.append(object[0].copy())
        env.reset(objects=object)
        execute(True, env, object_type, forward_position, size, orientation)
        
        forward_trajectory = env.trajectory_data.copy()
        forward_extra_trajectories.append(forward_trajectory)

        env._wait_for_stable_state()

        object[0]['pos'][0] = XINV
        env.reset(objects=object)
        execute(False, env, object_type, inverse_position, size, orientation)
        
        inverse_trajectory = env.trajectory_data.copy()
        inverse_extra_trajectories.append(inverse_trajectory)

        env._wait_for_stable_state()


    np.random.seed(2*SEED+1)

    forward_test_trajectories = []
    inverse_test_trajectories = []

    test_object_infos = []

    TEST_DIST = [10, 10, 10] # poke, push, pick
    NUM_TEST_DATA = sum(TEST_DIST)
    for i in range(NUM_TEST_DATA):

        if i < TEST_DIST[0]:
            object_type = "sphere"
        else:
            object_type = "box"
        orientation = [0, 0, 0]
            
        if object_type == 'sphere':
            forward_position = np.random.uniform(YMIN, YMAX)
            inverse_position = forward_position

            size = [np.random.uniform(0.02, 0.05)]
        
        elif object_type == 'box':

            forward_position = np.random.uniform(YMIN, YMAX)
            inverse_position = forward_position

            height = np.random.uniform(0.02, 0.05)
            
            if i < TEST_DIST[0] + TEST_DIST[1]:
                size1 = np.random.uniform(0.037, 0.05)
                size2 = np.random.uniform(0.037, 0.05)
            else:
                size1 = np.random.uniform(0.027, 0.028)
                size2 = np.random.uniform(0.027, 0.028)
            
            size = [np.minimum(size1, size2), np.maximum(size1, size2), height]
            orientation[0] = np.random.uniform(70, 110)

        object = [
            {
                'name': f'obj_{i}',
                'type': object_type,
                'pos': [XFORW, forward_position, 1.0],
                'quat': R.from_euler('xyz', orientation, degrees=True).as_quat().tolist(),
                'size': size,
                'rgba': [0, 0, 1, 1],  # Blue color
                'friction': [1.2, 0.5, 0.5],  # High friction for stability
                'density': 1000
            }
        ]

        test_object_infos.append(object[0].copy())
        env.reset(objects=object)
        execute(True, env, object_type, forward_position, size, orientation)
        
        forward_trajectory = env.trajectory_data.copy()
        forward_test_trajectories.append(forward_trajectory)

        env._wait_for_stable_state()

        object[0]['pos'][0] = XINV
        env.reset(objects=object)
        execute(False, env, object_type, inverse_position, size, orientation)
        
        inverse_trajectory = env.trajectory_data.copy()
        inverse_test_trajectories.append(inverse_trajectory)

        env._wait_for_stable_state()


    noise_idx = 0
    for POS_SIGMA in [0.0025, 0.005, 0.01]:
        for CAM_SIGMA in [0.005, 0.0075, 0.01]:

            print("       Generating data for noise level:", noise_idx, POS_SIGMA, CAM_SIGMA)

            noise_idx += 1

            mode_bit = 0
            MODE = "rgb_array"
            depth_images = []
            object_infos = []

            positions = [
                [0.8, 0.2, 0.7],  # Top
            ]

            vals = [
                #[0.150, 0.26],  # For the first position
                [0.25, 0.30],
                #[0.150, 0.26],  # For the third position
            ]

            def capture_image(pos, object):
                renderer = depth_environment.DepthImageRenderer(pos)
                renderer.reset(obj=object)
                segmented_depth = renderer.get_segmented_depth_image(object_name='obj')
                object_depths = segmented_depth[segmented_depth < 1]
                object_indices, non_object_indices = np.where(segmented_depth < 1), np.where(segmented_depth >= 1)
                min_val, max_val = vals[i][0], vals[i][1]
                segmented_depth[object_indices] = (object_depths - min_val) / -(max_val - min_val)
                base = 2.0
                segmented_depth[non_object_indices] = -1*base
                segmented_depth = segmented_depth / base + 1.0
                normalized_image = (segmented_depth * 255).astype(np.uint8).flatten().reshape(224, 224)
                return normalized_image

            for i in range(len(extra_object_infos) + len(test_object_infos)):
                if i < len(extra_object_infos):
                    obj_info = extra_object_infos[i]
                else:
                    obj_info = test_object_infos[i - len(extra_object_infos)]
                object_infos.append(obj_info)
                my_object = {
                        "type": obj_info['type'],  # 'box', 'cylinder', 'sphere', etc.
                        "size": obj_info['size'],  # radius, radius, height
                        "quat": obj_info['quat'],  # Quaternion orientation
                        "rgba": [0, 0, 1, 1],  # Blue color
                        "density": 1000,  # Density for physics simulation
                        "name": "obj"
                    }

                if MODE == "rgb_array":

                    depth_images.append([])

                    for i in range(len(positions)):

                        pos = positions[i]

                        cam_sigma = CAM_SIGMA
                        pos_noisy = pos + np.random.normal(0, CAM_SIGMA, size=3) 
                        normalized_image = capture_image(pos_noisy, my_object)
                        depth_images[-1].append(normalized_image)

            forward_data = []
            inverse_data = []

            for i in range(len(forward_extra_trajectories)):
                forward_data.append([])
                inverse_data.append([])
                for j in range(len(forward_extra_trajectories[i])):
                    time = forward_extra_trajectories[i][j]['time']
                    joint_angles = forward_extra_trajectories[i][j]['joint_positions'][:7].tolist()  # Use joint positions for ee_position
                    gripper = forward_extra_trajectories[i][j]['joint_positions'][7] * (255/0.85)
                    forward_data[-1].append([])
                    forward_data[-1][-1].append(time)
                    forward_data[-1][-1].extend(joint_angles)
                    forward_data[-1][-1].append(gripper)
                for j in range(len(inverse_extra_trajectories[i])):
                    time = inverse_extra_trajectories[i][j]['time']
                    joint_angles = inverse_extra_trajectories[i][j]['joint_positions'][:7].tolist()  # Use joint positions for ee_position
                    gripper = inverse_extra_trajectories[i][j]['joint_positions'][7] * (255/0.85)
                    inverse_data[-1].append([])
                    inverse_data[-1][-1].append(time)
                    inverse_data[-1][-1].extend(joint_angles)
                    inverse_data[-1][-1].append(gripper)

            for i in range(len(forward_test_trajectories)):
                forward_data.append([])
                inverse_data.append([])
                for j in range(len(forward_test_trajectories[i])):
                    time = forward_test_trajectories[i][j]['time']
                    joint_angles = forward_test_trajectories[i][j]['joint_positions'][:7].tolist()  # Use joint positions for ee_position
                    gripper = forward_test_trajectories[i][j]['joint_positions'][7] * (255/0.85)
                    forward_data[-1].append([])
                    forward_data[-1][-1].append(time)
                    forward_data[-1][-1].extend(joint_angles)
                    forward_data[-1][-1].append(gripper)
                for j in range(len(inverse_test_trajectories[i])):
                    time = inverse_test_trajectories[i][j]['time']
                    joint_angles = inverse_test_trajectories[i][j]['joint_positions'][:7].tolist()  # Use joint positions for ee_position
                    gripper = inverse_test_trajectories[i][j]['joint_positions'][7] * (255/0.85)
                    inverse_data[-1].append([])
                    inverse_data[-1][-1].append(time)
                    inverse_data[-1][-1].extend(joint_angles)
                    inverse_data[-1][-1].append(gripper)




                # Create a common time vector
            common_time = np.linspace(0, 1, 200)
            for i in range(len(forward_data)):
                forward_data[i] = np.array(forward_data[i])
                forward_data[i][:, 0] = (forward_data[i][:, 0] - forward_data[i][0, 0]) / (forward_data[i][-1, 0] - forward_data[i][0, 0])
                fwd_interp = interp1d(forward_data[i][:, 0], forward_data[i][:, 1:], axis=0, kind='linear')
                forward_data[i] = np.hstack((common_time[:, None], fwd_interp(common_time)))
            for i in range(len(inverse_data)):
                inverse_data[i] = np.array(inverse_data[i])
                inverse_data[i][:, 0] = (inverse_data[i][:, 0] - inverse_data[i][0, 0]) / (inverse_data[i][-1, 0] - inverse_data[i][0, 0])
                inv_interp = interp1d(inverse_data[i][:, 0], inverse_data[i][:, 1:], axis=0, kind='linear')
                inverse_data[i] = np.hstack((common_time[:, None], inv_interp(common_time)))

            forward_data = np.array(forward_data)
            inverse_data = np.array(inverse_data)

            context_data = []
            for i in range(len(object_infos)):
                context_data.append([])
                context_data[-1].append(object_infos[i]['pos'][1])  # Add y position of the object
                context_data[-1].extend(depth_images[i][0].flatten().tolist())
            context_data = np.array(context_data)


            high_level_context_data = []
            for i in range(len(object_infos)):
                high_level_context_data.append([])
                if object_infos[i]['type'] == 'cylinder':
                    high_level_context_data[-1].extend(object_infos[i]['size'][:2])
                    high_level_context_data[-1].append(object_infos[i]['size'][1])  # Add height for cylinder
                elif object_infos[i]['type'] == 'sphere':
                    for _ in range(3):
                        high_level_context_data[-1].append(object_infos[i]['size'][0])
                else: # box
                    high_level_context_data[-1].extend(object_infos[i]['size'][:3])
                high_level_context_data[-1].extend(R.from_quat(object_infos[i]['quat']).as_euler('xyz', degrees=False).tolist())  # Convert to radians and scale
                high_level_context_data[-1].append(object_infos[i]['pos'][1])  # Add x, y position
            high_level_context_data = np.array(high_level_context_data)


            pos_sigma = POS_SIGMA
            #img_sigma_base = 0.1

            pos_noise = np.random.normal(0, pos_sigma, size=context_data[:, 0].shape) # type: ignore
            context_data[:, 0] += pos_noise # type: ignore
            #img_noise = np.random.normal(0, img_sigma_base * (1 + context_data[:, 1:]), context_data[:, 1:].shape) # type: ignore
            #context_data[:, 1:] += img_noise # type: ignore

            np.save(f"data/{SEED+1}/obsnoise{noise_idx}/forward_extra_obsnoise_data.npy", forward_data[:20,:,1:])
            np.save(f"data/{SEED+1}/obsnoise{noise_idx}/inverse_extra_obsnoise_data.npy", inverse_data[:20,:,1:])
            np.save(f"data/{SEED+1}/obsnoise{noise_idx}/forward_test_obsnoise_data.npy", forward_data[20:,:,1:])
            np.save(f"data/{SEED+1}/obsnoise{noise_idx}/inverse_test_obsnoise_data.npy", inverse_data[20:,:,1:])
            np.save(f"data/{SEED+1}/obsnoise{noise_idx}/context_extra_obsnoise_data.npy", context_data[:20])
            np.save(f"data/{SEED+1}/obsnoise{noise_idx}/context_test_obsnoise_data.npy", context_data[20:])
            np.save(f"data/{SEED+1}/obsnoise{noise_idx}/high_level_extra_context_data.npy", high_level_context_data[:20])
            np.save(f"data/{SEED+1}/obsnoise{noise_idx}/high_level_test_context_data.npy", high_level_context_data[20:])

            print("                 ",context_data[20:].shape)