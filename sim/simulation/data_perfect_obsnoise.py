from . import environment
from scipy.spatial.transform import Rotation as R
from . import actions
import numpy as np
from scipy.optimize import linear_sum_assignment
from skimage.metrics import structural_similarity as ssim
from . import depth_environment
import matplotlib.pyplot as plt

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

paired_object_infos = []
forward_paired_trajectories = []
inverse_paired_trajectories = []

np.random.seed(42)  # For reproducibility

poke_forward_positions = np.random.uniform(YMIN, YMAX, 20)
poke_inverse_positions = np.random.uniform(YMIN, YMAX, 20)
push_forward_positions = np.random.uniform(YMIN, YMAX, 20)
push_inverse_positions = np.random.uniform(YMIN, YMAX, 20)
pick_forward_positions = np.random.uniform(YMIN, YMAX, 20)
pick_inverse_positions = np.random.uniform(YMIN, YMAX, 20)

np.random.seed(42)

NUM_PAIRED_DATA = 20*3
for i in range(NUM_PAIRED_DATA):

    object_type = "cylinder"
    orientation = [0, 0, 0]
    
    np.random.uniform(YMIN, YMAX)
    
    if i < 20:
        y_position = poke_inverse_positions[i % 20]
        height = np.random.uniform(0.037, 0.05)
        radius = np.random.uniform(0.02, 0.05)
        orientation[1] = 90
        orientation[2] = np.random.uniform(70, 110)
    elif i < 40:
        y_position = push_inverse_positions[i % 20]
        height = np.random.uniform(0.02, 0.05)
        radius = np.random.uniform(0.02, 0.05)
    else:
        y_position = pick_inverse_positions[i % 20]
        height = np.random.uniform(0.027, 0.028)
        radius = np.random.uniform(0.02, 0.05)
        orientation[1] = 90
        orientation[2] = np.random.uniform(70, 110)

    size = [radius, height]

    object = [
        {
            'name': f'obj_{i}',
            'type': object_type,
            'pos': [XFORW, y_position, 1.0],
            'quat': R.from_euler('xyz', orientation, degrees=True).as_quat().tolist(),
            'size': size,
            'rgba': [0, 0, 1, 1],  # Blue color
            'friction': [1.2, 0.5, 0.5],  # High friction for stability
            'density': 1000
        }
    ]

    paired_object_infos.append(object[0].copy())
    env.reset(objects=object)
    execute(True, env, object_type, y_position, size, orientation)
    
    forward_trajectory = env.trajectory_data.copy()
    forward_paired_trajectories.append(forward_trajectory)

    env._wait_for_stable_state()

    object[0]['pos'][0] = XINV
    env.reset(objects=object)
    execute(False, env, object_type, y_position, size, orientation)
    
    inverse_trajectory = env.trajectory_data.copy()
    inverse_paired_trajectories.append(inverse_trajectory)

    env._wait_for_stable_state()

print("Data collection complete. Number of paired trajectories collected:", len(forward_paired_trajectories))

noise_idx = 0

for POS_SIGMA in [0.0025, 0.005, 0.01]:
    for CAM_SIGMA in [0.005, 0.0075, 0.01]:

        noise_idx += 1

        mode_bit = 0
        MODE = "rgb_array"
        depth_images = []
        object_infos = []

        positions = [
            [0.8, 0.05, 0.7],  # Top
        ]

        vals = [
            #[0.150, 0.26],  # For the first position
            [0.25, 0.30],
            #[0.150, 0.26],  # For the third position
        ]

        def capture_depth_image(pos, object):
            renderer = depth_environment.DepthImageRenderer(pos)
            renderer.reset(obj=object)
            segmented_depth = renderer.get_segmented_depth_image(object_name='obj')
            object_depths = segmented_depth[segmented_depth < 1]
            object_indices, non_object_indices = np.where(segmented_depth < 1), np.where(segmented_depth >= 1)
            min_val, max_val = vals[0]
            base = 1.0
            segmented_depth[object_indices], segmented_depth[non_object_indices] = (object_depths - min_val) / -(max_val - min_val), -1*base
            segmented_depth = segmented_depth / base + 1
            normalized_image = (segmented_depth * 255).astype(np.uint8).flatten().reshape(224, 224)  # Reshape to the original dimensions
            return normalized_image


        np.random.seed(4)
        
        for i in range(len(paired_object_infos)):
            
            # Define the object to be rendered
            # For example, a red cylinder with a radius of 0.05 and height of 0.1
            obj_info = paired_object_infos[i]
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
                    pos_noise = np.random.normal(0, cam_sigma, 3)
                    pos_f_noisy = [pos[j] + pos_noise[j] for j in range(3)]
                    forward_normalized_image = capture_depth_image(pos_f_noisy, my_object)
                    depth_images[-1].append(forward_normalized_image)

                    pos_noise = np.random.normal(0, cam_sigma, 3)
                    pos_i_noisy = [pos[j] + pos_noise[j] for j in range(3)]
                    inverse_normalized_image = capture_depth_image(pos_i_noisy, my_object)
                    depth_images[-1].append(inverse_normalized_image)

        forward_data = []
        inverse_data = []

        for i in range(len(forward_paired_trajectories)):
            forward_data.append([])
            inverse_data.append([])
            for j in range(len(forward_paired_trajectories[i])):
                time = forward_paired_trajectories[i][j]['time']
                joint_angles = forward_paired_trajectories[i][j]['joint_positions'][:7].tolist()  # Use joint positions for ee_position
                gripper = forward_paired_trajectories[i][j]['joint_positions'][7] * (255/0.85)
                forward_data[-1].append([])
                forward_data[-1][-1].append(time)
                forward_data[-1][-1].extend(joint_angles)
                forward_data[-1][-1].append(gripper)
            for j in range(len(inverse_paired_trajectories[i])):
                time = inverse_paired_trajectories[i][j]['time']
                joint_angles = inverse_paired_trajectories[i][j]['joint_positions'][:7].tolist()  # Use joint positions for ee_position
                gripper = inverse_paired_trajectories[i][j]['joint_positions'][7] * (255/0.85)
                inverse_data[-1].append([])
                inverse_data[-1][-1].append(time)
                inverse_data[-1][-1].extend(joint_angles)
                inverse_data[-1][-1].append(gripper)

        from scipy.interpolate import interp1d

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


        forward_context_data = []
        inverse_context_data = []

        for i in range(len(object_infos)):
            forward_context_data.append([])
            forward_context_data[-1].append(object_infos[i]['pos'][1])  # Add y position of the object
            forward_context_data[-1].extend(depth_images[i][0].flatten().tolist())
        forward_context_data = np.array(forward_context_data)

        for i in range(len(object_infos)):
            inverse_context_data.append([])
            inverse_context_data[-1].append(object_infos[i]['pos'][1])  # Add y position of the object
            inverse_context_data[-1].extend(depth_images[i][1].flatten().tolist())
        inverse_context_data = np.array(inverse_context_data)

        context_data = []
        for i in range(len(object_infos)):
            context_data.append([])
            context_data[-1].append(object_infos[i]['pos'][1])  # Add y position of the object
            context_data[-1].extend(depth_images[i][0].flatten().tolist())
        context_data = np.array(context_data)




        def calculate_ssim(image1, image2):
            ssim_values = np.zeros((image1.shape[0], image2.shape[0]))
            for i in range(image1.shape[0]):
                for j in range(image2.shape[0]):
                    ssim_values[i, j] = ssim(image1[i], image2[j], data_range=image1[i].max() - image1[i].min())
            return 1 - ssim_values

        def compute_cost_matrix(forward_context, inverse_context):
            pos_cost = np.abs(forward_context[:, 0, np.newaxis] - inverse_context[:, 0])
            img1 = forward_context[:, 1:]
            img2 = inverse_context[:, 1:]
            image_cost = calculate_ssim(img1, img2)
            cost_matrix = pos_cost + image_cost
            return cost_matrix

        forward_context = forward_context_data.copy()
        inverse_context = inverse_context_data.copy()

        # add gaussian noise to the position component
        np.random.seed(0)
        pos_sigma = POS_SIGMA
        forward_pos_noise = np.random.normal(0, pos_sigma, forward_context[:, 0].shape) # type: ignore
        inverse_pos_noise = np.random.normal(0, pos_sigma, inverse_context[:, 0].shape) # type: ignore
        forward_context[:, 0] += forward_pos_noise # type: ignore
        inverse_context[:, 0] += inverse_pos_noise # type: ignore


        row, col = linear_sum_assignment(compute_cost_matrix(forward_context, inverse_context))

        inverse_data = inverse_data[col]
        inverse_context = inverse_context[col]

        new_context_data = (forward_context + inverse_context) / 2.0

        true_col = np.arange(len(col))

        print("Accuracy when ", noise_idx, POS_SIGMA, CAM_SIGMA, np.mean(col == true_col))

        #np.save(f"data/perfect_paired_obsnoise{noise_idx}/forward_perfect_paired_data.npy", forward_data[:,:,1:]) # type: ignore
        #np.save(f"data/perfect_paired_obsnoise{noise_idx}/inverse_perfect_paired_data.npy", inverse_data[:,:,1:]) # type: ignore
        #np.save(f"data/perfect_paired_obsnoise{noise_idx}/context_perfect_paired_data.npy", new_context_data) # type: ignore


